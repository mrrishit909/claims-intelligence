"""Public API (modular monolith). Blueprint services map to: claim-intake + media-service (FNOL, uploads), document-parser,
damage-vision (ci/vision.py), estimate-engine + policy-engine (ci/estimate.py), fraud-graph (ci/graph.py), triage-engine,
adjuster-workbench-api + model-feedback (overrides).

    uvicorn ci.api:app          python -m core.jobs ci.api      # the worker
"""
import base64
import datetime
import hashlib
import pickle
import uuid

import numpy as np
from fastapi import Depends, Header
from fastapi.encoders import jsonable_encoder
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from core import audit, db, jobs
from core.app import Ctx, Problem, create_app, run

from . import estimate, graph, vision
from .seed import ident_id
from .world import IDENT, LOSS_TYPES, MATURE_DAYS, digest

READ = {"claims:read", "jobs:read"}
PERMISSIONS = {"intake": READ | {"claims:write"}, "adjuster": READ | {"claims:write", "claims:analyze", "claims:triage", "claims:override"},
               "siu": READ | {"fraud:read"}, "admin": READ | {"claims:write", "claims:analyze", "claims:triage", "claims:override", "fraud:read", "audit:read"}}
PERMISSIONS["adjuster"] |= {"fraud:read"}
app = create_app("claims-intelligence", PERMISSIONS)
auth = app.state.auth
IdemKey = Header(None, alias="Idempotency-Key")
_model = {}


def fraud_model():
    if "m" not in _model:
        with db.tx() as c:
            row = c.execute("SELECT version, artifact FROM model_registry WHERE name = 'fraud-risk' AND state = 'production'").fetchone()
        _model["m"] = (row["version"], pickle.loads(row["artifact"]))      # written by our own training job
    return _model["m"]


def get_claim(c, claim_id, lock=False):
    k = c.execute("""SELECT c.*, p.policy_number, p.coverage_json, p.deductible, p.effective_from, p.effective_to
                       FROM claims c JOIN policies p ON p.id = c.policy_id WHERE c.id = %s""" + (" FOR UPDATE OF c" if lock else ""), [claim_id]).fetchone()
    if not k:
        raise Problem(404, "claim_not_found")
    return k


def data_uri(content, kind="image/png"):
    return f"data:{kind};base64," + base64.b64encode(bytes(content)).decode()


def put_blob(c, ctx, content, kind="image/png"):
    sha = hashlib.sha256(content).hexdigest()
    c.execute("INSERT INTO media_blobs (sha256, tenant_id, content, content_type) VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING", [sha, ctx.tenant_id, content, kind])
    return sha


# ---------------------------------------------------------------- claim-intake

class Claimant(BaseModel):
    name: str = Field(min_length=3, max_length=120)
    phone: str | None = None
    address: str | None = None
    bank: str | None = None
    device: str | None = None


class ClaimIn(BaseModel):
    policy_number: str
    loss_type: str = Field(pattern="^(" + "|".join(LOSS_TYPES) + ")$")
    loss_at: datetime.datetime
    injury: bool = False
    claimant: Claimant
    repair_shop: str | None = None
    attorney: str | None = None
    police_report_text: str | None = Field(None, max_length=20000)


@app.post("/v1/claims", status_code=201, tags=["intake"], summary="Create a first-notice-of-loss claim; resolves the claimant against known people")
def create_claim(body: ClaimIn, ctx: Ctx = Depends(auth("claims:write")), idem: str | None = IdemKey):
    def work(c):
        pol = c.execute("SELECT id FROM policies WHERE policy_number = %s", [body.policy_number]).fetchone()
        if not pol:
            raise Problem(404, "policy_not_found")
        loss_at = body.loss_at if body.loss_at.tzinfo else body.loss_at.replace(tzinfo=datetime.UTC)
        now = datetime.datetime.now(datetime.UTC)
        if loss_at > now:
            raise Problem(422, "loss_in_future", "the loss date cannot be after today")
        ids = {k: digest(k, getattr(body.claimant, k)) for k in IDENT if getattr(body.claimant, k)}     # contact details are hashed on the way in and never stored in clear
        if not ids:
            raise Problem(422, "claimant_unidentifiable", "at least one of phone, address, bank or device is required")
        # entity resolution for one new record: compare with existing records that share an identifier
        cands = c.execute("""SELECT p.canonical_name, p.entity_id, count(*) AS shared FROM graph_edges e JOIN parties p ON p.id = e.src_id
                              WHERE e.dst_id = ANY(%s) GROUP BY p.id ORDER BY shared DESC LIMIT 200""", [[ident_id(h) for h in ids.values()]]).fetchall()
        match = next((x for x in cands if graph.same_entity(body.claimant.name, x["canonical_name"], x["shared"])), None)
        party_id, entity = uuid.uuid7(), match["entity_id"] if match else uuid.uuid7()
        c.execute("INSERT INTO parties (id, tenant_id, party_type, canonical_name, identifiers_hash, entity_id, first_seen) VALUES (%s,%s,'person',%s,%s,%s,%s)",
                  [party_id, ctx.tenant_id, body.claimant.name, Jsonb(ids), entity, now])
        db.many(c, "INSERT INTO graph_edges (tenant_id, src_type, src_id, relation, dst_type, dst_id, weight) VALUES (%s,'party',%s,%s,'identifier',%s,1)",
                [(ctx.tenant_id, party_id, f"has_{k}", ident_id(h)) for k, h in ids.items()])
        cid = uuid.uuid7()
        number = f"CLM-N{str(cid)[-8:].upper()}"
        c.execute("INSERT INTO claims (id, policy_id, claim_number, loss_type, loss_at, reported_at, status, tenant_id, injury) VALUES (%s,%s,%s,%s,%s,%s,'open',%s,%s)",
                  [cid, pol["id"], number, body.loss_type, loss_at, now, ctx.tenant_id, body.injury])
        roles = [(cid, party_id, "claimant")]
        for name, ptype in ((body.repair_shop, "repair_shop"), (body.attorney, "attorney")):
            if name:
                p = c.execute("SELECT id FROM parties WHERE party_type = %s AND canonical_name = %s", [ptype, name]).fetchone()
                pid = p["id"] if p else uuid.uuid7()
                if not p:
                    c.execute("INSERT INTO parties (id, tenant_id, party_type, canonical_name, identifiers_hash, entity_id, first_seen) VALUES (%s,%s,%s,%s,'{}',%s,%s)", [pid, ctx.tenant_id, ptype, name, pid, now])
                roles.append((cid, pid, ptype))
        db.many(c, "INSERT INTO claim_parties VALUES (%s,%s,%s)", roles)
        doc = None
        if body.police_report_text:
            doc = estimate.parse_report(body.police_report_text)
            sha = put_blob(c, ctx, body.police_report_text.encode(), "text/plain")
            c.execute("INSERT INTO claim_documents (id, claim_id, doc_type, object_uri, sha256, extracted) VALUES (%s,%s,'police_report',%s,%s,%s)", [uuid.uuid7(), cid, f"blob:{sha}", sha, Jsonb(doc)])
        audit.record(c, ctx, "claim.created", "claim", cid, {"claim_number": number, "matched_existing_person": bool(match), "er_version": graph.ER_VERSION})
        return 201, {"id": cid, "claim_number": number, "status": "open", "policy_number": body.policy_number, "loss_type": body.loss_type,
                     "claimant": {"party_id": party_id, "matched_existing_person": bool(match), "matched_on": f"{match['shared']} shared contact detail(s), name '{match['canonical_name']}'" if match else None},
                     "police_report": doc}
    return run(ctx, idem, body, work)


class Image(BaseModel):
    filename: str = Field(max_length=200)
    content_base64: str


class MediaIn(BaseModel):
    images: list[Image] = Field(min_length=1, max_length=12)


@app.post("/v1/claims/{claim_id}/media", status_code=201, tags=["intake"], summary="Upload claim photos (content-validated, hashed, de-duplicated)")
def upload_media(claim_id: uuid.UUID, body: MediaIn, ctx: Ctx = Depends(auth("claims:write")), idem: str | None = IdemKey):
    def work(c):
        get_claim(c, claim_id, lock=True)
        stored, dup = [], 0
        for im in body.images:
            try:
                raw = base64.b64decode(im.content_base64, validate=True)
                vision.decode(raw)
            except Exception as e:
                raise Problem(422, "invalid_image", f"{im.filename}: {e}") from e
            sha = put_blob(c, ctx, raw, "image/png" if raw[:4] == b"\x89PNG" else "image/jpeg")
            mid = uuid.uuid7()
            new = c.execute("""INSERT INTO claim_media (id, claim_id, media_type, object_uri, captured_at, metadata) VALUES (%s,%s,'photo',%s,now(),%s)
                               ON CONFLICT (claim_id, object_uri) DO NOTHING RETURNING id""", [mid, claim_id, f"blob:{sha}", Jsonb({"filename": im.filename, "bytes": len(raw), "sha256": sha})]).fetchone()
            if new:
                stored.append({"media_id": mid, "filename": im.filename, "sha256": sha[:16]})
            else:
                dup += 1
        audit.record(c, ctx, "media.uploaded", "claim", claim_id, {"stored": len(stored), "duplicates": dup})
        return 201, {"claim_id": claim_id, "stored": stored, "duplicates_ignored": dup}
    return run(ctx, idem, body, work)


# ---------------------------------------------------------------- analysis pipeline (worker)

def sql_features(c, claim):
    """The model's features for one claim, from the database, as of the moment it was reported (see graph.bulk_features)."""
    t, mature = claim["reported_at"], claim["reported_at"] - datetime.timedelta(days=MATURE_DAYS)
    roles = {r["role"]: r for r in c.execute("SELECT cp.role, cp.party_id, p.entity_id, p.identifiers_hash FROM claim_parties cp JOIN parties p ON p.id = cp.party_id WHERE cp.claim_id = %s", [claim["id"]])}
    me = roles["claimant"]

    def history(where, args):
        return c.execute(f"""SELECT count(*) AS n, count(*) FILTER (WHERE k.fraud_confirmed AND k.reported_at <= %s) AS bad
                               FROM claims k JOIN claim_parties cp ON cp.claim_id = k.id JOIN parties p ON p.id = cp.party_id
                              WHERE k.reported_at < %s AND k.id <> %s AND {where}""", [mature, t, claim["id"], *args]).fetchone()
    ent = history("cp.role = 'claimant' AND p.entity_id = %s", [me["entity_id"]])
    shop = history("cp.role = 'repair_shop' AND cp.party_id = %s", [roles["repair_shop"]["party_id"]]) if "repair_shop" in roles else {"n": 0, "bad": 0}
    atty = history("cp.role = 'attorney' AND cp.party_id = %s", [roles["attorney"]["party_id"]]) if "attorney" in roles else {"n": 0, "bad": 0}
    linked = [r["entity_id"] for r in c.execute("""SELECT DISTINCT p.entity_id FROM graph_edges e JOIN parties p ON p.id = e.src_id
                                                    WHERE e.dst_id = ANY(%s) AND p.entity_id <> %s AND p.first_seen < %s""", [[ident_id(h) for h in me["identifiers_hash"].values()], me["entity_id"], t])]
    linked_bad = history("cp.role = 'claimant' AND p.entity_id = ANY(%s)", [linked])["bad"] if linked else 0
    start = (claim["loss_at"].date() - claim["effective_from"]).days
    lag = (claim["reported_at"] - claim["loss_at"]).total_seconds() / 86400
    x = [float(claim["reserve"] or 0), start, lag, int(claim["injury"]), int("attorney" in roles), LOSS_TYPES.index(claim["loss_type"]), ent["n"], ent["bad"], shop["n"],
         shop["bad"] / shop["n"] if shop["n"] else 0.0, atty["bad"] / atty["n"] if atty["n"] else 0.0, len(linked), linked_bad]
    return x, {"entity_id": me["entity_id"], "linked": linked, "shop": roles.get("repair_shop"), "attorney": roles.get("attorney")}


def merged_findings(c, claim_id):
    """One line per damaged part across all photos of the claim, leaving out findings an adjuster rejected."""
    rows = c.execute("""SELECT f.object_class, f.severity, f.confidence, f.status FROM damage_findings f JOIN claim_media m ON m.id = f.media_id
                         WHERE m.claim_id = %s AND f.status <> 'rejected'""", [claim_id]).fetchall()
    by = {}
    for r in rows:
        by.setdefault(r["object_class"], []).append(r)
    return [{"object_class": part, "severity": round(float(np.mean([float(x["severity"]) for x in v])), 4), "confidence": round(float(np.mean([float(x["confidence"]) for x in v])), 3),
             "photos": len(v), "confirmed": all(x["status"] == "confirmed" for x in v)} for part, v in sorted(by.items())]


def write_estimate(c, claim, source):
    est = estimate.build(merged_findings(c, claim["id"]), claim["coverage_json"]["vehicle_class"], claim["coverage_json"]["region"])
    c.execute("INSERT INTO estimates (id, claim_id, source, total_low, total_high, line_items) VALUES (%s,%s,%s,%s,%s,%s)",
              [uuid.uuid7(), claim["id"], source, est["total_low"], est["total_high"], Jsonb(est["line_items"])])
    c.execute("UPDATE claims SET reserve = %s WHERE id = %s", [est["total_high"], claim["id"]])
    return est


@app.post("/v1/claims/{claim_id}:analyze", status_code=202, tags=["analysis"], summary="Run the document, vision, estimate and fraud pipelines (job)")
def analyze(claim_id: uuid.UUID, ctx: Ctx = Depends(auth("claims:analyze")), idem: str | None = IdemKey):
    def work(c):
        get_claim(c, claim_id)
        return 202, jobs.enqueue(c, ctx, "claim.analyze", {"claim_id": str(claim_id)})
    return run(ctx, idem, {}, work)


@jobs.handler("claim.analyze")
def analyze_job(c, job):
    ctx = Ctx(job["tenant_id"], uuid.UUID(job["payload"]["actor_id"]), "worker", "system")
    claim = get_claim(c, job["payload"]["claim_id"], lock=True)
    c.execute("DELETE FROM damage_findings WHERE media_id IN (SELECT id FROM claim_media WHERE claim_id = %s)", [claim["id"]])      # re-running replaces proposals
    c.execute("DELETE FROM fraud_signals WHERE claim_id = %s", [claim["id"]])
    n_find = 0
    for m in c.execute("SELECT m.id, b.content FROM claim_media m JOIN media_blobs b ON 'blob:' || b.sha256 = m.object_uri WHERE m.claim_id = %s ORDER BY m.id", [claim["id"]]).fetchall():
        found, _, _ = vision.findings(vision.decode(bytes(m["content"])))
        for f in found:
            rgba = np.zeros((vision.SIZE, vision.SIZE, 4), np.uint8)
            rgba[f["mask"]] = (239, 106, 106, 150)
            sha = put_blob(c, ctx, vision.png(rgba))
            c.execute("INSERT INTO damage_findings (id, media_id, object_class, damage_type, severity, bbox, mask_uri, confidence, model_version) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                      [uuid.uuid7(), m["id"], f["object_class"], f["damage_type"], f["severity"], Jsonb(f["bbox"]), f"blob:{sha}", f["confidence"], vision.VERSION])
            n_find += 1
    est = write_estimate(c, claim, "vision")
    claim = get_claim(c, claim["id"])
    x, who = sql_features(c, claim)
    version, art = fraud_model()
    score, why = graph.reasons(art["model"], x, art["medians"])
    c.execute("INSERT INTO fraud_signals (id, claim_id, signal_type, score, evidence, model_version) VALUES (%s,%s,'model_score',%s,%s,%s)",
              [uuid.uuid7(), claim["id"], score, Jsonb({"features": dict(zip(graph.FEATURES, x)), "reasons": why, "siu_threshold": art["siu_threshold"]}), version])
    if x[7] or x[12]:
        c.execute("INSERT INTO fraud_signals (id, claim_id, signal_type, score, evidence, model_version) VALUES (%s,%s,'network_link',%s,%s,%s)",
                  [uuid.uuid7(), claim["id"], min(1.0, 0.25 * (x[7] + x[12])), Jsonb({"claimant_prior_confirmed_fraud": x[7], "linked_people": x[11], "linked_prior_confirmed_fraud": x[12]}), graph.ER_VERSION])
    doc = c.execute("SELECT extracted FROM claim_documents WHERE claim_id = %s AND doc_type = 'police_report'", [claim["id"]]).fetchone()
    mism = estimate.report_mismatches(doc["extracted"], claim["loss_at"].date(), claim["injury"]) if doc else []
    for text in mism:
        c.execute("INSERT INTO fraud_signals (id, claim_id, signal_type, score, evidence, model_version) VALUES (%s,%s,'document_mismatch',0.5,%s,%s)", [uuid.uuid7(), claim["id"], Jsonb({"detail": text}), estimate.VERSION])
    c.execute("UPDATE claims SET status = 'analyzed' WHERE id = %s", [claim["id"]])
    audit.record(c, ctx, "claim.analyzed", "claim", claim["id"], {"vision": vision.VERSION, "fraud": version, "estimate": estimate.VERSION, "findings": n_find, "fraud_score": round(score, 4)})
    return {"claim_id": str(claim["id"]), "findings": n_find, "estimate": {"low": est["total_low"], "high": est["total_high"]}, "fraud_score": round(score, 4), "document_mismatches": mism,
            "models": {"vision": vision.VERSION, "fraud": version, "estimate": estimate.VERSION}}


# ---------------------------------------------------------------- reads

@app.get("/v1/claims/{claim_id}/damage", tags=["analysis"], summary="Damage overlays and confidence per photo")
def damage(claim_id: uuid.UUID, ctx: Ctx = Depends(auth("claims:read"))):
    with db.tx(ctx.tenant_id) as c:
        get_claim(c, claim_id)
        media = c.execute("SELECT m.id, m.metadata, b.content, b.content_type FROM claim_media m JOIN media_blobs b ON 'blob:' || b.sha256 = m.object_uri WHERE m.claim_id = %s ORDER BY m.id", [claim_id]).fetchall()
        finds = c.execute("""SELECT f.id, f.media_id, f.object_class, f.damage_type, f.severity, f.confidence, f.bbox, f.status, f.model_version, b.content AS mask
                               FROM damage_findings f JOIN claim_media m ON m.id = f.media_id JOIN media_blobs b ON 'blob:' || b.sha256 = f.mask_uri WHERE m.claim_id = %s ORDER BY f.id""", [claim_id]).fetchall()
        merged = merged_findings(c, claim_id)
    low = next((f["id"] for f in finds if float(f["confidence"]) < vision.LOW_CONFIDENCE and f["status"] == "proposed"), None)
    return jsonable_encoder({"claim_id": claim_id, "model_version": vision.VERSION, "low_confidence_below": vision.LOW_CONFIDENCE, "low_confidence_finding_id": low, "parts": merged,
                             "media": [{"media_id": m["id"], "filename": m["metadata"]["filename"], "image": data_uri(m["content"], m["content_type"]),
                                        "findings": [{"id": f["id"], "part": f["object_class"], "damage_type": f["damage_type"], "severity": f["severity"], "confidence": f["confidence"], "bbox": f["bbox"],
                                                      "status": f["status"], "low_confidence": float(f["confidence"]) < vision.LOW_CONFIDENCE, "mask": data_uri(f["mask"])} for f in finds if f["media_id"] == m["id"]]}
                                       for m in media]})


@app.get("/v1/claims/{claim_id}/estimate", tags=["analysis"], summary="Repair cost range, line items and what the policy pays")
def get_estimate(claim_id: uuid.UUID, ctx: Ctx = Depends(auth("claims:read"))):
    with db.tx(ctx.tenant_id) as c:
        claim = get_claim(c, claim_id)
        e = c.execute("SELECT * FROM estimates WHERE claim_id = %s ORDER BY created_at DESC, id DESC LIMIT 1", [claim_id]).fetchone()
        n = c.execute("SELECT count(*) AS n FROM estimates WHERE claim_id = %s", [claim_id]).fetchone()["n"]
    if not e:
        raise Problem(409, "not_analyzed", "run :analyze first")
    est = {"total_low": float(e["total_low"]), "total_high": float(e["total_high"])}
    return jsonable_encoder({"claim_id": claim_id, "source": e["source"], "version": n, "engine": estimate.VERSION, "vehicle_class": claim["coverage_json"]["vehicle_class"],
                             "region": claim["coverage_json"]["region"], **est, "line_items": e["line_items"], "coverage": estimate.coverage(claim, claim["loss_type"], claim["loss_at"].date(), est)})


@app.get("/v1/claims/{claim_id}/fraud", tags=["analysis"], summary="Explainable fraud signals and the connected entities behind them")
def fraud(claim_id: uuid.UUID, ctx: Ctx = Depends(auth("fraud:read"))):
    with db.tx(ctx.tenant_id) as c:
        claim = get_claim(c, claim_id)
        signals = c.execute("SELECT signal_type, score, evidence, model_version FROM fraud_signals WHERE claim_id = %s ORDER BY score DESC", [claim_id]).fetchall()
        if not signals:
            raise Problem(409, "not_analyzed", "run :analyze first")
        _, who = sql_features(c, claim)
        me = c.execute("SELECT canonical_name FROM parties p JOIN claim_parties cp ON cp.party_id = p.id WHERE cp.claim_id = %s AND cp.role = 'claimant'", [claim_id]).fetchone()["canonical_name"]
        prior = c.execute("""SELECT k.id, k.claim_number, k.reported_at, k.fraud_confirmed, k.loss_type, p.canonical_name AS filed_as,
                                    (SELECT s.canonical_name FROM claim_parties x JOIN parties s ON s.id = x.party_id WHERE x.claim_id = k.id AND x.role = 'repair_shop') AS shop
                               FROM claims k JOIN claim_parties cp ON cp.claim_id = k.id AND cp.role = 'claimant' JOIN parties p ON p.id = cp.party_id
                              WHERE p.entity_id = %s AND k.id <> %s ORDER BY k.reported_at DESC LIMIT 8""", [who["entity_id"], claim_id]).fetchall()
        linked = c.execute("""SELECT p.entity_id, min(p.canonical_name) AS name, array_agg(DISTINCT e.relation) AS via,
                                     (SELECT count(*) FROM claims k JOIN claim_parties cp ON cp.claim_id = k.id AND cp.role = 'claimant' JOIN parties q ON q.id = cp.party_id
                                       WHERE q.entity_id = p.entity_id AND k.fraud_confirmed) AS confirmed_fraud
                                FROM graph_edges e JOIN parties p ON p.id = e.src_id
                               WHERE e.dst_id IN (SELECT e2.dst_id FROM graph_edges e2 JOIN parties me ON me.id = e2.src_id WHERE me.entity_id = %s) AND p.entity_id <> %s
                               GROUP BY p.entity_id ORDER BY confirmed_fraud DESC LIMIT 8""", [who["entity_id"], who["entity_id"]]).fetchall()
        shop = None
        if who["shop"]:
            shop = c.execute("""SELECT s.canonical_name AS name, count(*) AS claims, count(*) FILTER (WHERE k.fraud_confirmed) AS confirmed_fraud
                                  FROM claim_parties cp JOIN claims k ON k.id = cp.claim_id JOIN parties s ON s.id = cp.party_id WHERE cp.party_id = %s AND cp.role = 'repair_shop' GROUP BY s.canonical_name""",
                             [who["shop"]["party_id"]]).fetchone()
    nodes = [{"id": "claim", "type": "claim", "label": claim["claim_number"], "flag": False}, {"id": "me", "type": "person", "label": me, "flag": False}]
    edges = [{"src": "me", "dst": "claim", "label": "claimant"}]
    if shop:
        nodes.append({"id": "shop", "type": "repair_shop", "label": shop["name"], "flag": shop["confirmed_fraud"] >= 3, "detail": f"{shop['confirmed_fraud']} of {shop['claims']} claims confirmed fraud"})
        edges.append({"src": "claim", "dst": "shop", "label": "repair at"})
    for k in prior:
        nodes.append({"id": str(k["id"]), "type": "claim", "label": k["claim_number"], "flag": bool(k["fraud_confirmed"]), "detail": f"{k['loss_type']}, filed as '{k['filed_as']}', {k['reported_at'].date()}"})
        edges.append({"src": "me", "dst": str(k["id"]), "label": "same person"})
        if shop and k["shop"] == shop["name"]:
            edges.append({"src": str(k["id"]), "dst": "shop", "label": "repair at"})
    for p in linked:
        nodes.append({"id": str(p["entity_id"]), "type": "person", "label": p["name"], "flag": p["confirmed_fraud"] > 0, "detail": f"{p['confirmed_fraud']} confirmed-fraud claim(s)"})
        edges.append({"src": "me", "dst": str(p["entity_id"]), "label": "shares " + ", ".join(v.replace("has_", "") for v in p["via"])})
    susp_via_shop = sum(1 for k in prior if k["fraud_confirmed"] and shop and k["shop"] == shop["name"])
    model = next(s for s in signals if s["signal_type"] == "model_score")
    return jsonable_encoder({"claim_id": claim_id, "fraud_score": model["score"], "siu_threshold": model["evidence"]["siu_threshold"], "model_version": model["model_version"],
                             "reasons": model["evidence"]["reasons"], "features": model["evidence"]["features"], "signals": [{k: s[k] for k in ("signal_type", "score", "evidence")} for s in signals if s["signal_type"] != "model_score"],
                             "summary": f"The claimant resolves to a person with {sum(bool(k['fraud_confirmed']) for k in prior)} earlier confirmed-fraud claim(s), {susp_via_shop} of them repaired at "
                                        f"{shop['name'] if shop else 'no named shop'}; {sum(p['confirmed_fraud'] > 0 for p in linked)} other people who share a phone, address, bank account or device with any of this person's records have confirmed-fraud claims.",
                             "graph": {"nodes": nodes, "edges": edges}})


# ---------------------------------------------------------------- triage-engine + adjuster workbench

@app.post("/v1/claims/{claim_id}/triage", status_code=201, tags=["triage"], summary="Route the claim: straight-through, adjuster or special investigations, with reason codes")
def triage(claim_id: uuid.UUID, ctx: Ctx = Depends(auth("claims:triage")), idem: str | None = IdemKey):
    def work(c):
        claim = get_claim(c, claim_id, lock=True)
        model = c.execute("SELECT score, evidence, model_version FROM fraud_signals WHERE claim_id = %s AND signal_type = 'model_score'", [claim_id]).fetchone()
        if not model:
            raise Problem(409, "not_analyzed", "run :analyze first")
        est = c.execute("SELECT total_low, total_high FROM estimates WHERE claim_id = %s ORDER BY created_at DESC, id DESC LIMIT 1", [claim_id]).fetchone()
        low_conf = c.execute("""SELECT count(*) AS n FROM damage_findings f JOIN claim_media m ON m.id = f.media_id WHERE m.claim_id = %s AND f.status = 'proposed' AND f.confidence < %s""",
                             [claim_id, vision.LOW_CONFIDENCE]).fetchone()["n"]
        other = [s["evidence"].get("detail") for s in c.execute("SELECT evidence FROM fraud_signals WHERE claim_id = %s AND signal_type = 'document_mismatch'", [claim_id])]
        cover = estimate.coverage(claim, claim["loss_type"], claim["loss_at"].date(), {"total_low": float(est["total_low"]), "total_high": float(est["total_high"])})
        score, threshold = float(model["score"]), model["evidence"]["siu_threshold"]
        reasons = []
        if score >= threshold:
            route = "siu"
            reasons = [{"code": r["feature"], "text": r["reason"], "weight": r["contribution"]} for r in model["evidence"]["reasons"]]
        else:
            checks = [(claim["injury"], "injury", "injury claimed"), (float(est["total_high"]) > estimate.ADJUSTER_ABOVE, "amount", f"estimate may exceed ${estimate.ADJUSTER_ABOVE:,.0f}"),
                      (low_conf > 0, "vision_confidence", f"{low_conf} damage finding(s) below the confidence threshold"), (not cover["covered"], "coverage", "; ".join(cover["issues"])),
                      (bool(other), "document_mismatch", "; ".join(x for x in other if x))]
            reasons = [{"code": code, "text": text, "weight": None} for hit, code, text in checks if hit]
            route = "adjuster" if reasons else "straight_through"
        tid = uuid.uuid7()
        c.execute("INSERT INTO triage_decisions (id, claim_id, route, score, reasons, decided_at) VALUES (%s,%s,%s,%s,%s,now())", [tid, claim_id, route, score, Jsonb(reasons)])
        c.execute("UPDATE claims SET status = %s WHERE id = %s", [f"routed_{route}", claim_id])
        audit.record(c, ctx, "claim.triaged", "claim", claim_id, {"route": route, "fraud_score": round(score, 4), "threshold": round(threshold, 4), "model": model["model_version"]})
        return 201, {"decision_id": tid, "claim_id": claim_id, "route": route, "fraud_score": round(score, 4), "siu_threshold": round(threshold, 4), "reasons": reasons,
                     "rule": "special investigations if the fraud score is at or above the threshold; otherwise an adjuster if any complexity check fires; otherwise straight-through",
                     "model_version": model["model_version"]}
    return run(ctx, idem, {}, work)


class OverrideIn(BaseModel):
    finding_id: uuid.UUID | None = None
    decision: str | None = Field(None, pattern="^(confirmed|rejected)$")
    route: str | None = Field(None, pattern="^(straight_through|adjuster|siu)$")
    reason: str = Field(min_length=10, max_length=500)


@app.post("/v1/claims/{claim_id}/override", tags=["workbench"], summary="Human override of a damage finding or of the route, with a reason that becomes a training label")
def override(claim_id: uuid.UUID, body: OverrideIn, ctx: Ctx = Depends(auth("claims:override")), idem: str | None = IdemKey):
    def work(c):
        claim = get_claim(c, claim_id, lock=True)
        out = {"claim_id": claim_id}
        if body.finding_id and body.decision:
            f = c.execute("""UPDATE damage_findings f SET status = %s FROM claim_media m WHERE f.id = %s AND m.id = f.media_id AND m.claim_id = %s
                             RETURNING f.object_class, f.confidence, f.model_version""", [body.decision, body.finding_id, claim_id]).fetchone()
            if not f:
                raise Problem(404, "finding_not_found")
            c.execute("INSERT INTO feedback_labels (id, tenant_id, claim_id, target_type, target_id, label, reason, model_version, actor_id) VALUES (%s,%s,%s,'damage_finding',%s,%s,%s,%s,%s)",
                      [uuid.uuid7(), ctx.tenant_id, claim_id, body.finding_id, body.decision, body.reason, f["model_version"], ctx.actor_id])
            est = write_estimate(c, claim, "adjuster")
            out.update(finding={"id": body.finding_id, "part": f["object_class"], "status": body.decision, "model_confidence": f["confidence"]}, estimate={"low": est["total_low"], "high": est["total_high"]})
            audit.record(c, ctx, "finding.overridden", "claim", claim_id, {"finding_id": str(body.finding_id), "decision": body.decision, "reason": body.reason, "model": f["model_version"]})
        elif body.route:
            d = c.execute("UPDATE triage_decisions SET overridden_by = %s WHERE id = (SELECT id FROM triage_decisions WHERE claim_id = %s ORDER BY decided_at DESC LIMIT 1) RETURNING id, route", [ctx.actor_id, claim_id]).fetchone()
            if not d:
                raise Problem(409, "not_triaged", "there is no routing decision to override")
            c.execute("UPDATE claims SET status = %s WHERE id = %s", [f"routed_{body.route}", claim_id])
            c.execute("INSERT INTO feedback_labels (id, tenant_id, claim_id, target_type, target_id, label, reason, model_version, actor_id) VALUES (%s,%s,%s,'triage_decision',%s,%s,%s,%s,%s)",
                      [uuid.uuid7(), ctx.tenant_id, claim_id, d["id"], body.route, body.reason, graph.FRAUD_VERSION, ctx.actor_id])
            out.update(route={"from": d["route"], "to": body.route})
            audit.record(c, ctx, "route.overridden", "claim", claim_id, {"from": d["route"], "to": body.route, "reason": body.reason})
        else:
            raise Problem(422, "nothing_to_override", "give finding_id with decision, or route")
        out["feedback_labels"] = c.execute("SELECT count(*) AS n FROM feedback_labels WHERE claim_id = %s", [claim_id]).fetchone()["n"]
        return 200, out
    return run(ctx, idem, body, work)

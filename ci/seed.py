"""Load the synthetic claims book into Postgres, resolve entities, and train and register the fraud model.

    python -m ci.seed [--if-empty]
"""
import datetime
import hashlib
import pickle
import sys
import uuid

import numpy as np
from psycopg.types.json import Jsonb

from core import db

from . import graph, world

TENANTS = {"acme": ("Acme Mutual Insurance", 1.0, 17), "other": ("Second Tenant Ltd", 0.02, 23)}
ROLES = ["intake", "adjuster", "siu", "admin"]
NS = uuid.UUID("6f1d3c0a-0000-4000-8000-00000000c1a1")


def token(tenant, role):
    """Demo credentials for local use only."""
    return f"{tenant}-{role}-demo"


def ident_id(h):
    return uuid.uuid5(NS, h)


def write(c, w, key, name, entity):
    t = uuid.uuid5(uuid.NAMESPACE_DNS, f"{key}.claims-intelligence.example")
    c.execute("INSERT INTO tenants (id, name) VALUES (%s,%s)", [t, name])
    for role in ROLES:
        c.execute("INSERT INTO api_tokens VALUES (%s,%s,%s,%s,%s)", [hashlib.sha256(token(key, role).encode()).hexdigest(), t, uuid.uuid5(t, role), f"{role} ({name})", role])
    db.copy(c, "policies", ["id", "tenant_id", "policy_number", "product", "effective_from", "effective_to", "coverage_json", "deductible"],
            [(p["id"], t, p["number"], p["product"], p["from"], p["to"], Jsonb(p["coverage"]), p["deductible"]) for p in w["policies"]])
    ent = [uuid.uuid5(t, f"entity-{e}") for e in entity]
    rows = [(p["id"], t, "person", p["name"], Jsonb(p["ids"]), ent[i], p["first_seen"]) for i, p in enumerate(w["parties"])]
    first = w["claims"][0]["reported_at"]
    rows += [(s["id"], t, "repair_shop", s["name"], Jsonb({}), s["id"], first) for s in w["shops"]] + [(a["id"], t, "attorney", a["name"], Jsonb({}), a["id"], first) for a in w["attorneys"]]
    db.copy(c, "parties", ["id", "tenant_id", "party_type", "canonical_name", "identifiers_hash", "entity_id", "first_seen"], rows)
    lag = datetime.timedelta(days=world.MATURE_DAYS)
    db.copy(c, "claims", ["id", "policy_id", "claim_number", "loss_type", "loss_at", "reported_at", "status", "reserve", "tenant_id", "injury", "fraud_confirmed", "confirmed_at"],
            [(k["id"], w["policies"][k["policy"]]["id"], k["number"], k["loss_type"], k["loss_at"], k["reported_at"], "closed", k["amount"], t, k["injury"],
              k["fraud"] if k["reported_at"] + lag <= w["now"] else None, k["reported_at"] + lag if k["reported_at"] + lag <= w["now"] else None) for k in w["claims"]])
    links = [(w["claims"][ci]["id"], pid, role) for ci, pid, role in w["links"]]
    links += [(k["id"], w["shops"][k["shop"]]["id"], "repair_shop") for k in w["claims"] if k["shop"] is not None]
    links += [(k["id"], w["attorneys"][k["attorney"]]["id"], "attorney") for k in w["claims"] if k["attorney"] is not None]
    db.copy(c, "claim_parties", ["claim_id", "party_id", "role"], links)
    db.copy(c, "graph_edges", ["tenant_id", "src_type", "src_id", "relation", "dst_type", "dst_id", "weight"],
            [(t, "party", p["id"], f"has_{kind}", "identifier", ident_id(h), 1.0) for p in w["parties"] for kind, h in p["ids"].items()])
    return t


def main(if_empty=False):
    db.migrate()
    with db.tx() as c:
        if if_empty and c.execute("SELECT 1 FROM tenants LIMIT 1").fetchone():
            return print("already seeded")
    out = {}
    for key, (name, scale, seed) in TENANTS.items():
        w = world.build(scale, seed)
        entity = graph.resolve(w["parties"])
        with db.tx() as c:
            tid = write(c, w, key, name, entity)
            if key == "acme":
                x = graph.bulk_features(w, entity)
                y = np.array([k["fraud"] for k in w["claims"]], int)
                ev, _ = graph.evaluate(x, y)
                known = np.array([k["reported_at"] + datetime.timedelta(days=world.MATURE_DAYS) <= w["now"] for k in w["claims"]])
                model = graph.train(x[known], y[known])               # production model: every claim whose outcome is known
                scores = model.predict_proba(x[known])[:, 1]
                art = {"model": model, "medians": np.median(x, axis=0).tolist(), "siu_threshold": float(np.quantile(scores, 0.98))}
                er = graph.pair_scores(entity, [p["person"] for p in w["parties"]])
                c.execute("INSERT INTO model_registry (name, version, data_snapshot, metrics, baseline, artifact) VALUES ('fraud-risk',%s,%s,%s,%s,%s)",
                          [graph.FRAUD_VERSION, hashlib.sha256(x.tobytes()).hexdigest()[:16], Jsonb({**ev["rows"][0], "n_train": ev["n_train"], "n_test": ev["n_test"], "siu_threshold": art["siu_threshold"]}),
                           Jsonb(ev["rows"][2]), pickle.dumps(art)])
                c.execute("INSERT INTO model_registry (name, version, data_snapshot, metrics, baseline) VALUES ('entity-resolution',%s,%s,%s,%s)",
                          [graph.ER_VERSION, "n/a", Jsonb(er), Jsonb(graph.pair_scores(graph.resolve(w["parties"], baseline=True), [p["person"] for p in w["parties"]]))])
                out["metrics"] = {"fraud": ev, "er": er}
        out[key] = {"world": w, "tenant": tid, "entity": entity}
        print(f"{name}: {len(w['policies']):,} policies, {len(w['claims']):,} claims, {len(w['parties']):,} person records, {len(set(entity)):,} resolved people")
    print("demo tokens:", ", ".join(token(t, r) for t in TENANTS for r in ROLES))
    return out


if __name__ == "__main__":
    main("--if-empty" in sys.argv)

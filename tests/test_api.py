"""Integration, end-to-end and security tests against a real Postgres."""
import base64

import numpy as np
import pytest

from ci import graph, vision
from core import db, jobs, scenario

from .conftest import bearer

INTAKE, ADJ, SIU, ADMIN, OTHER = bearer("acme", "intake"), bearer("acme", "adjuster"), bearer("acme", "siu"), bearer("acme", "admin"), bearer("other", "adjuster")


@pytest.fixture(scope="module")
def demo(client):
    results, _ = scenario.run(client, drain=jobs.drain)
    return results


def test_seed_metrics(seeded):
    m = seeded["metrics"]
    assert m["er"]["precision"] > 0.99 and m["er"]["recall"] > 0.95
    rows = {r["name"]: r for r in m["fraud"]["rows"]}
    assert rows["graph + claim features"]["fraud_caught_at_budget"] > 2 * rows["red-flag checklist"]["fraud_caught_at_budget"]


def test_sql_features_match_the_bulk_features(seeded, client):
    """The API computes the model's inputs with SQL; training computed them in one pass in memory. They must agree."""
    from ci import api
    w, ent = seeded["acme"]["world"], seeded["acme"]["entity"]
    x = graph.bulk_features(w, ent)
    ring = [i for i, k in enumerate(w["claims"]) if k["ring"] is not None][-6:]
    with db.tx(seeded["acme"]["tenant"]) as c:
        for i in ring + [len(w["claims"]) - 1, len(w["claims"]) // 2]:
            got, _ = api.sql_features(c, api.get_claim(c, w["claims"][i]["id"]))
            assert got == pytest.approx(x[i].tolist(), abs=1e-6), (i, got, x[i].tolist())


def test_demo_journey_end_to_end(demo):
    assert demo["claim"]["claimant"]["matched_existing_person"] and demo["claim"]["police_report"]["fields_found"] == 6
    assert len(demo["media"]["stored"]) == 6
    d = demo["damage"]
    parts = {p["object_class"]: p for p in d["parts"]}
    assert parts["bumper"]["photos"] == 6 and parts["fender"]["photos"] == 6 and len(d["media"]) == 6
    low = [f for m in d["media"] for f in m["findings"] if f["low_confidence"]]
    assert len(low) >= 1 and d["low_confidence_finding_id"] == low[0]["id"] and low[0]["mask"].startswith("data:image/png;base64,")
    e = demo["estimate"]
    assert 0 < e["total_low"] < e["total_high"] and e["coverage"]["covered"] and e["coverage"]["payable_high"] == pytest.approx(e["total_high"] - e["coverage"]["deductible"])
    f = demo["fraud"]
    assert f["fraud_score"] > f["siu_threshold"] and f["features"]["entity_prior_suspicious"] >= 3 and f["features"]["shop_suspicious_share"] > 0.2
    flagged = [n for n in f["graph"]["nodes"] if n["flag"]]
    assert any(n["type"] == "repair_shop" for n in flagged) and sum(n["type"] == "claim" for n in flagged) >= 3
    assert demo["triage"]["route"] == "siu" and demo["triage"]["reasons"][0]["weight"] > 0
    o = demo["override"]
    assert o["finding"]["status"] == "rejected" and o["estimate"]["high"] < e["total_high"] and o["feedback_labels"] == 1
    assert demo["estimate2"]["source"] == "adjuster" and demo["estimate2"]["version"] == 2 and o["finding"]["part"] not in {i["part"] for i in demo["estimate2"]["line_items"]}
    assert demo["audit"]["chain_valid"] and {"claim.created", "media.uploaded", "claim.analyzed", "claim.triaged", "finding.overridden"} <= {x["action"] for x in demo["audit"]["events"]}


def test_contact_details_are_never_stored_in_clear(demo):
    body = scenario.load()["steps"][0]["calls"][0]["body"]["claimant"]
    with db.tx() as c:
        row = c.execute("SELECT identifiers_hash::text AS t FROM parties WHERE id = %s", [demo["claim"]["claimant"]["party_id"]]).fetchone()["t"]
    assert body["phone"] not in row and body["address"] not in row and "phone" in row


def test_a_new_honest_claim_goes_straight_through_and_duplicate_photos_are_ignored(client):
    clean = base64.b64encode(vision.png(vision.synth(np.random.default_rng(5), n_damage=0)[0])).decode()
    dented = base64.b64encode(vision.png(vision.synth(np.random.default_rng(1002), damage_on=[2])[0])).decode()
    import datetime
    recent = (datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=1)).isoformat()
    body = {"policy_number": "POL-0000011", "loss_type": "collision", "loss_at": recent, "claimant": {"name": "Nobody Known", "phone": "555-0000000-x"}}
    cid = client.post("/v1/claims", headers=INTAKE, json=body).json()
    assert not cid["claimant"]["matched_existing_person"]
    up = client.post(f"/v1/claims/{cid['id']}/media", headers=INTAKE, json={"images": [{"filename": "a.png", "content_base64": dented}, {"filename": "again.png", "content_base64": dented}, {"filename": "b.png", "content_base64": clean}]}).json()
    assert len(up["stored"]) == 2 and up["duplicates_ignored"] == 1
    job = client.post(f"/v1/claims/{cid['id']}:analyze", headers=ADJ).json()
    jobs.drain()
    assert client.get(job["status_url"], headers=ADJ).json()["status"] == "succeeded"
    t = client.post(f"/v1/claims/{cid['id']}/triage", headers=ADJ).json()
    assert t["route"] in ("straight_through", "adjuster") and t["fraud_score"] < t["siu_threshold"]
    r = client.post(f"/v1/claims/{cid['id']}/override", headers=ADJ, json={"route": "adjuster", "reason": "Customer asked for a call back."}).json()
    assert r["route"]["to"] == "adjuster" and r["feedback_labels"] == 1


def test_bad_input_is_a_problem_document(client, demo):
    cid = demo["claim"]["id"]
    r = client.post(f"/v1/claims/{cid}/media", headers=INTAKE, json={"images": [{"filename": "x.png", "content_base64": base64.b64encode(b"<svg onload=alert(1)>").decode()}]})
    assert r.status_code == 422 and r.json()["code"] == "invalid_image" and r.headers["content-type"].startswith("application/problem+json")
    base = {"policy_number": "POL-0000011", "loss_type": "collision", "loss_at": "2026-01-05T10:00:00Z", "claimant": {"name": "A Person", "phone": "1"}}
    assert client.post("/v1/claims", headers=INTAKE, json={**base, "policy_number": "POL-NOPE"}).json()["code"] == "policy_not_found"
    assert client.post("/v1/claims", headers=INTAKE, json={**base, "loss_at": "2999-01-01T00:00:00Z"}).json()["code"] == "loss_in_future"
    assert client.post("/v1/claims", headers=INTAKE, json={**base, "claimant": {"name": "A Person"}}).json()["code"] == "claimant_unidentifiable"
    assert client.post("/v1/claims", headers=INTAKE, json={**base, "loss_type": "meteor"}).status_code == 422
    assert client.post(f"/v1/claims/{cid}/override", headers=ADJ, json={"reason": "no target given here"}).json()["code"] == "nothing_to_override"


@pytest.mark.parametrize("headers,method,path,expected", [
    ({}, "GET", "/v1/claims/00000000-0000-0000-0000-000000000000/damage", 401),
    (INTAKE, "POST", "/v1/claims/00000000-0000-0000-0000-000000000000:analyze", 403),
    (INTAKE, "GET", "/v1/claims/00000000-0000-0000-0000-000000000000/fraud", 403),          # intake staff do not see fraud signals
    (SIU, "POST", "/v1/claims/00000000-0000-0000-0000-000000000000/triage", 403),
    (ADJ, "GET", "/v1/audit", 403),
    (ADMIN, "GET", "/v1/audit", 200),
])
def test_authorization_matrix(client, headers, method, path, expected):
    assert client.request(method, path, headers=headers, json={} if method == "POST" else None).status_code == expected


def test_tenant_isolation(client, demo):
    cid = demo["claim"]["id"]
    for path in ("damage", "estimate", "fraud"):
        assert client.get(f"/v1/claims/{cid}/{path}", headers=OTHER).status_code == 404
    assert client.post(f"/v1/claims/{cid}/triage", headers=OTHER).status_code == 404
    assert client.post(f"/v1/claims/{cid}/override", headers=OTHER, json={"route": "siu", "reason": "trying another tenant"}).status_code == 404
    with db.tx() as c:                                                                       # the same phone number in another tenant must not link people
        body = scenario.load()["steps"][0]["calls"][0]["body"]
        pol = c.execute("SELECT policy_number FROM policies p JOIN tenants t ON t.id = p.tenant_id WHERE t.name LIKE 'Second%%' LIMIT 1").fetchone()["policy_number"]
    r = client.post("/v1/claims", headers=bearer("other", "intake"), json={**body, "policy_number": pol, "loss_at": "2026-01-05T10:00:00Z", "police_report_text": None}).json()
    assert r["claimant"]["matched_existing_person"] is False

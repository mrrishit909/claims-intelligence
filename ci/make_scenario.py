"""Write web/scenario.json: the demo claim (a seeded ring member filing under a slightly different name) and six drawn photos.

    python -m ci.make_scenario

Deterministic: the world is rebuilt from its seed, and photo seeds are searched until five show only bumper and fender
damage and one also draws a low-confidence finding elsewhere (so the adjuster override step has something real to reject).
"""
import base64
import datetime
import json

import numpy as np

from . import vision, world
from .seed import TENANTS
from core import db


def pick_member(w):
    lag = datetime.timedelta(days=world.MATURE_DAYS + 30)
    party = {p["id"]: p for p in w["parties"]}
    claimant = {c: party[pid]["person"] for c, pid, role in w["links"] if role == "claimant"}
    best = None
    for r, ring in enumerate(w["rings"]):
        for m in ring["members"]:
            mine = [k for i, k in enumerate(w["claims"]) if claimant[i] == m and k["fraud"] and k["shop"] == ring["shop"] and k["reported_at"] + lag <= w["now"]]
            pols = [i for i, h in enumerate(w["holder"]) if h == m and w["policies"][i]["coverage"]["collision"] and w["policies"][i]["coverage"]["vehicle_class"] != "luxury"]
            if len(mine) >= 3 and pols and (best is None or len(mine) > best[2]):
                best = (r, m, len(mine), pols[0])
    return best


def pick_photos():
    clean, odd = [], None
    for seed in range(1000, 1400):
        img, _, _, _ = vision.synth(np.random.default_rng(seed), damage_on=[1, 2])
        found, _, _ = vision.findings(img)
        parts = {f["object_class"] for f in found}
        extra = [f for f in found if f["object_class"] not in ("bumper", "fender")]
        if parts == {"bumper", "fender"} and all(f["confidence"] >= 0.85 for f in found) and len(clean) < 5:
            clean.append((seed, img))
        elif odd is None and {"bumper", "fender"} <= parts and len(extra) == 1 and extra[0]["confidence"] < vision.LOW_CONFIDENCE:
            odd = (seed, img)
        if len(clean) == 5 and odd:
            return clean[:3] + [odd] + clean[3:]
    raise RuntimeError("no suitable photo set found")


def main():
    w = world.build(TENANTS["acme"][1], TENANTS["acme"][2])
    r, m, n, pol = pick_member(w)
    person, policy, shop = w["persons"][m], w["policies"][pol], w["shops"][w["rings"][r]["shop"]]
    photos = pick_photos()
    report = ("METRO POLICE DEPARTMENT - TRAFFIC COLLISION REPORT\nReport No: PR-2026-048812\nDate of incident: {{loss_date}}\nLocation: Alder Ave at 4th St\nVehicles involved: 2\n"
              "Injuries reported: no\nWitnesses: none\nNarrative: Vehicle 1 states it was struck on the front left while turning. Vehicle 2 left before officers arrived.")
    C = lambda key, who, method, path, body=None: {"key": key, "as": who, "method": method, "path": path, **({"body": body} if body is not None else {})}      # noqa: E731
    k = "/v1/claims/{{claim.id}}"
    s = {"service": "claims-intelligence", "run": "demo-1", "tokens": {"intake": "acme-intake-demo", "adjuster": "acme-adjuster-demo", "siu": "acme-siu-demo", "admin": "acme-admin-demo"},
         "photo_seeds": [p[0] for p in photos],
         "steps": [
             {"title": "Submit a collision claim", "say": "First notice of loss: a policyholder reports a collision, names a repair shop, and uploads six photos and a police report. Contact details are hashed on the way in.",
              "calls": [C("claim", "intake", "POST", "/v1/claims", {"policy_number": policy["number"], "loss_type": "collision", "loss_at": "{{days_ago_2}}", "injury": False,
                                                                   "claimant": {"name": f"{person['first'][0]}. {person['last']}", "phone": person["phone"], "address": person["address"]},
                                                                   "repair_shop": shop["name"], "police_report_text": report}),
                        C("media", "intake", "POST", k + "/media", {"images": [{"filename": f"photo_{i + 1}.png", "content_base64": base64.b64encode(vision.png(img)).decode()} for i, (_, img) in enumerate(photos)]})]},
             {"title": "Find the damage", "say": "A job runs the pipeline. The vision model marks damaged pixels and names the part they are on; each finding carries a severity and a confidence.",
              "calls": [C("job", "adjuster", "POST", k + ":analyze"), C("damage", "adjuster", "GET", k + "/damage")]},
             {"title": "Price the repair", "say": "Findings are merged per part and joined to a parts and labour catalogue for this vehicle class and region. The range reflects how sure the model is and whether a borderline part is repaired or replaced.",
              "calls": [C("estimate", "adjuster", "GET", k + "/estimate")]},
             {"title": "Look at who is connected", "say": "The claimant filed under an initial, but the phone and address match an existing person. That person, the people who share their details, and the repair shop have history.",
              "calls": [C("fraud", "siu", "GET", k + "/fraud")]},
             {"title": "Route the claim", "say": "The fraud score is above the referral threshold, so the claim goes to special investigations, with the reasons that moved the score.",
              "calls": [C("triage", "adjuster", "POST", k + "/triage")]},
             {"title": "An adjuster overrides a finding", "say": "One low-confidence finding is not damage. The adjuster rejects it with a reason; the estimate is recalculated and the correction is kept as a training label.",
              "calls": [C("override", "adjuster", "POST", k + "/override", {"finding_id": "{{damage.low_confidence_finding_id}}", "decision": "rejected", "reason": "Reflection on the panel, not damage. Checked against the other photos."}),
                        C("estimate2", "adjuster", "GET", k + "/estimate"), C("audit", "admin", "GET", "/v1/audit?limit=8")]}]}
    (db.ROOT / "web" / "scenario.json").write_text(json.dumps(s, indent=1))
    print(f"ring {r}, member {m} with {n} matured fraud claims at {shop['name']}; policy {policy['number']}; photo seeds {s['photo_seeds']}")


if __name__ == "__main__":
    main()

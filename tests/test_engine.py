"""Unit tests: entity resolution, time-respecting features, the fraud model's monotone constraint, estimates, parsing, vision."""
import datetime

import numpy as np
import pytest

from ci import estimate, graph, vision, world


def test_name_matching_rules():
    assert graph.name_sim("Jordan Castell", "Castell, Jordan") == pytest.approx(1.0)
    assert graph.name_sim("Jordan Castell", "J. Castell") > 0.9
    assert graph.same_entity("Jordan Castell", "Jordan Casetll", shared=1)            # a typo, one shared detail
    assert not graph.same_entity("Jordan Castell", "Avery Castell", shared=1)         # same household, different person
    assert not graph.same_entity("Jordan Castell", "Jordan Castell", shared=0)        # a common name alone is not identity
    assert graph.same_entity("Jordan Castell", "Jordan Castel", shared=2)


def test_resolution_merges_spellings_but_not_housemates():
    P = lambda name, **ids: {"name": name, "ids": ids}      # noqa: E731
    parties = [P("Emery Barlow", phone="p1", address="a1"), P("E. Barlow", phone="p1"), P("Barlow, Emery", address="a1", bank="b1"), P("Quinn Barlow", address="a1"), P("Emery Barlow", phone="p9")]
    ent = graph.resolve(parties)
    assert ent[0] == ent[1] == ent[2] and ent[3] != ent[0] and ent[4] != ent[0]
    assert graph.pair_scores(ent, [1, 1, 1, 2, 3]) == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "merged_pairs": 3, "true_pairs": 3}
    base = graph.resolve(parties, baseline=True)
    assert base[1] != base[0]                                                          # the exact-name shortcut misses the initial


@pytest.fixture(scope="module")
def small():
    w = world.build(0.05, seed=3)
    ent = graph.resolve(w["parties"])
    return w, ent, graph.bulk_features(w, ent), np.array([k["fraud"] for k in w["claims"]], int)


def test_features_never_see_the_future(small):
    w, ent, x, y = small
    col = graph.FEATURES.index("entity_prior_suspicious")
    party_i = {p["id"]: i for i, p in enumerate(w["parties"])}
    claimant = {c: ent[party_i[pid]] for c, pid, role in w["links"] if role == "claimant"}
    lag = datetime.timedelta(days=world.MATURE_DAYS)
    for i in np.flatnonzero(x[:, col] > 0)[:40]:                                       # recount by brute force
        earlier = [k for j, k in enumerate(w["claims"][:i]) if claimant[j] == claimant[i]]
        assert x[i, col] == sum(k["fraud"] and k["reported_at"] + lag <= w["claims"][i]["reported_at"] for k in earlier)
        assert x[i, graph.FEATURES.index("entity_prior_claims")] == len(earlier)
    first = {}
    for i in range(len(w["claims"])):
        first.setdefault(claimant[i], i)
    assert all(x[i, col] == 0 for i in first.values())                                 # nobody's first claim has a history


def test_fraud_model_beats_baselines_and_respects_the_monotone_constraint(small):
    w, ent, x, y = small
    ev, model = graph.evaluate(x, y)
    rows = {r["name"]: r for r in ev["rows"]}
    assert rows["graph + claim features"]["average_precision"] > rows["claim features only"]["average_precision"] > rows["red-flag checklist"]["average_precision"]
    med = np.median(x, axis=0)
    for name in ("shop_suspicious_share", "linked_prior_suspicious", "entity_prior_suspicious"):
        j = graph.FEATURES.index(name)
        grid = np.tile(med, (6, 1))
        grid[:, j] = np.linspace(0, 1 if name.endswith("share") else 5, 6)
        s = model.predict_proba(grid)[:, 1]
        assert (np.diff(s) >= -1e-9).all(), name                                       # more bad history never lowers the score
    rings = graph.ring_recovery(w, ent, x)
    assert rings["seeded_rings_touched"] >= rings["seeded_rings"] - 1


def test_estimate_rules_and_coverage():
    F = lambda part, s, c=0.9: {"object_class": part, "severity": s, "confidence": c}      # noqa: E731
    e = estimate.build([F("bumper", 0.4), F("fender", 0.05), F("door", 0.01)], "sedan", "midwest")
    ops = {i["part"]: i["operation"] for i in e["line_items"]}
    assert ops == {"bumper": "replace", "fender": "repair"}                               # 1% of a door is ignored
    bumper = next(i for i in e["line_items"] if i["part"] == "bumper")
    full = 420 + 2.5 * 52 + 2.5 * 56
    assert bumper["low"] == pytest.approx(full * 0.85) and bumper["high"] == pytest.approx(full * 1.15)
    border = estimate.build([F("fender", 0.2)], "sedan", "midwest")["line_items"][0]
    assert border["operation"] == "repair or replace" and border["high"] > border["low"]
    unsure = estimate.build([F("bumper", 0.4, 0.6)], "sedan", "midwest")
    assert unsure["total_high"] - unsure["total_low"] > e["line_items"][0]["high"] - e["line_items"][0]["low"]     # lower confidence widens the range
    pol = {"effective_from": datetime.date(2025, 1, 1), "effective_to": datetime.date(2027, 1, 1), "coverage_json": {"collision": True}, "deductible": 500}
    assert estimate.coverage(pol, "collision", datetime.date(2026, 6, 1), {"total_low": 300, "total_high": 900}) == {"covered": True, "issues": [], "deductible": 500.0, "payable_low": 0.0, "payable_high": 400.0}
    no = estimate.coverage({**pol, "coverage_json": {"collision": False}}, "collision", datetime.date(2028, 1, 1), {"total_low": 300, "total_high": 900})
    assert not no["covered"] and len(no["issues"]) == 2 and no["payable_high"] == 0


def test_police_report_parser_and_cross_checks():
    text = "Report No: PR-2026-048812\nDate of incident: 2026-10-02\nLocation: Alder Ave at 4th St\nVehicles involved: 2\nInjuries reported: no\nWitnesses: none"
    out = estimate.parse_report(text)
    assert out == {"report_number": "PR-2026-048812", "incident_date": "2026-10-02", "location": "Alder Ave at 4th St", "vehicles_involved": 2, "injuries_reported": False, "witnesses": "none", "fields_found": 6}
    assert estimate.parse_report("scanned page with nothing readable")["fields_found"] == 0
    assert len(estimate.report_mismatches(out, datetime.date(2026, 10, 5), injury_claimed=True)) == 2
    assert estimate.report_mismatches(out, datetime.date(2026, 10, 2), injury_claimed=False) == []


def test_uploads_are_validated_by_content():
    img, _, _, _ = vision.synth(np.random.default_rng(1))
    assert vision.decode(vision.png(img)).shape == (96, 96, 3)
    for bad in (b"<script>alert(1)</script>", b"GIF89a....", b"\x89PNG\r\n\x1a\n" + b"garbage" * 10, b"\x89PNG" * 600_000):
        with pytest.raises(ValueError):
            vision.decode(bad)


def test_numpy_convolution_matches_a_direct_loop():
    rng = np.random.default_rng(0)
    x, w, b = rng.normal(size=(2, 5, 6)), rng.normal(size=(3, 2, 3, 3)), rng.normal(size=3)
    pad = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    want = np.array([[[(pad[:, i:i + 3, j:j + 3] * w[o]).sum() + b[o] for j in range(6)] for i in range(5)] for o in range(3)])
    assert np.allclose(vision._conv(x, w, b), want)


def test_vision_finds_seeded_damage_on_the_right_parts():
    hits = total = extra = 0
    for seed in range(200, 240):
        img, part, dmg, _ = vision.synth(np.random.default_rng(seed))
        want = {vision.PARTS[c] for c in range(1, 6) if (dmg & (part == c)).sum() >= vision.MIN_PIXELS}
        found, part_pred, dmg_p = vision.findings(img)
        got = {f["object_class"] for f in found}
        hits, total, extra = hits + len(want & got), total + len(want), extra + len(got - want)
        assert (part_pred == part).mean() > 0.9 and dmg_p.shape == (96, 96) and all(0 < f["severity"] <= 1 and 0.5 <= f["confidence"] <= 1 for f in found)
    assert hits / total > 0.9 and extra < 0.2 * total
    clean, _, _, _ = vision.synth(np.random.default_rng(5), n_damage=0)
    assert len(vision.findings(clean)[0]) <= 1

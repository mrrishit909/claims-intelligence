"""fraud-graph: entity resolution over party records, time-respecting graph features, the fraud model and its baselines.

A feature for a claim only uses what was knowable when it was reported: earlier claims, and fraud outcomes that had
already come back from investigation (MATURE_DAYS later). The API computes the same features with SQL; a test
checks both paths agree.
"""
import datetime
import difflib
from collections import defaultdict, deque

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from .world import LOSS_TYPES, MATURE_DAYS

ER_VERSION, FRAUD_VERSION = "er-rules-1.0.0", "fraud-gb-monotone-1.0.0"
FEATURES = ["amount", "days_since_policy_start", "report_lag_days", "injury", "has_attorney", "loss_type",
            "entity_prior_claims", "entity_prior_suspicious", "shop_prior_claims", "shop_suspicious_share", "attorney_suspicious_share",
            "linked_entities", "linked_prior_suspicious"]
N_PLAIN = 6                                    # the first six need no graph
# Business constraint: more known-bad history around a claim can never lower its score (and later reporting never lowers it).
MONOTONE = [0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1]
LABELS = {"entity_prior_suspicious": "claimant has earlier claims confirmed as fraud", "shop_suspicious_share": "repair shop has a high share of confirmed-fraud claims",
          "attorney_suspicious_share": "attorney has a high share of confirmed-fraud claims", "linked_prior_suspicious": "people sharing the claimant's phone, address, bank or device have confirmed-fraud claims",
          "linked_entities": "claimant shares contact or payment details with other claimants", "report_lag_days": "delay between loss and report",
          "days_since_policy_start": "time between policy start and loss", "amount": "amount claimed", "injury": "injury claimed", "has_attorney": "attorney involved from the start",
          "entity_prior_claims": "claimant's earlier claims", "shop_prior_claims": "repair shop's claim volume", "loss_type": "type of loss"}


# ---------------------------------------------------------------- entity resolution

def split_name(name):
    n = name.lower().replace(".", "").strip()
    if "," in n:
        last, first = (x.strip() for x in n.split(",", 1))
    else:
        first, _, last = n.rpartition(" ")
    return first, last


def name_sim(a, b):
    """0..1: last names by edit similarity, first names equal or matching an initial."""
    (fa, la), (fb, lb) = split_name(a), split_name(b)
    first = 1.0 if fa == fb else 0.8 if fa and fb and (len(fa) == 1 or len(fb) == 1) and fa[0] == fb[0] else 0.0
    return 0.7 * difflib.SequenceMatcher(None, la, lb).ratio() + 0.3 * first


def same_entity(name_a, name_b, shared):
    """Two party records are one person if the names agree and they share a contact detail, or the names are close and they share two."""
    s = name_sim(name_a, name_b)
    return (s >= 0.88 and shared >= 1) or (s >= 0.75 and shared >= 2)


def resolve(parties, baseline=False, max_bucket=80):
    """-> entity index per party record. Blocking: only records sharing an identifier hash are compared.
    baseline=True is the usual shortcut: identical name string plus one shared identifier."""
    parent = list(range(len(parties)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    buckets = defaultdict(list)
    for i, p in enumerate(parties):
        for h in p["ids"].values():
            buckets[h].append(i)
    shared = defaultdict(int)
    for members in buckets.values():
        if 1 < len(members) <= max_bucket:      # ponytail: a hub identifier (a call-centre number) is skipped, not weighted down
            for a in range(len(members)):
                for b in range(a + 1, len(members)):
                    shared[(members[a], members[b])] += 1
    for (i, j), n in shared.items():
        ok = parties[i]["name"].lower() == parties[j]["name"].lower() if baseline else same_entity(parties[i]["name"], parties[j]["name"], n)
        if ok:
            parent[find(i)] = find(j)
    roots = {}
    return [roots.setdefault(find(i), len(roots)) for i in range(len(parties))]


def pair_scores(pred, truth):
    """Pairwise precision / recall of a clustering against the true person behind each record."""
    def pairs(keys):
        c = defaultdict(int)
        for k in keys:
            c[k] += 1
        return sum(n * (n - 1) // 2 for n in c.values())
    both, p, t = pairs(zip(pred, truth)), pairs(pred), pairs(truth)
    prec, rec = both / max(1, p), both / max(1, t)
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(2 * prec * rec / max(1e-9, prec + rec), 4), "merged_pairs": p, "true_pairs": t}


# ---------------------------------------------------------------- features, in time order

def bulk_features(w, entity):
    """One row per claim (already sorted by report time), using only earlier claims and matured fraud outcomes."""
    party_i = {p["id"]: i for i, p in enumerate(w["parties"])}
    by_claim = defaultdict(list)
    for c, pid, role in w["links"]:
        by_claim[c].append((party_i[pid], role))
    ent_n, ent_bad, shop_n, shop_bad, atty_n, atty_bad = (defaultdict(int) for _ in range(6))
    id_ents = defaultdict(set)
    pending, rows = deque(), []
    lag = datetime.timedelta(days=MATURE_DAYS)
    for i, c in enumerate(w["claims"]):
        while pending and pending[0][0] <= c["reported_at"]:           # investigations that have come back by now
            _, e, s, a = pending.popleft()
            ent_bad[e] += 1
            if s is not None:
                shop_bad[s] += 1
            if a is not None:
                atty_bad[a] += 1
        claimant = next(pi for pi, role in by_claim[i] if role == "claimant")
        e = entity[claimant]
        linked = set()
        for h in w["parties"][claimant]["ids"].values():
            linked |= id_ents[h]
        linked.discard(e)
        s, a = c["shop"], c["attorney"]
        rows.append([c["amount"], c["days_since_policy_start"], c["report_lag_days"], int(c["injury"]), int(a is not None), LOSS_TYPES.index(c["loss_type"]),
                     ent_n[e], ent_bad[e], shop_n[s] if s is not None else 0, shop_bad[s] / shop_n[s] if s is not None and shop_n[s] else 0.0,
                     atty_bad[a] / atty_n[a] if a is not None and atty_n[a] else 0.0, len(linked), sum(ent_bad[x] for x in linked)])
        ent_n[e] += 1
        if s is not None:
            shop_n[s] += 1
        if a is not None:
            atty_n[a] += 1
        for pi, _ in by_claim[i]:
            for h in w["parties"][pi]["ids"].values():
                id_ents[h].add(entity[pi])
        if c["fraud"]:
            pending.append((c["reported_at"] + lag, e, s, a))
    return np.array(rows, float)


def rules_score(x):
    """Baseline: the red-flag checklist an adjuster would use, as a count."""
    return ((x[:, 2] > 10).astype(int) + (x[:, 1] < 30) + ((x[:, 3] > 0) & (x[:, 4] > 0)) + (x[:, 0] > np.percentile(x[:, 0], 90)))


def train(x, y, cols=None):
    cols = list(range(len(FEATURES))) if cols is None else cols
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_depth=4, monotonic_cst=[MONOTONE[c] for c in cols],
                                          categorical_features=[cols.index(5)], random_state=0).fit(x[:, cols], y)


def evaluate(x, y):
    """Time split: fit on the first 70% of claims, score the most recent 30%."""
    cut = int(len(y) * 0.7)
    plain = list(range(N_PLAIN))
    full, no_graph = train(x[:cut], y[:cut]), train(x[:cut], y[:cut], plain)
    scores = {"graph + claim features": full.predict_proba(x[cut:])[:, 1], "claim features only": no_graph.predict_proba(x[cut:, plain])[:, 1],
              "red-flag checklist": rules_score(x[cut:]).astype(float)}
    yt, k = y[cut:], max(1, int(0.02 * (len(y) - cut)))
    out = {"n_train": cut, "n_test": len(y) - cut, "fraud_rate_test": round(float(yt.mean()), 4), "referral_budget": k, "rows": []}
    for name, s in scores.items():
        top = np.argsort(-s, kind="stable")[:k]
        out["rows"].append({"name": name, "average_precision": round(float(average_precision_score(yt, s)), 3), "precision_at_budget": round(float(yt[top].mean()), 3),
                            "fraud_caught_at_budget": round(float(yt[top].sum() / max(1, yt.sum())), 3)})
    return out, full


def reasons(model, x_row, medians, top=4):
    """Reason codes: how much the score falls if one fact about this claim is replaced by a typical value."""
    base = float(model.predict_proba([x_row])[0, 1])
    out = []
    for j, name in enumerate(FEATURES):
        alt = np.array(x_row, float)
        alt[j] = medians[j]
        d = base - float(model.predict_proba([alt])[0, 1])
        if d > 0.01:
            out.append({"feature": name, "reason": LABELS[name], "value": round(float(x_row[j]), 3), "contribution": round(d, 3)})
    return base, sorted(out, key=lambda r: -r["contribution"])[:top]


def ring_recovery(w, entity, x):
    """Community detection: connected components of entities joined by shared identifiers. A component counts as a suspected ring
    when it holds four or more claimants. Scored against the seeded rings."""
    party_i = {p["id"]: i for i, p in enumerate(w["parties"])}
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    id_ents = defaultdict(set)
    for p, e in zip(w["parties"], entity):
        for h in p["ids"].values():
            id_ents[h].add(e)
    for ents in id_ents.values():
        ents = list(ents)
        for b in ents[1:]:
            parent[find(ents[0])] = find(b)
    comp = defaultdict(set)
    truth = {}
    for c, pid, role in w["links"]:
        if role == "claimant":
            e = entity[party_i[pid]]
            comp[find(e)].add(e)
            truth[e] = w["ring_of"].get(w["parties"][party_i[pid]]["person"])
    suspected = [ents for ents in comp.values() if len(ents) >= 4]
    hit = sum(1 for ents in suspected if sum(truth.get(e) is not None for e in ents) >= 0.5 * len(ents))
    found = {truth[e] for ents in suspected for e in ents if truth.get(e) is not None}
    return {"suspected_rings": len(suspected), "of_which_mostly_seeded_members": hit, "seeded_rings": len(w["rings"]), "seeded_rings_touched": len(found)}

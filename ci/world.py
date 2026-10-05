"""Deterministic synthetic claims book: policies, claims, the people and businesses on them, and seeded fraud rings.

Every person, business, address and number is invented. `build()` is pure, so the seed, the evaluation and the tests
share one world. Each claim lists its own party records (the same person appears again and again, spelled differently
and with different contact details), which is what entity resolution has to undo.
"""
import datetime
import hashlib
import random
import uuid

FIRST = "Avery Blake Casey Devon Emery Finley Harper Jordan Kendall Logan Morgan Parker Quinn Reese Rowan Sage Taylor Alex Jamie Robin Drew Skyler Cameron Dana Elliot".split()
LAST = ("Abbott Barlow Castell Draper Ellery Fenwick Garrow Hollis Ingram Jessop Kirkby Lowell Merrow Norcott Oakes Pruett Quill Radley Stanton Thorne Underhill Vance Whitlow Yardley "
        "Ashby Brandt Corwin Dunmore Eastman Farrow Granger Hadley Ives Jarrow Keating Lindqvist Marsh Nolan Orrin Pike").split()
SHOP_WORDS = "Apex Harbor Summit Cedar Ironwood Beacon Lantern Meridian Kestrel Juniper Quarry Copper Northgate Riverside Orchard Pinnacle".split()
LOSS_TYPES = ["collision", "comprehensive", "glass", "theft", "bodily_injury"]
REGIONS = ["northeast", "southeast", "midwest", "west"]
VEHICLES = ["sedan", "suv", "truck", "luxury"]
IDENT = ["phone", "address", "bank", "device"]
MATURE_DAYS = 60          # how long an investigation takes: a claim's fraud label is known this long after it is reported


def digest(kind, value, salt="demo-salt"):
    """Identifiers are stored only as salted hashes; equality is all the graph needs."""
    return hashlib.sha256(f"{salt}|{kind}|{value}".encode()).hexdigest()[:24]


def name_variant(rng, first, last):
    r = rng.random()
    if r < 0.55:
        return f"{first} {last}"
    if r < 0.7:
        return f"{first[0]}. {last}"
    if r < 0.8:
        return f"{last}, {first}"
    i = rng.randrange(1, len(last) - 1)
    typo = last[:i] + last[i + 1] + last[i] + last[i + 2:] if rng.random() < 0.5 else last[:i] + last[i + 1:]
    return f"{first} {typo}"


def build(scale=1.0, seed=17, today=None):
    rng = random.Random(seed)
    today = today or datetime.datetime.now(datetime.UTC).date()
    now = datetime.datetime.combine(today, datetime.time(12), datetime.UTC)
    uid = lambda: uuid.UUID(int=rng.getrandbits(128), version=4)      # noqa: E731
    n_pol, n_claim, n_person = int(100_000 * scale), int(50_000 * scale), int(70_000 * scale)
    n_shop, n_atty, n_ring = max(30, int(1500 * scale)), max(10, int(300 * scale)), max(3, int(25 * scale))

    persons = [{"first": rng.choice(FIRST), "last": rng.choice(LAST), "phone": f"555-{i:07d}", "address": f"{rng.randrange(1, 9999)} {rng.choice(LAST)} St #{i}",
                "bank": f"BANK{i:08d}", "device": f"DEV{i:08d}"} for i in range(n_person)]
    shops = [{"id": uid(), "name": f"{rng.choice(SHOP_WORDS)} {rng.choice(['Auto Body', 'Collision', 'Motor Works', 'Paint & Body'])} {i:04d}", "ring": None} for i in range(n_shop)]
    attys = [{"id": uid(), "name": f"{rng.choice(LAST)} & {rng.choice(LAST)} Law {i:03d}", "ring": None} for i in range(n_atty)]

    # ---- policies -------------------------------------------------------------------------------------------
    policies, holder = [], []
    for i in range(n_pol):
        p = rng.randrange(n_person)
        start = today - datetime.timedelta(days=rng.randrange(30, 1500))
        holder.append(p)
        policies.append({"id": uid(), "number": f"POL-{i:07d}", "product": "personal_auto", "from": start, "to": start + datetime.timedelta(days=365 * 5),
                         "coverage": {"collision": rng.random() < 0.85, "comprehensive": rng.random() < 0.8, "bodily_injury_limit": rng.choice([25_000, 50_000, 100_000]),
                                      "vehicle_class": rng.choice(VEHICLES), "region": rng.choice(REGIONS)}, "deductible": rng.choice([250, 500, 500, 1000])})
    by_person = {}
    for i, p in enumerate(holder):
        by_person.setdefault(p, []).append(i)

    # ---- rings: a shop, a lawyer and 6-12 policyholders who share addresses, devices and bank accounts ------------
    rings, ring_of = [], {}
    with_policy = [p for p, v in by_person.items() if v]
    for r in range(n_ring):
        members = rng.sample(with_policy, rng.randint(6, 12))
        shop, atty = shops[r], attys[r]
        shop["ring"] = atty["ring"] = r
        addrs = [f"{rng.randrange(1, 999)} Ring Rd Unit {r}-{k}" for k in range(rng.randint(2, 3))]
        for m in members:
            ring_of[m] = r
            persons[m]["address"] = rng.choice(addrs)
            if rng.random() < 0.4:
                persons[m]["device"] = f"RINGDEV{r:03d}-{rng.randrange(2)}"
            if rng.random() < 0.3:
                persons[m]["bank"] = f"RINGBANK{r:03d}"
            if rng.random() < 0.2:
                persons[m]["phone"] = f"555-R{r:03d}-{rng.randrange(2)}"
        rings.append({"members": members, "shop": r, "attorney": r})

    # ---- claims ---------------------------------------------------------------------------------------------
    claims, parties, links = [], [], []

    def party(person, when, role, claim_i):
        """A fresh party record for this claim: a spelling of the name and whichever contact details were captured."""
        ps = persons[person]
        ids = {k: digest(k, ps[k]) for k in IDENT if rng.random() < 0.85}
        if role == "claimant" and not ids:
            ids["phone"] = digest("phone", ps["phone"])
        pid = uid()
        parties.append({"id": pid, "type": "person", "name": name_variant(rng, ps["first"], ps["last"]), "ids": ids, "person": person, "first_seen": when})
        links.append((claim_i, pid, role))

    def add_claim(pol_i, ring=None):
        pol = policies[pol_i]
        span = (today - pol["from"]).days
        early = ring is not None and rng.random() < 0.5
        loss_day = pol["from"] + datetime.timedelta(days=rng.randrange(3, 45) if early and span > 50 else rng.randrange(1, max(2, span)))
        fraud = (rng.random() < 0.85) if ring is not None else (rng.random() < 0.012)
        kind = rng.choices(LOSS_TYPES, [35, 8, 2, 5, 50] if ring is not None else [52, 18, 14, 6, 10])[0]
        lag = rng.expovariate(1 / (9 if fraud else 2.5))
        amount = rng.lognormvariate(8.1, 0.8) if kind == "bodily_injury" else rng.lognormvariate(7.4, 0.7)
        if fraud:
            amount *= rng.uniform(1.2, 2.2)
        loss_at = datetime.datetime.combine(loss_day, datetime.time(rng.randrange(24), rng.randrange(60)), datetime.UTC)
        reported = min(loss_at + datetime.timedelta(days=lag), now - datetime.timedelta(hours=1, milliseconds=len(claims)))      # distinct timestamps: "earlier" must be unambiguous
        i = len(claims)
        use_shop = kind != "bodily_injury" or rng.random() < 0.5
        shop = (rings[ring]["shop"] if rng.random() < 0.85 else rng.randrange(n_shop)) if ring is not None else (rng.randrange(n_shop) if use_shop and rng.random() < 0.7 else None)
        atty = (rings[ring]["attorney"] if rng.random() < 0.8 else None) if ring is not None else (rng.randrange(n_atty) if rng.random() < (0.3 if kind == "bodily_injury" else 0.03) else None)
        claims.append({"id": uid(), "number": f"CLM-{i:07d}", "policy": pol_i, "loss_type": kind, "loss_at": loss_at, "reported_at": reported, "amount": round(amount, 2),
                       "fraud": fraud, "ring": ring, "shop": shop, "attorney": atty, "injury": kind == "bodily_injury" or rng.random() < 0.05,
                       "days_since_policy_start": (loss_day - pol["from"]).days, "report_lag_days": (reported - loss_at).total_seconds() / 86400})
        party(holder[pol_i], reported, "claimant", i)
        if ring is not None and rng.random() < 0.3:
            party(rng.choice(rings[ring]["members"]), reported, "witness", i)
        elif rng.random() < 0.08:
            party(rng.randrange(n_person), reported, "witness", i)

    for r, ring in enumerate(rings):
        for m in ring["members"]:
            for _ in range(rng.randint(2, 4)):
                add_claim(rng.choice(by_person[m]), r)
    while len(claims) < n_claim:
        add_claim(rng.randrange(n_pol))
    order = sorted(range(len(claims)), key=lambda i: claims[i]["reported_at"])
    remap = {old: new for new, old in enumerate(order)}
    claims = [claims[i] for i in order]
    links = [(remap[c], p, role) for c, p, role in links]
    return {"now": now, "today": today, "persons": persons, "policies": policies, "holder": holder, "shops": shops, "attorneys": attys, "rings": rings, "ring_of": ring_of,
            "claims": claims, "parties": parties, "links": links}

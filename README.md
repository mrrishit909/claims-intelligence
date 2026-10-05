# Insurance Claims Triage, Fraud & Damage Intelligence Platform

A claims pipeline for a property and casualty insurer: take in a claim with photos and a police report, find and measure the damage,
price the repair against a parts and labour catalogue, work out who the claimant is connected to, route the claim (straight-through,
adjuster or special investigations) with reasons, and keep every human correction as a training label.

Built from blueprint 5 of an "Enterprise SaaS + AI" build book as a **vertical slice**: the demo scenario end to end, with the
platform parts real and the rest listed under [Not built](#not-built-and-why).

**People, businesses, policies and claims are synthetic. The "photos" are drawings made by a script, and the damage model has only ever
seen such drawings. Nothing here accuses a real person or business of anything.**

## Run it

```bash
docker compose up --build        # migrates, seeds (about 25 s), serves http://localhost:8105/ui/
docker compose run --rm test     # 22 tests against a throwaway database
```

Open http://localhost:8105/ui/ and press **Run all steps**, or `make bootstrap demo`. API docs at `/docs`.
Demo tokens (local only): `acme-intake-demo`, `acme-adjuster-demo`, `acme-siu-demo`, `acme-admin-demo`.

## The demo, step by step

1. First notice of loss for a collision: six photos and a police report. The claimant files as "E. Barlow"; the phone and address match an existing person ("Emery Barlow"). Contact details are hashed on the way in.
2. A job runs the pipeline. The vision model marks damage on the bumper and fender in all six photos, and one low-confidence finding on a headlight in one photo.
3. Findings are merged per part and priced: replace the bumper, repair the fender, replace the headlight: $1,139 to $1,656 before the $500 deductible.
4. The person behind the claim has 4 earlier claims confirmed as fraud, all repaired at the shop named on this claim (49% of that shop's 57 earlier claims were confirmed fraud). Six other people share this person's contact details.
5. Fraud score 0.76 against a referral threshold of 0.19: routed to special investigations, with the reasons that moved the score.
6. The adjuster rejects the headlight finding ("reflection, not damage"). The estimate drops to $914 to $1,279 and the correction is stored as a label with the model version.

## Architecture

```mermaid
flowchart LR
  UI[Web UI] --> API
  subgraph API[FastAPI monolith]
    IN[claim-intake<br/>hash identifiers, resolve claimant] 
    MS[media-service<br/>validate, hash, de-duplicate]
    TR[triage-engine]
    WB[adjuster workbench<br/>overrides to labels]
  end
  subgraph W[worker: analyse job]
    DV[damage-vision<br/>U-Net, numpy inference] --> EE[estimate-engine<br/>+ policy-engine]
    DP[document-parser]
    FG[fraud-graph<br/>SQL features, monotone GBM]
  end
  API -->|tenant tx, RLS| PG[(PostgreSQL 16)]
  W --> PG
  T[offline: train_vision.py<br/>PyTorch] -.weights .npz.-> DV
```

| Piece | How it works |
|---|---|
| Intake | Phone, address, bank and device are stored only as salted hashes. A new claimant record is compared with existing records that share a hash; name similarity plus shared details decides whether it is the same person. |
| Media | Uploads are accepted by content (PNG or JPEG magic bytes, decodable, size limits), stored by SHA-256, and a photo sent twice to a claim is kept once. |
| Damage vision | A small U-Net segments five car parts and damaged pixels. Training uses PyTorch; serving is a 30-line numpy forward pass over exported weights, verified equal to PyTorch at export. Each finding has a severity (share of the part's area) and a confidence. |
| Estimate | Per-part severity chooses ignore, repair or replace; parts, labour and paint come from a mock catalogue by vehicle class and region; the low/high range widens with lower confidence and for borderline parts. |
| Fraud graph | Entity resolution over all party records; features that use only earlier claims and fraud outcomes already known at the time; gradient boosting with monotone constraints. |
| Triage | Special investigations if the score is at or above the referral threshold; otherwise an adjuster if any complexity check fires (injury, high estimate, low-confidence finding, coverage issue, document mismatch); otherwise straight-through. |
| Feedback | Rejecting or confirming a finding, or changing the route, requires a reason and writes a label (target, decision, reason, model version). |
| Platform | Row-level security per tenant, Postgres job queue, idempotent writes, hash-chained audit log, `/metrics`. |

## Data model

`migrations/002_claims.sql` follows the blueprint (policies, parties, claims, claim_parties, claim_documents, claim_media,
damage_findings, estimates, fraud_signals, triage_decisions, graph_edges); additions are marked `(+)`.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/v1/claims` | Create a claim (FNOL) |
| POST | `/v1/claims/{id}/media` | Upload claim photos |
| POST | `/v1/claims/{id}:analyze` | 202 + job: document, vision, estimate and fraud pipelines |
| GET | `/v1/claims/{id}/damage` | Damage overlays and confidence |
| GET | `/v1/claims/{id}/estimate` | Repair range, line items, what the policy pays |
| GET | `/v1/claims/{id}/fraud` | Explainable signals and connected entities |
| POST | `/v1/claims/{id}/triage` | Route with reason codes |
| POST | `/v1/claims/{id}/override` | Human override with a reason |

Contract: [`docs/openapi.json`](docs/openapi.json).

## Measured

[`docs/evaluation.md`](docs/evaluation.md) (`python -m ci.evaluate`) and [`docs/performance.md`](docs/performance.md).

| Component | Result | Baseline |
|---|---|---|
| Entity resolution (pairwise) | precision 0.9995, recall 0.9957 | identical name + one shared detail: recall 0.345 |
| Fraud caught when referring the top 2% of claims (latest 15,000 held out) | 54.6% of all fraud, 47.7% precision | claim facts only: 36.6%; red-flag checklist: 16.8% |
| Seeded rings surfaced by community detection | 24 of 25; all 27 flagged groups were mostly ring members | |
| Straight-through share on claim facts | 79.7%, with a 0.69% fraud rate | 1.75% overall |
| Damage segmentation on 400 unseen drawings | IoU 0.673; 647 of 669 damaged parts found, 52 false findings | brightness rule: IoU 0.437 |

Half the fraud in this book (51%) is opportunistic and has no links to anyone, so no graph can see it: that is the ceiling on the catch rate here.

## The hardest tradeoff

Features that look into the future. A claimant's "earlier fraud" is the strongest signal in the model, and the easiest to compute
wrongly: if a claim's own outcome, or outcomes that only came back later, leak into its features, the offline score is inflated and
the live system never reproduces it. So features are built in one pass in time order, a fraud outcome only counts 60 days after its
claim was reported, and the API recomputes the same features with SQL as of the claim's report time. A test compares the two paths
on seeded claims; it failed twice while this was being built (a clamped report date, and claims with identical timestamps where
"earlier" was ambiguous), and both were real inconsistencies. The cost is a slower fraud view (several SQL queries per request)
instead of a cached feature table.

## Threat model (summary)

| Threat | Mitigation here | Gap |
|---|---|---|
| Leaking personal contact details | Stored as salted hashes only; the graph needs equality, not values | One global salt from code; names are stored in clear |
| Malicious uploads | Accepted by content, decoded in memory with size limits, never executed or served from a public path | No malware scan; EXIF is not stripped or used |
| Wrongly accusing a customer | The score routes to investigators, it does not deny a claim; reasons are shown; overrides are captured; SIU signals are hidden from intake staff by role | No fairness audit; the model has never seen real claims |
| One insurer seeing another's parties | Row-level security on policies, parties, claims, blobs and graph edges; the same phone in another tenant does not link (tested) | |
| Disputed decisions | Analysis, routing and overrides are audited with model versions in a hash chain | No external anchor |

## Not built, and why

- **Real photos, licensed image data, OCR, video**: the vision model and its score are about drawings; the document parser reads typed text by regex.
- **Object storage (MinIO/S3)**: images live in a Postgres table that stands in for it.
- **A graph database, learned graph embeddings**: features are SQL counts over an edges table.
- **A learned triage classifier**: routing is a stated rule on top of the fraud score; the monotone constraint lives in the fraud model.
- **Retraining from feedback labels**: labels are captured, not yet used. **Model drift monitoring**: not started.
- **Kafka, Redis, OpenTelemetry, Grafana, Terraform, CI, SSO, a Next.js front end**: not needed to prove the slice; no cloud account used.

## Commercial sketch

Buyer: property and casualty insurers and claims administrators. Pricing shape from the blueprint: a per-claim processing fee with an
enterprise minimum, fraud-network analytics as a premium module. The UI's "What is it worth?" panel compares fraud stopped at the same
investigator workload with the graph model and with a checklist; volumes and amounts are labelled assumptions.

## Layout

```
core/        platform kit: db + RLS, jobs, audit chain, HTTP, scenario runner, load test
ci/          world (claims book + rings), graph (resolution, features, model), vision (drawings + numpy inference), train_vision (PyTorch, offline),
             estimate (catalogue, coverage, report parser), api, seed, evaluate, make_scenario
migrations/  forward-only SQL          web/   UI, scenario.json, demo.json (recorded run)
tests/       22 tests                  docs/  evaluation.md, vision_eval.json, performance.md, openapi.json
```

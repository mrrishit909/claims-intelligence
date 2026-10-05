# Performance

Docker stack (one uvicorn process, one worker, Postgres 16) with the full synthetic book: 100,000 policies, 50,000 claims,
54,185 person records, about 170,000 identifier edges. Reproduce with `make demo`, then `make load-test CLAIM=<demo claim id>`.

## Reads on one analysed claim: estimate, fraud view (signals + entity graph), damage (photos + masks), in rotation

| Concurrency | Requests | Throughput | p50 | p95 | p99 | Errors |
|---|---|---|---|---|---|---|
| 1 | 233 | 23.2 req/s | 4.8 ms | 133.6 ms | 161.1 ms | 0.00% |
| 8 | 2508 | 250.5 req/s | 21.7 ms | 161.4 ms | 198.6 ms | 0.00% |
| 32 | 2624 | 260.6 req/s | 90.9 ms | 109.0 ms | 167.1 ms | 0.00% |

Target: p95 under 750 ms for interactive reads: met. The slow tail is the fraud view, which recomputes the claim's features and
walks the entity graph with several SQL queries on each request; it is not cached.

## Compute

| Work | Time |
|---|---|
| Seed: generate the book, resolve 54,185 records into people, COPY, compute features, train and register the fraud model | about 20 s |
| Entity resolution of the whole book (blocking on shared identifier hashes) | 0.3 s |
| Analyse job for six photos: numpy U-Net forward pass per photo, masks, estimate, SQL features, fraud score | under 1 s |
| Training the vision model (offline, PyTorch, 3,000 drawings, 14 epochs) | about 5 minutes on a laptop |

Not measured: bulk photo upload, concurrent analyse jobs (one worker), or resolution on a book with real-world name collisions.

# Personalized recommendation system with MLOps

A CPU-first, reproducible research prototype on MovieLens 100K. It implements four recommendation families (seven fixed configurations) from scratch in NumPy, compares them with a global chronological holdout, and serves a versioned model through a loopback-only JSON API and browser demo. No API keys, GPUs, external model service, or redistributed dataset.

## Reproduction (PowerShell)

Requires Python 3.11 or 3.12 and curl (native trusted HTTPS). These commands download the original research dataset from GroupLens and verify its SHA-256. Read the dataset terms before using it.

```powershell
git clone https://github.com/Ashok-kumar-banoth/personalized-recommendation-mlops.git
cd personalized-recommendation-mlops
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m recsys.run --download --output artifacts/run.json
.\.venv\Scripts\python.exe -m recsys.verify results/movielens.json artifacts/run.json
$version = (Get-Content artifacts/run.json -Raw | ConvertFrom-Json).version
.\.venv\Scripts\python.exe -m recsys.serve --version $version
```

Open http://127.0.0.1:8000, select a user and top K. In another PowerShell terminal:

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/health"
Invoke-RestMethod "http://127.0.0.1:8000/recommend?user=1&k=10"
Invoke-RestMethod "http://127.0.0.1:8000/recommend?user=99999&k=5"
Invoke-RestMethod "http://127.0.0.1:8000/metrics"
```

For an offline synthetic smoke run: `python -m recsys.run --fixture --artifacts artifacts/fixture --output artifacts/fixture-report.json`; compare to `results/fixture.json` with `python -m recsys.verify results/fixture.json artifacts/fixture-report.json`. For Linux use `python3 -m venv .venv; source .venv/bin/activate`, export the same thread variables, then use `python` instead of the PowerShell executable path. The fixture is not evidence of real-world recommendation quality.

## Architecture

```mermaid
flowchart LR
    A[GroupLens download + SHA256] --> B[Validate and audit events]
    B --> C[Global chronological split]
    C --> D[Train 7 models]
    D --> E[Validation nDCG selection]
    E --> F[Refit train + validation]
    F --> G[Frozen test metrics and drift]
    F --> H[Local versioned NPZ + manifest]
    H --> I[Loopback API + demo]
    I --> J[Aggregate serving counters]
```

- **Data:** real explicit ratings transformed to binary positive preference (rating >= 4). All historical rated items are masked, including low ratings. No demographics. Train-only user/item indexes and candidate catalog.
- **Models:** popularity, shrunken item cosine CF (two shrinkage settings), confidence-weighted ALS (two latent dimensions), pairwise BPR MF (two latent dimensions). See [design notes](docs/DESIGN.md).
- **Evaluation:** global timestamp boundaries, no randomly sampled evaluation negatives, full known catalog per user, macro metrics with unavailable targets retained as misses, separate known-positive and cold/no-positive slices.
- **MLOps:** JSON experiment reports, seeded training, checksum-verified local model registry, explicit version selection/rollback, offline rating/novelty drift report, serving telemetry, deterministic quality checks in Windows and Linux CI.
- **Limit:** local research prototype, not deployed production traffic. No online A/B test, production SLA, or ANN scale claim.

## Observed research results

The official 100,000 ratings cover 943 users and 1,682 items; 55,375 ratings are >=4. Split: 69,997 train, 15,003 validation, 15,000 test events. Test has 212 users with >=1 positive, 8,471 positive targets (59 outside the refit catalog); 76 warm and 136 cold/no-positive users.

All metrics at K=10, macro across eligible users. Model selection uses only validation nDCG. Test metrics for the seven predeclared configurations are descriptive, not a new selection criterion.

| Configuration | Validation nDCG | Test Recall | Test Precision | Test nDCG | Test coverage |
|---|---:|---:|---:|---:|---:|
| Popularity | .2320 | .0850 | .2448 | .2667 | 4.67% |
| ItemCF 10 | .2311 | .0713 | .2472 | .2677 | 7.19% |
| ItemCF 50 | .2302 | .0723 | .2491 | .2686 | 6.70% |
| **ALS 16 (selected)** | **.2398** | .0960 | .2462 | .2733 | 20.95% |
| ALS 32 | .2242 | .0800 | .2434 | .2644 | 21.68% |
| BPR 16 | .2375 | .0862 | .2519 | .2802 | 11.43% |
| BPR 32 | .2354 | .0992 | .2528 | .2760 | 13.21% |

ALS-16 increased coverage vs popularity, but its paired user-bootstrap 95% interval for nDCG difference includes zero (roughly -0.0078 to 0.0220); do not claim statistically established dominance. BPR-16 achieved the highest test nDCG; deliberately retain ALS-16 because it won validation. Offline global split exposes new users and historical popularity dominance, not the same task as random leave-one-out. See exact machine-dependent fit and inference timings and subgroup metrics in [results/movielens.json](results/movielens.json).

## Dataset terms

[GroupLens MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) is publicly downloadable for research subject to attribution, non-endorsement, no redistribution without permission, and no commercial/revenue-bearing use without permission. Dataset/model artifacts remain local; only aggregate experimental results and original code are committed. No personal demographics are loaded. Read the original archive README for full terms.

Citation: F. Maxwell Harper and Joseph A. Konstan (2015). The MovieLens Datasets: History and Context. ACM TiiS 5(4), Article 19. https://doi.org/10.1145/2827872.

## CI scope and known constraint

Push and pull request CI reproduce the synthetic quality report and run the full 24-test suite on Ubuntu/Windows × Python 3.11/3.12. A manual workflow dispatch also attempts the real MovieLens download and quality check. Two initial hosted attempts (Python urllib and native curl) failed on the runners due to upstream TLS issuer validation, after offline tests passed. No TLS bypass or raw dataset upload is used. Real MovieLens metrics are verified through repeated local Linux runs, not hosted Windows reproduction.

See [design and interview notes](docs/DESIGN.md) for derivations, limitations and tradeoffs.

# Design and model card

## Objective and protocol

Recommend previously unrated movies from a catalog known at a cutoff. Binary preference p(u,i)=1 if the explicit rating is 4/5, otherwise 0. This is implicit-style ranking derived from explicit ratings, not click or watch telemetry. Observed low ratings and missing interactions are not equivalent evidence; ALS treats both as low-confidence zeros, BPR samples truly unobserved entries only. All observed ratings are excluded from inference. Exposure and rating self-selection bias remain.

Train/validation/test boundaries are selected by global timestamp order at approximately 70/85 percent. Timestamp ties stay together. No features computed with future information, no per-user future item leakage, no removal of unknown test targets. Models see only available events at fit time. Validation chooses nDCG@10; test compares fixed configurations after a train+validation refit. All relevant targets include items not yet in the known catalog, so coverage of relevant catalog is not silently assumed. No per-user updating within the held-out window. Users without any positive target do not enter macro metric denominators. Users with positive targets but no positive training history receive popularity; do not exclude them from the aggregate.

## Popularity and item collaborative filtering

Popularity score = sum over training users of p(u,i). Stable ties by item ID. Item CF computes N = P^T P, cosine N_ij/sqrt(N_ii N_jj), shrinks by N_ij/(N_ij+beta) with beta 10 or 50, sets diagonal zero and scores by summing similarities to all previously liked items. Zero norms yield zero similarity. Co-occurrence shrinkage discourages spuriously strong single-user overlaps. Dense matrix implementation has O(U I²) construction and O(I²) memory; appropriate for 1,682 items, not millions. A sparse top-neighbor index is the next scaling step.

## Matrix factorization

User vector x_u and item vector y_i have d=16/32. Score is x_u^T y_i. Weighted ALS minimizes sum c_ui(p_ui - x_u^T y_i)^2 + lambda(sum ||x_u||² + sum ||y_i||²). c=1+alpha*p, alpha=20, lambda=.1. Holding Y fixed, solve (Y^T C_u Y + lambda I)x_u=Y^T C_u p_u. With binary p the left is shared Gram Y^T Y plus alpha times sum of liked item outer products; right is (1+alpha) times sum of liked vectors. Alternate user and item solves 10 times, seeded Gaussian init. No explicit negative sampling for ALS; all missing entries have confidence 1. Regularization avoids singular normal equations. Cost per iteration roughly O((U+I)d³ + positives*d² + (U+I)d²).

BPR optimizes relative order by minimizing -log sigmoid(x_u^T(y_i-y_j)) + L2 for observed positive i and uniformly sampled unseen j, one negative per positive per epoch, 12 epochs, step .05, lambda .002, batches <=256, seed 42. For delta=x_u^T(y_i-y_j), descent updates use sigmoid(-delta)(y_i-y_j), sigmoid(-delta)x_u, -sigmoid(-delta)x_u respectively, minus regularization. Mini-batch gradients computed from snapshot factors, accumulated with numpy.add.at for repeated indices; not an Adam optimizer. An unobserved item may be liked later; false negatives are unavoidable with sparse exposure.

## Metrics

For relevant set R and ranked list L: Recall=|R∩L|/|R|, Precision=|R∩L|/K, DCG=sum relevant indicator/log2(rank+1), nDCG=DCG/ideal DCG (min(K,|R|) hits first). HitRate=1 if any hit. Coverage=distinct recommended IDs/known item count. Precision still divides by requested K when fewer eligible items remain. Users averaged equally, not target-count-weighted. A user-cluster bootstrap of paired per-user nDCG differences vs popularity uses 2,000 seeded resamples and percentile bounds; observational users are not guaranteed independent; CI does not capture time-period variance.

## Deployment engineering

A model version is a hash of the training-event bytes, source bytes, name, seed, training cutoff and NumPy version. A local NPZ is compressed and stored alongside a checksum manifest; loader verifies metadata and file hash, rejects path traversal and disables pickle. The registry is designed for a single writer; no remote access, concurrent publishing or signing. Explicit version at startup supports rollback. JSON experiment reports track seven fits, global/sliced metrics, coverage, dataset audit and fit/inference timing. Reproducible quality uses tolerances and ignores timings / environment metadata. Exact score + stable sort takes O(Id + I log I) for MF. Latency is local per query after model loading, not HTTP, concurrency, or production SLA.

Serve via Python ThreadingHTTPServer bound to loopback only; typed integer bounds and errors, health endpoint, versioned response, locked in-memory counts, fraction routed to popularity and mean processing latency. HTML renders title strings via textContent, no user ID logs. Local-demo only: no authentication, TLS, rate limiting, multiworker metrics, or durable telemetry. Do not expose this service publicly. Offline monitor compares historical and test rating histogram using Jensen-Shannon divergence in bits plus fraction of events with new user/item IDs. Heuristic alert at JS>.05, new users>.20, new items>.10; not calibrated thresholds or evidence of concept drift. No auto-retraining: investigate, collect permissioned new feedback, validate new candidate and explicitly promote.

## Deferred architecture

A two-tower neural model maps user and item features independently to embeddings, often trained with sampled softmax or contrastive loss. ID-only towers without richer features mostly resemble MF at this scale; data could overfit, increase dependency and obscure a simple baseline. Approximate nearest-neighbor FAISS is valuable at huge catalogs when exact dot products fail latency/memory budgets. With 1,628 eligible catalog items exact retrieval is cheap, unbiased by ANN recall and easy to reproduce. A separate personalized reranker needs candidate impressions and attributes/context to learn relevance/diversity beyond MF; this dataset has no exposure logs. Introducing a guessed second-stage label could leak information. Future work: evaluate content-based cold-item/user onboarding, exact vs ANN recall/latency, reranking against a held-out candidate set, exposure-aware evaluation and online A/B testing with real consent. Do not claim these were implemented.

## CI scope

Push/PR workflows test all modules and verify deterministic synthetic metrics across Windows and Linux. Manual dispatch additionally attempts the real dataset benchmark. Hosted dataset downloads failed with certificate-chain verification errors, so required CI is intentionally independent of the external archive; real results were reproduced locally on Linux. Never disable TLS or redistribute the archive to satisfy CI.

## References
- GroupLens MovieLens 100K: https://grouplens.org/datasets/movielens/100k/
- Harper & Konstan, 2015, DOI 10.1145/2827872.
- Hu, Koren & Volinsky, Collaborative Filtering for Implicit Feedback Datasets, ICDM 2008, DOI 10.1109/ICDM.2008.22.
- Rendle et al., BPR: Bayesian Personalized Ranking from Implicit Feedback, UAI 2009, https://arxiv.org/abs/1205.2618.

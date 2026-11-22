# Mining, clustering and recommendation on Instacart baskets

Frequent-itemset mining on 3.2M real grocery baskets from the Instacart Online Grocery Shopping Dataset 2017, and a next-basket recommender built from the mined association rules.
A-Priori and PCY are our own implementations, compiled with numba.
LightGBM adds a supervised next-basket recommender using the LightGBM library.

The notebooks cover six parts of the project:

- **Data preparation and A-Priori** (`notebooks/01_data_apriori.ipynb`)
- **PCY, association rules and the rule-based recommender** (`notebooks/02_pcy_rules_recommender.ipynb`)
- **Spectral clustering** (`notebooks/03_spectral_clustering.ipynb`)
- **Louvain communities** (`notebooks/04_louvain.ipynb`)
- **LightGBM next-basket recommender** (`notebooks/05_lightgbm_recommender.ipynb`)
- **Mining benchmark: A-Priori vs. PCY, Multistage and Multihash** (`notebooks/06_mining_benchmark.ipynb`)

## Results

**Data**
- 3,214,874 prior baskets from 206,209 users and 49,688 products; 10.1 items per basket on average.
- Integrity checks are asserted in the notebook: each product appears at most once per order, every user's last order is their train or test order, and all IDs match.

**A-Priori**
- Matches a toy example worked out by hand and a brute-force count on 20,000 real baskets.
- At support 1e-4 it finds 57,035 frequent pairs in about 2 s. The triangular matrix needs 239 MB.

**PCY**
- Returns exactly A-Priori's pairs and counts.
- Support 2e-5 (64 baskets), 428,017 frequent pairs. Memory of the last pass:

  | Buckets | PCY | Multistage (extension) |
  |---|---|---|
  | 2^18 | 417 MB | 417 MB |
  | 2^22 | 96 MB | 18 MB |
  | 2^24 | 22 MB | 10 MB |

  With 2^18 buckets every bucket is frequent, so PCY ends up counting all 34.7M pairs.

**Mining benchmark** (notebook 06: same baskets and thresholds, each run in a fresh process, 2^22 buckets)
- All four methods return identical pairs and counts at every threshold.

  | Support | A-Priori | PCY | Multistage | Multihash |
  |---|---|---|---|---|
  | 1e-4 | 236 MB, 2.3 s | 55 MB, 5.5 s | 31 MB, 7.6 s | 36 MB, 6.0 s |
  | 5e-5 | 580 MB, 2.7 s | 138 MB, 8.2 s | 52 MB, 8.8 s | 79 MB, 8.2 s |
  | 2e-5 | 1,089 MB, 3.9 s | 437 MB, 13.8 s | 182 MB, 14.0 s | 478 MB, 16.0 s |

- A-Priori's memory grows with the square of the frequent items: 2.2× more frequent items from 1e-4 to 2e-5 means about 5× more memory. At 2e-5 it keeps counters for 294M pairs, of which 428k are frequent; PCY counts 8.0M, Multistage 1.4M.
- A-Priori is the fastest at every threshold: PCY trades time (hashing every pair in pass 1, hash lookups in the last pass) for memory.
- Multihash is worse than PCY at low support: its two half-size tables are 57% frequent at 2e-5 (PCY: 19%).

**Rule-based recommender**
- Tuned on the validation users, then evaluated once on the 65,444 test users.
- Hit-rate@10 is 50.6% and precision@10 is 0.085.

**LightGBM recommender**
- Prior-order purchase frequency, recency, user history, product popularity and product categories predict whether a candidate appears in the next order.
- Uses the saved user split and the same top-10 evaluation metrics as the rule recommender. Candidates are previously purchased products plus the 20 most popular training-history products.
- On the 65,444 test users, hit-rate@10 is **87.07%**, precision@10 is **0.2990** and recall@10 is **0.3542**. The training-history popularity baseline reaches 45.82% hit-rate@10; the saved association-rule predictions reach 50.62%.
- Validation selects 31 leaves and 500 boosting rounds (the configured maximum). Test candidate recall is 0.6234, with a candidate hit-rate ceiling of 94.42%.
- The full run took about 2.5 minutes on this machine. Notebook 05 includes the saved outputs; data provenance and run settings are recorded in `data/derived/instacart_source.json` and `data/derived/lightgbm_run.json`.

**Same basket ≠ next basket**
- Take a rule with confidence above 0.3 whose consequent is new to the user. That product appears in the user's next order only 4% of the time.
- If the user has bought the product before, the rate is 41%.
- So a rule's confidence measures the same basket, not the next one.

**Spectral clustering**
- Our own implementation: normalised Laplacian $L_{sym}$, its smallest eigenvectors from a sparse Lanczos solver (`eigsh`), rows scaled to unit length and our own k-means++ (Ng, Jordan & Weiss). It reproduces the three triangles of the week 7 exercise and matches scikit-learn on the karate club (ARI 1.0 for k = 2 and 3).
- Product graph: frequent pairs (support ≥ 1e-4) with lift above 1, weighted by log(lift), keeping each product's 10 strongest edges. 3,687 products in 22 components; the largest (3,634 products, 16,583 edges) is clustered, the 21 small ones are single-brand product lines.
- The sparse solver gives the same 150 eigenvalues as the dense one (difference 3e-15) in 0.15 s instead of 2.3 s.
- A single Fiedler split is useless here: the unnormalised Laplacian cuts off one product, the normalised one the 9 wines and beers.
- Design choices, compared without the category labels: raw lift gives high modularity by isolating tiny niche groups while one cluster keeps 35–50% of the products; log(lift) with the top-10 sparsification keeps the largest cluster near 20%.
- k = 50 has the highest modularity (0.59) among k = 10…134; the eigengap points to k = 131, which has lower modularity.
- At k = 50: NJW reaches modularity 0.590, recursive bipartition 0.567, the unnormalised Laplacian only 0.012 (one cluster of 3,566 products).
- Agreement with the real categories is weak but above chance: AMI 0.14 with departments and 0.14 with aisles (random labels: 0.00). The purest clusters are product lines and shopping missions (kombucha, cold-pressed juices, ice cream, flavoured waters, fruit bars, baby food), the large ones mix departments.

**Louvain**
- Our own implementation: moving single vertices by modularity gain, then collapsing every community into one vertex. It is checked by hand on a small graph and against networkx on the karate club.
- It runs on the same product graph as the spectral clustering: 3,634 products, edges with lift above 1 weighted by log(lift), keeping the 10 strongest edges of each product.
- 3 passes give 251, 72 and finally 64 communities, with modularity 0.69 (networkx: 0.687 with 68).
- About 1,720 products end up in one large community around the most popular items (bananas, strawberries, avocados). Only 20 of the 64 communities have 10 products or more.
- The result depends on the order of the vertices. Over 20 random orders, modularity stays between 0.684 and 0.690, but the number of communities goes from 59 to 74 and two runs agree with an ARI of 0.87 on average.
- Agreement with the real categories is weak but not random: AMI 0.16 with departments and 0.17 with aisles, against 0.00 for shuffled labels. The clear communities are product lines and shopping missions (one brand's yogurts, ice cream, sparkling waters, energy bars, baby food, kombucha), not departments.

## What is included

**Planned work**
- Loading and checking the six files.
- Baskets: one per order, as a set of unique product IDs, read in chunks and cached.
- The train / validation / test split.
- Descriptive statistics.
- A-Priori with correctness checks.
- PCY with a bucket-size experiment and a check that it matches A-Priori.
- Association rules with support, confidence and lift.
- The rule-based recommender.
- The same-basket vs next-basket analysis.
- A supervised LightGBM comparison, with validation tuning, feature importance and candidate coverage.

**Extensions beyond the plan**
- Multistage and Multihash, the two refinements of PCY (`src/pcy.py`).
- Frequent triples, from a third A-Priori pass checked against brute force.

## Data

The raw CSVs are not in this repository: two of them are larger than GitHub's 100 MB file limit. To get them:

1. Download the public [Instacart Market Basket Analysis dataset on Kaggle](https://www.kaggle.com/datasets/psparks/instacart-market-basket-analysis). The original competition URL is no longer available. This copy can also be downloaded without credentials from `https://www.kaggle.com/api/v1/datasets/download/psparks/instacart-market-basket-analysis`.
2. Unzip these six files into `data/`:

```
data/aisles.csv  data/departments.csv  data/products.csv
data/orders.csv  data/order_products__prior.csv  data/order_products__train.csv
```

To keep the CSVs somewhere else, set `INSTACART_DATA=/path/to/csvs`.

`data/derived/instacart_source.json` records the download source, archive checksum,
and verified row counts and SHA-256 checksums of the six CSVs used for the LightGBM run.

`data/derived/` contains these outputs, which the rest of the project can use directly:

| File | Contents |
|---|---|
| `split.csv` | train / validation / test assignment of every evaluated user |
| `sample_baskets.npz` | 100k baskets for quick development; load with `Baskets(**np.load(...))` |
| `rules_support_1e-4.csv` | association rules with support, confidence and lift |
| `rule_recommendations_test.csv` | the rule recommender's top-10 for every test user |
| `spectral_clusters_k50.csv` | spectral cluster assignments for the product graph with 50 clusters |
| `louvain_communities.csv` | the Louvain community of every product in the graph |

Notebook 05 additionally writes `lightgbm_recommendations_test.csv` in the same
`user_id, rank, product_id` format, `lightgbm_test_metrics.csv`,
`lightgbm_validation.csv` and `lightgbm_model.txt`. These generated files are ignored by Git.
`lightgbm_run.json` records the full run's package versions, settings and test metrics.
The sample basket cache alone cannot be used to train LightGBM: it lacks user histories and next-order labels.

## Running

```bash
pip install -r requirements.txt
jupyter lab notebooks/
```

The notebooks include saved outputs. The saved `split.csv` is included, so notebook 05 can be run directly once the raw CSVs are available. Run `01` to rebuild the split and basket cache (about 160 MB in `data/derived/`, not committed).

On macOS, LightGBM also needs OpenMP (`brew install libomp`); see the
[installation guide](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html).

| Notebook | Contents | Time |
|---|---|---|
| `01_data_apriori` | the six files and integrity checks, descriptive statistics, chunked basket loading, train/validation/test split, A-Priori (toy example, brute-force check, full data), frequent triples | ~1 min |
| `02_pcy_rules_recommender` | PCY step by step on the toy example, PCY = A-Priori, bucket-size experiment, association rules, rule-based recommender (tuned on validation, evaluated once on test), same-basket vs next-basket analysis | ~6 min |
| `03_spectral_clustering` | product graph, spectral clustering, cluster count selection, comparison with product categories | ~45 s |
| `04_louvain` | Louvain on a toy graph and the karate club (checked against networkx), the product graph, levels of the hierarchy, stability over 20 vertex orders, resolution parameter, communities vs. departments and aisles | ~4.5 s |
| `05_lightgbm_recommender` | feature checks, saved user split, candidate coverage, LightGBM validation tuning, feature importance, test comparison and prediction export | ~2.5 min |
| `06_mining_benchmark` | A-Priori, PCY, Multistage and Multihash at four thresholds: time per pass, peak memory, candidate pairs, frequent buckets | ~2 min |

Notebook 05 uses the saved split from 01 and the saved rule predictions from 02 for
comparison. Training and validation feature frames are held in memory;
allow several GB of RAM for the full dataset. Test feature construction uses batches of 5,000 users.

Run the LightGBM checks from this folder after installing the requirements:

```bash
python -m unittest discover -s tests -v
```

## Code

| Path | Contents |
|---|---|
| `src/data.py` | loading, chunked basket loader with cache (CSR arrays), held-out next baskets, user split |
| `src/apriori.py` | A-Priori (triangular matrix), frequent triples, association rules |
| `src/pcy.py` | PCY, Multistage, Multihash |
| `src/hashcount.py` | open-addressing hash table for sparse pair and triple counts, item counting |
| `src/benchmark.py` | runs each mining method in its own process and records time per pass and peak memory |
| `src/recommend.py` | rule-based recommender, precision / recall / hit-rate@k |
| `src/spectral.py` | product graph, Laplacians, spectral clustering, recursive bipartition |
| `src/louvain.py` | product graph from the rules, modularity, Louvain (local moves, collapse, levels), community summary |
| `src/lightgbm_recommender.py` | prior-order features and candidates, binary labels, LightGBM training, top-k ranking |
| `tests/test_lightgbm_recommender.py` | feature counts, leakage checks, ranking edge cases and synthetic training |

## Evaluation protocol

- **Ground truth:** for each of the 131,209 users with an order in Instacart's `train` set, that order. Only the users' `prior` orders are used as input.
- **Split:** users are split at random with a fixed seed into train (40%), validation (10%, for tuning) and test (50%, used once).
- **Primary metric:** hit-rate@10, the share of users with at least one recommended product in their next order. Precision@10 and recall@10 are also reported.
- **LightGBM:** product statistics are fitted on training users' prior orders and frozen for validation and test. Each user's own prior history supplies their personal features. Early stopping uses validation log loss; tree size is selected by validation hit-rate@10. The chosen model stays fitted on training users, and all test users are evaluated against their full target baskets, including products outside the candidate set.
- **History pools:** notebook 02 mines rules from all users' prior baskets; LightGBM's product statistics and its popularity baseline use training users' prior baskets. The comparison shares users and targets but has this difference in global history inputs.

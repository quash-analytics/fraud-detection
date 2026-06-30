# Intelligent Transaction Monitoring System

A three-part end-to-end fraud detection pipeline built as a Senior Data Scientist take-home assignment. The system covers cardholder behavioral profiling, active learning under annotation budget constraints, and a production-ready classification model with calibration and failure analysis.

---

## Project Structure

```
fraud-detection/
├── notebook.ipynb                      # Main analysis notebook (all three parts)
├── notebook.html                       # Rendered HTML export of the notebook
├── fraud_train.csv                     # Training data (Jan 2019 – Dec 2020)
├── fraud_test.csv                      # Test data (Jun 2020 – Dec 2020)
└── embeddings/
    ├── cardholder_embeddings.npy       # Per-cardholder PCA embedding matrix
    ├── part2_labeled_X.npy             # Feature matrix for 10k active-learning labels
    └── part2_labeled_y.npy             # Labels for 10k active-learning samples
```

---

## Dataset

The dataset is sourced from Kaggle's credit card fraud simulation. It contains transactions by ~1,000 unique cardholders with the following key columns:

| Column | Description |
|---|---|
| `trans_date_trans_time` | Timestamp of the transaction |
| `cc_num` | Credit card number (cardholder identifier) |
| `merchant` | Merchant name |
| `category` | Merchant category (14 categories) |
| `amt` | Transaction amount |
| `first`, `last`, `gender`, `dob` | Cardholder demographics |
| `street`, `city`, `state`, `zip`, `lat`, `long` | Cardholder home location |
| `merch_lat`, `merch_long` | Merchant location |
| `city_pop` | Population of cardholder's city |
| `is_fraud` | Binary fraud label (target variable) |

**Class imbalance**: Fraud accounts for approximately 0.57% of all training transactions (~200:1 ratio).

**Train/test split**: Pre-defined by Kaggle along a broadly chronological boundary. The test window follows the training window with low leakage risk.

---

## Part 1 — Cardholder Behavioral Fingerprinting

> **Constraint**: `is_fraud` is treated as nonexistent throughout this part.

A single embedding vector is constructed per cardholder across four behavioral dimensions, then reduced via PCA.

### Feature Blocks

| Block | # Features | Description |
|---|---|---|
| Temporal rhythm | 31 | Hour-of-day (24 bins) + day-of-week (7 bins) transaction distributions |
| Merchant category diversity | 15 | Shannon entropy (1) + per-category spend share (14) |
| Spatial footprint | 9 | Haversine distance summaries: mean, std, median, p75, p95, max + fraction within 10/50/200 km |
| Spending velocity | 8 | Rolling 7-day and 30-day amount mean/std, summarized per cardholder |
| **Raw total** | **63** | |

### Dimensionality Reduction

All 63 features are standardized and projected via PCA. The number of components is selected to explain ≥ 95% of variance — a reproducible, principled threshold that removes correlated structure (e.g., co-varying nighttime hours) without discarding behavioral signal.

**Output**: `embeddings/cardholder_embeddings.npy` — one vector per cardholder.

---

## Part 2 — The Annotation Budget Problem

> **Setup**: A budget of exactly 5,000 labels drawn from 1.29M unlabeled training transactions.

### Selection Strategy: Uncertainty + Diversity Sampling

1. Train a warm-start LightGBM on a small balanced sample (500 transactions) to get initial uncertainty estimates.
2. Score all unlabeled transactions → compute uncertainty as `1 - |2p - 1|` (maximized at the decision boundary).
3. Cluster the full feature space into 50 clusters (MiniBatchKMeans).
4. Select the highest-uncertainty transactions from each cluster, with budget distributed proportionally.

**Why better than random**: Pure random wastes budget on redundant easy negatives. Cluster-constrained uncertainty sampling targets the decision boundary while ensuring diversity across feature space — maximizing expected information gain per label.

### Active Learning Loop (Task 2.2)

Starting from 5,000 selected labels, the model iteratively expands its labeled set:

| Checkpoint | Active Learning AUCPR | Random AUCPR |
|---|---|---|
| 5,000 labels | 0.0038 | 0.2550 |
| 7,500 labels | 0.0728 | 0.3011 |
| 10,000 labels | **0.6266** | 0.4295 |

**Key finding**: Active learning underperforms random at 5,000 labels but outperforms it by +46 AUCPR points at 10,000 labels. The crossover occurs between 7,500 and 10,000 labels for this dataset.

Statistical significance is validated via a Mann-Whitney U test on fraud transaction scores and 1,000-resample bootstrap AUCPR confidence intervals.

The 10,000-label active learning dataset is saved to `embeddings/part2_labeled_X.npy` and `part2_labeled_y.npy` for use in Part 3.

---

## Part 3 — Model, Calibration & Failure Analysis

### Architecture: LightGBM with Early Embedding Fusion

The final classifier is LightGBM trained on the 10,000 active-learning labels. Architecture choices:

- **LightGBM over neural nets**: Tree ensembles consistently outperform neural networks on tabular data with mixed feature types (Grinsztajn et al., 2022).
- **Temporal structure via features, not architecture**: Temporal dependencies are pre-computed into the cardholder embeddings (rolling velocity, hour distributions), keeping the model interpretable and avoiding sequential architecture complexity.
- **Early fusion**: The 34-dimensional PCA embedding is concatenated with 13 raw transaction features into a single flat vector, allowing the model to learn cross-feature interaction terms (e.g., high `dist_km` AND unusual category for that cardholder).
- **Class imbalance**: Handled via `scale_pos_weight` natively, without resampling distortion.

### Test Set Performance

| Metric | Value |
|---|---|
| AUCPR | 0.5985 |
| AUC-ROC | 0.9483 |
| F1 @ threshold 0.032 | 0.5981 |
| Fraud Recall | 59.35% (1,273 / 2,145 fraud cases caught) |
| False Alarm Rate | 0.31% (1,695 false positives) |

### Embedding Contribution (Ablation Study)

Training the same model without behavioral embeddings (raw features only) demonstrates a measurable AUCPR drop. Embeddings account for **44.3% of total LightGBM gain**, confirming their value beyond raw transaction attributes.

### Calibration

**Method**: Isotonic regression fitted on a held-out 20% calibration split from the labeled pool (no test leakage).

Isotonic regression is preferred over Platt scaling because:
- LightGBM scores are non-linearly distorted by `scale_pos_weight` — a non-parametric fitter handles arbitrary shapes.
- Monotone-preserving: ranking order is unchanged, so AUCPR is identical before and after calibration.

| Metric | Before | After |
|---|---|---|
| Brier Score | 0.00236 | 0.00231 |
| AUCPR | unchanged (rank-preserving) | unchanged |

### Failure Analysis

The most costly errors are **false negatives (missed fraud)**. Key patterns in missed fraud vs. caught fraud:

- **Category**: Top missed categories are `gas_transport` (147), `shopping_net` (140), and `misc_net` (105) — categories with lower average transaction amounts that blend with legitimate spending.
- **Amount**: Missed fraud transactions tend to be lower-value, making them harder to distinguish from normal activity.

### Production Monitoring: Expected Calibration Error (ECE)

**Degradation risk**: Behavioral embeddings are especially vulnerable to drift — cardholder velocity and spatial footprints shift over time, and the embedded representation drifts from real behavior. The model's probabilities will be systematically low for new fraud patterns, causing the missed fraud rate to climb silently.

**Monitoring metric**: ECE on the high-score stratum (score ≥ 0.3).

| Scope | ECE |
|---|---|
| All scores | 0.00097 |
| Score ≥ 0.3 (operational stratum) | **0.03862** ← production monitoring metric |

Monitoring only the high-score stratum reduces noise from the overwhelming legitimate mass and provides an early signal of probability drift before aggregate AUCPR degrades noticeably.

---

## Running the Notebook

The notebook (`notebook.ipynb`) is self-contained and runs top-to-bottom. Required libraries:

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn lightgbm
```

> Data files (`fraud_train.csv`, `fraud_test.csv`) must be present in the project root. Update `TRAIN_PATH` and `TEST_PATH` in Cell 1 if your paths differ.

An HTML export of the executed notebook is available at `notebook.html`.

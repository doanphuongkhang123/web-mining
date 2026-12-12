# Task B: Early Election-Outcome Prediction

This experiment predicts the final Wikipedia RfA outcome (`Approved` vs. `Rejected`) from early
observation windows across 4,005 chronologically split elections (2004–2007 train, 2008 validation,
2009–2012 test; 2003 warm-up for historical network snapshots). It combines **scale-invariant early
vote statistics**, **temporal signed-network Link Analysis** (monthly Signed PageRank & HITS,
candidate-as-voter history, reciprocal edges), a **2-layer Inductive Temporal Signed R-GCN +
Attention Readout**, **RoBERTa-base**, and **calibrated Multimodal Late Fusion**.

## Test Results (Two-Class Macro-F1 %)

### Deployment-Realistic Fixed-Vote Windows (`N >= 20`, 537 test elections)

| Model | 5 votes | 10 votes | 20 votes |
|---|---:|---:|---:|
| Majority class | 34.03 | 34.03 | 34.03 |
| Pure Graph (Link Analysis, no early votes) | 59.03 | 59.01 | 58.20 |
| Pure Signed GNN (2-hop R-GCN, no early votes) | 59.84 | 60.65 | 62.13 |
| TF-IDF text-only | 76.13 | 79.65 | 84.73 |
| RoBERTa-base text-only | 78.95 | 81.74 | 86.57 |
| Vote statistics (scale-invariant) | 78.77 | 83.29 | 85.76 |
| Vote + Link Analysis (PageRank/HITS) | 79.69 | **83.32** | 87.12 |
| Signed GNN (2-hop R-GCN + Attn) | 78.20 | 81.56 | 86.03 |
| TF-IDF + Vote/Graph (Late Fusion) | **80.34** | 83.18 | 88.26 |
| **Multimodal Fusion (RoBERTa + GNN + Vote/Link)** | 79.77 | **83.32** | **88.80*** |

### Retrospective Percentage Windows (`N >= 10`, 641 test elections)

| Model | 10% | 25% | 50% | 75% |
|---|---:|---:|---:|---:|
| Majority class | 30.17 | 30.17 | 30.17 | 30.17 |
| Pure Graph (Link Analysis, no early votes) | 69.62 | 67.42 | 66.56 | 70.88 |
| Pure Signed GNN (2-hop R-GCN, no early votes) | 73.47 | 71.99 | 72.71 | 76.24 |
| TF-IDF text-only | 77.47 | 85.40 | 88.42 | 90.75 |
| RoBERTa-base text-only | 80.01 | 87.47 | 91.56 | 93.40 |
| Vote statistics (scale-invariant) | 79.86 | 86.79 | 92.22 | 96.01 |
| Vote + Link Analysis (PageRank/HITS) | 81.73 | 88.22 | 92.07 | **96.34** |
| Signed GNN (2-hop R-GCN + Attn) | 81.75 | 87.93 | 91.82 | 94.87 |
| TF-IDF + Vote/Graph (Late Fusion) | 81.70 | **88.75** | 92.38 | 95.20 |
| **Multimodal Fusion (RoBERTa + GNN + Vote/Link)** | **82.91*** | **88.60*** | **92.83** | 95.84 |

*\*Statistically significant gain over `Vote statistics` by both paired bootstrap (10,000 resamples) and exact McNemar's test: `10%` (+3.05, $p = 0.015$), `25%` (+1.81, $p = 0.028$), and `20 votes` (+3.04, $p = 0.0004$).*

### Fusion Strategy Ablation (Intermediate Embedding Concat vs. Late Fusion)

| Fusion Strategy | 10% | 25% | 50% | 75% | 5 votes | 10 votes | 20 votes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Intermediate Concat (`[h_RoBERTa \|\| h_SignedGNN]`) | 80.52 | 86.42 | 91.70 | 91.35 | 77.56 | 81.90 | 86.56 |
| Late Fusion — `TF-IDF + Vote/Link` | 81.70 | 88.75 | 92.38 | 95.20 | **80.34** | 83.18 | 88.26 |
| Late Fusion — `RoBERTa + Vote/Link` | 81.40 | **88.80** | **93.01** | **97.14** | 79.58 | **83.32** | 87.67 |
| **Late Fusion — `RoBERTa + Signed GNN + Vote/Link`** | **82.91** | 88.60 | 92.83 | 95.84 | 79.77 | **83.32** | **88.80** |

*Calibrated Late Fusion outperforms Intermediate Embedding Concatenation on all 7/7 windows (+1.13 to +4.48 Macro-F1; statistically significant at `25%` $p=0.020$ and `75%` $p<0.0001$).*

## Figures

### Fixed-Vote & Percentage Window Progression

![Deployment-Realistic Fixed-Vote Windows](task_b_fixed_windows.png)

![Retrospective Percentage Windows](task_b_percentage_windows.png)

### Contested vs. Unanimous Early Elections (Borderline Analysis)

![Borderline Contested vs. Unanimous Analysis](task_b_borderline_analysis.png)

*On contested 5-vote prefixes (mixed support/oppose, `n=172`), raw `Vote statistics` drops to 53.5% Macro-F1, while `RoBERTa-base` reaches 71.4% (+18.0 pts) and `Multimodal Fusion` reaches 64.5% (+11.0 pts). On unanimous early prefixes (5–10 votes), `Signed GNN` outperforms `Vote statistics` by +4.8 to +6.6 pts by capturing 2-hop community risk.*

### Pure Graph Ablation & Learned Multimodal Fusion Weights

![Graph Representation Ablation and Multimodal Fusion Weights](task_b_graph_and_fusion_analysis.png)

### RfA Election Vote Distribution

![Distribution of Votes per RfA Election](votes_distribution.png)

## Files in This Directory

- `all_model_results.csv`: Full metrics and 95% bootstrap confidence intervals for all 10 models across 7 windows.
- `fusion_weights.csv`: Validation-selected modality weights for Multimodal Late Fusion.
- `significance_tests.csv`: Paired bootstrap and exact McNemar test results across key model pairs.
- `borderline_analysis.csv`: Stratified performance on Contested vs. Unanimous early elections.

See [`docs/task_B.md`](../../docs/task_B.md) for full methodology, leakage prevention, and reproduction commands.

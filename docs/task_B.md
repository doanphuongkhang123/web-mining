# Task B: Early Election-Outcome Prediction

## Objective

Predict the final Wikipedia Requests for Adminship (RfA) outcome from only the
early part of an election, combining **opinion mining** (early vote comments)
and **signed-network link analysis / graph neural networks** (historical
voting relationships across 11,128 Wikipedia users).

The core research questions are:

1. **How early can the final RfA outcome be predicted?**
2. **Does historical signed-network structure (Link Analysis and 2-hop Signed R-GCN) improve prediction beyond early vote ratios?**
3. **Does combining text, early votes, and signed-network representations via calibrated late fusion significantly outperform single-modality baselines?**
4. **What early disagreement patterns distinguish approved vs. rejected elections, and where do text and graph models help most?**

The target is the final election outcome:

```text
 1 = Approved
-1 = Rejected
```

---

## Evaluation Protocol

### Unit of analysis

One sample is one election, identified by `model_election_id`. Votes inside an
election are sorted chronologically by `(timestamp, textid)`. Wikipedia
usernames (`voter`, `candidate`) are normalized case-insensitively with
underscores mapped to spaces, unifying 140 capitalization variants into single
community nodes (11,128 unique users across 188,904 signed votes).

### Chronological split

Random splitting is never used.

```text
Graph warm-up: 2003 (historical edges only, excluded from evaluation)
Train:         2004-2007
Validation:    2008
Test:          2009-2012
```

> **Note on split alignment with Task A:** Task A uses an election-grouped
> 70% / 15% / 15% chronological split across all dated elections (2003–2013) to
> maximize comment-level coverage, whereas Task B uses calendar-year boundaries
> (2004–2007 / 2008 / 2009–2012) so that 2003 serves as a non-empty historical
> graph warm-up and every split spans complete calendar years.

Every vote and comment from one election remains in the same split. The primary
metric is two-class macro-F1. Hyperparameters are selected strictly on
validation (2008), refitted on train + validation (2004–2008), and evaluated
once on test (2009–2012).

### Observation windows

1. **Percentage windows (retrospective benchmark, `N >= 10`):** `10%`, `25%`,
   `50%`, `75%` where `k = max(1, floor(w * N))`. Cohort: Train 2,188 |
   Validation 429 | Test 641 elections.
2. **Fixed-vote windows (deployment-realistic, `N >= 20`):** `5 votes`,
   `10 votes`, `20 votes`. Cohort: Train 1,673 | Validation 361 | Test 537
   elections. Cutoff `k` is known at prediction time without knowing final
   election length `N`.

---

## Leakage Prevention

- `outcome` is never an input feature.
- Models at a cutoff never observe later votes or comments.
- **No final-length leakage:** Raw observed counts (`observed_votes`,
  `support_votes`, `oppose_votes`, `neutral_votes`, `signed_votes`,
  `unique_voters`) and cumulative `elapsed_hours` are excluded from
  `vote_features`, retaining only scale-invariant ratios, voting rates, and
  early-vs-late support-share trends.
- **Strict temporal graph snapshots:**
  - Historical degree/pair/reciprocal statistics use strictly `edge_timestamp < t_E`.
  - Monthly Link Analysis snapshots (Signed PageRank & HITS) use strictly
    `edge_timestamp < month_start(t_E) <= t_E`.
  - Quarterly Signed GNN graphs `G_{<Q}` use strictly
    `edge_timestamp < quarter_start(t_E) <= t_E`, with 100% inductive node
    features standardized strictly on training quarters.
- **Clean modality separation:**
  - `pure_graph_only` and `signed_gnn_pure` receive **zero** current election
    vote signs (`stance`).
  - `text_only` and `roberta-base` receive **zero** vote signs, counts, user
    IDs, or graph features. Standard leading stance headers are stripped in
    `txt_clean` during preprocessing (~2.1% irregular variants remain).
- TF-IDF, scalers, and late-fusion meta-learners are fitted without touching
  the test split.

---

## Implemented Models

1. **Majority-class baseline:** Predicts the training majority class.
2. **Pure Graph — Link Analysis (`pure_graph_only`, 26 features, no current votes):**
   Strictly historical network features including candidate in-edges (past
   candidacies), **candidate out-edges as past voter** (unlocking 71.3% of
   candidates who voted in prior RfAs), **reciprocal edges** (`candidate -> voter`),
   monthly **Signed PageRank & HITS (Hub/Authority)** scaled to remain invariant
   to network growth, and early-voter **co-voting Jaccard overlap**.
3. **Pure Signed GNN (`signed_gnn_pure`, no current votes):** 2-layer inductive
   **Temporal Signed R-GCN** separating 4 directed signed edge types
   (`support_out`, `support_in`, `oppose_out`, `oppose_in`) + Attention Readout
   over the candidate and early-voter 2-hop embeddings (zero current vote signs).
4. **Vote statistics (`vote_statistics`, 12 scale-invariant features):** Signed
   and overall support/oppose/neutral ratios, unique-voter share, vote rates
   per hour, and first-half vs. second-half support-share trend.
5. **Vote + Link Analysis (`vote_and_graph`, 44 features):** Combines the 12
   vote features, 26 historical Link Analysis features, and 6 prestige-weighted
   early-vote interactions (`pagerank_weighted_support_share`,
   `hub_weighted_support_share`, `activity_weighted_support_share`,
   `prestige_support_delta`, and voter historical alignment).
6. **Signed GNN (`signed_gnn`):** Full 2-layer inductive **Temporal Signed
   R-GCN** + vectorized **Attention Readout** over early signed votes
   `(voter_embedding, candidate_embedding, edge_history, stance)` (3-seed
   ensemble trained on Modal L4 GPUs).
7. **TF-IDF text-only (`text_only`):** Word 1–2 gram TF-IDF (max 40,000
   features) + balanced Logistic Regression.
8. **RoBERTa-base text-only (`roberta-base`):** Overlapping 512-token chunks
   with election-level logit averaging, trained across all 7 windows on Modal
   L4 GPUs with validation and test probabilities saved.
9. **TF-IDF + Vote/Graph (`text_and_graph`):** 5-fold out-of-fold **Late Fusion
   Stacking** on calibrated log-odds of TF-IDF, Vote + Link Analysis, and Vote
   statistics (eliminating early-fusion feature-scale collapse).
10. **Multimodal Late Fusion (`multimodal_fusion`):** Calibrated L2-regularized
    Logistic Regression meta-learner stacking standardized log-odds of
    **RoBERTa-base (Text)** + **Signed GNN (2-hop Network)** + **Vote + Link
    Analysis**, with regularization `C` selected strictly by 5-fold CV Log-Loss
    inside Validation (2008).

---

## Final Results

### Percentage windows (Test Macro-F1 %)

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
| **Multimodal Fusion (RoBERTa + GNN + Vote/Link)** | **82.91** | 88.60 | **92.83** | 95.84 |

### Fixed-vote windows (Test Macro-F1 %, deployment-realistic)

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
| **Multimodal Fusion (RoBERTa + GNN + Vote/Link)** | 79.77 | **83.32** | **88.80** |

---

## Statistical Significance (Paired Bootstrap & Exact McNemar Test)

Comparing **Multimodal Fusion** vs. **Vote statistics** (10,000 paired bootstrap
resamples on test elections):

| Window | Multimodal F1 | Vote Stats F1 | $\Delta$ Macro-F1 | Bootstrap $p$ | Discordant (Wins / Losses) | McNemar $p$ |
|---|---:|---:|---:|---:|---:|---:|
| **10%** | **82.91%** | 79.86% | **+3.05** | **0.0152** | **41 / 21** | **0.0151** |
| **25%** | **88.60%** | 86.79% | **+1.81** | **0.0276** | **20 / 8** | **0.0357** |
| 50% | 92.83% | 92.22% | +0.62 | 0.4764 | 14 / 10 | 0.5413 |
| 75% | 95.84% | 96.01% | -0.18 | 0.7200 | 8 / 9 | 1.0000 |
| 5 votes | 79.77% | 78.77% | +1.00 | 0.4000 | 22 / 18 | 0.6358 |
| 10 votes | 83.32% | 83.29% | +0.03 | 0.9628 | 12 / 12 | 1.0000 |
| **20 votes** | **88.80%** | 85.76% | **+3.04** | **0.0004** | **22 / 6** | **0.0037** |

Multimodal fusion yields **statistically significant gains** over the vote
baseline at `10%` ($p = 0.015$), `25%` ($p = 0.028$), and `20 votes`
($p = 0.0004$), and all three modalities receive substantial learned fusion
weights across windows (see `results/taskB/fusion_weights.csv`).

---

## Key Findings & Early Disagreement Analysis

### 1. 2-Hop Signed GNN outperforms 1-hop Link Analysis on all 7/7 pure-graph benchmarks
Without seeing a single current election vote sign, `signed_gnn_pure` beats
1-hop `pure_graph_only` in every window (`73.47%` vs `69.62%` at 10%; `76.24%`
vs `70.88%` at 75%; `62.13%` vs `58.20%` at 20 votes), confirming that 2-hop
signed message passing extracts community structure beyond 1-hop degree and
PageRank statistics.

### 2. Early disagreement patterns sharply separate Approved vs. Rejected elections
On the 2009–2012 test cohort (`N >= 20`, 537 elections):
- **First opposition arrives dramatically earlier in rejected RfAs:** median
  first oppose occurs at **vote #3** for Rejected elections vs. **vote #31**
  for Approved elections.
- **Approval probability collapses rapidly with early opposition:**
  - 0 opposes in first 5 votes (`n=332`): **74.4%** approved
  - 1 oppose in first 5 votes (`n=79`): **29.1%** approved
  - 2 opposes in first 5 votes (`n=43`): **14.0%** approved
  - 3+ opposes in first 5 votes (`n=83`): **1.2%** approved

### 3. Text & Graph shine most on Contested (mixed-vote) and hidden-risk Unanimous elections
Stratifying fixed-vote test elections into **Contested** (both support and
oppose present in the prefix) vs. **Unanimous** (one-sided early prefix):

| Regime & Window | Vote Stats | RoBERTa | Vote + Link | Signed GNN | Multimodal Fusion |
|---|---:|---:|---:|---:|---:|
| **Contested — 5 votes** (`n=172`) | 53.46 | **71.44** | 61.46 | 53.06 | 64.50 |
| **Contested — 20 votes** (`n=347`) | 79.94 | 80.49 | 82.90 | 78.40 | **84.68** |
| **Unanimous — 5 votes** (`n=365`) | 66.88 | 68.09 | 69.03 | **71.71** | 70.11 |
| **Unanimous — 10 votes** (`n=269`) | 60.56 | 60.20 | 61.18 | **67.20** | 63.88 |

- When the first 5 votes disagree (**Contested**), raw `vote_statistics` drops
  to **53.46%**, whereas **Link Analysis** jumps **+8.0 pts** (`61.46%`),
  **Multimodal Fusion** jumps **+11.0 pts** (`64.50%`), and **RoBERTa** reading
  the early critique jumps **+18.0 pts** (`71.44%`).
- When the first 5–10 votes are all one-sided (**Unanimous**, where 25.6% of
  all-support 5-vote prefixes still end up Rejected), **Signed GNN** leads at
  **71.71%** (5 votes, +4.8 pts) and **67.20%** (10 votes, +6.6 pts) by spotting
  network-level warning signs invisible to vote counts.

### 4. Fusion Strategy Ablation: Why Calibrated Late Fusion beats Intermediate Embedding Concatenation

To test whether joint representation-level fusion outperforms probability-level
late fusion, we also trained an **Intermediate Embedding-Concat Fusion** model
(`joint_roberta_gnn`, in `votelens/outcome/joint_fusion.py`): 3-fold out-of-fold
768-dim RoBERTa CLS embeddings are projected to 64-dim, concatenated with the
64-dim Signed R-GCN + Attention representation and their elementwise product
`[e_text || e_gnn || (e_text * e_gnn)]` (with 20% modality dropout), and trained
end-to-end across all 7 windows on Modal L4 GPUs.

| Fusion Strategy | 10% | 25% | 50% | 75% | 5 votes | 10 votes | 20 votes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Intermediate Concat (`[h_RoBERTa \|\| h_SignedGNN]`) | 80.52 | 86.42 | 91.70 | 91.35 | 77.56 | 81.90 | 86.56 |
| Late Fusion — `TF-IDF + Vote/Link` | 81.70 | 88.75 | 92.38 | 95.20 | **80.34** | 83.18 | 88.26 |
| Late Fusion — `RoBERTa + Vote/Link` | 81.40 | **88.80** | **93.01** | **97.14** | 79.58 | **83.32** | 87.67 |
| **Late Fusion — `RoBERTa + Signed GNN + Vote/Link` (3-way)** | **82.91** | 88.60 | 92.83 | 95.84 | 79.77 | **83.32** | **88.80** |

**Key takeaway:** Calibrated Late Fusion outperforms Intermediate Embedding
Concatenation across **all 7/7 observation windows** by +1.13 to +4.48
Macro-F1 points (statistically significant at `25%` $p = 0.020$ and `75%`
$p < 0.0001$). With only 1,673–2,188 training elections, projecting dense
768-dim transformer representations alongside GNN embeddings into a joint MLP
overfits rapidly (e.g., at `75%`, validation F1 reaches 95.32% while test F1
drops to 91.35%), whereas Late Fusion optimizes each modality independently
and stacks only three calibrated log-odds scalars.

---

## Reproducible Commands

Run CPU baselines (Link Analysis + Late Fusion):

```bash
python -m votelens.task_b --data data/election_model.csv --output outputs/task_b --protocol all
```

Run Inductive Temporal Signed R-GCN (local or parallel on Modal L4 GPUs):

```bash
# Parallel on Modal GPU:
modal run votelens/outcome/modal_runner.py --mode gnn

# Or locally:
python -m votelens.task_b_gnn --data data/election_model.csv --output outputs/task_b_gnn --protocol all
```

Run RoBERTa-base with saved validation and test probabilities (parallel on Modal L4 GPUs):

```bash
modal run votelens/outcome/modal_runner.py --mode roberta
```

Run Multimodal Late Fusion, Paired Bootstrap & McNemar tests, Borderline Analysis, and generate all figures in `results/taskB/`:

```bash
python -m votelens.outcome.evaluate_all
```

---

## Implementation Layout & Result Artifacts

```text
votelens/task_b.py                       CPU baselines & Link Analysis CLI
votelens/task_b_gnn.py                   Inductive Signed R-GCN CLI
votelens/task_b_roberta.py               RoBERTa fine-tuning CLI
votelens/outcome/protocol.py             chronological splits and observation windows
votelens/outcome/graph.py                temporal Signed PageRank, HITS, & co-voting
votelens/outcome/features.py             scale-invariant vote & historical graph features
votelens/outcome/models.py               classical baselines + OOF Late Fusion stacking
votelens/outcome/gnn.py                  2-layer Temporal Signed R-GCN + Attention Readout
votelens/outcome/transformer.py          RoBERTa chunked fine-tuning with probability export
votelens/outcome/modal_runner.py         parallel Modal L4 GPU runner for GNN & RoBERTa
votelens/outcome/evaluate_all.py         Multimodal Fusion, significance tests, & plots
results/taskB/                           tracked CSV summaries & publication figures
```

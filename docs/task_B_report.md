# Task B: Early Election-Outcome Prediction in Wikipedia RfA — Methods & Experimental Report

This document provides a complete, paper-ready specification of the problem formulation, leakage-prevention safeguards, model architectures (Vote Baselines, Text Models, Temporal Link Analysis, Inductive Signed R-GCN, and Multimodal Fusion), and full experimental results for **Task B**.

---

## 1. Problem Formulation & Data Structure

### 1.1 Prediction Target
Given only the early portion of a Wikipedia Request for Adminship (RfA) election $E$, predict its final outcome:

$$y_E \in \{-1\text{ (Rejected)},\; +1\text{ (Approved)}\}$$

### 1.2 Multi-Level Community Graph Structure
The prepared dataset (`data/election_model.csv`) contains **188,904 timestamped signed votes** across **4,089 elections** (2003–2013), representing a dense, longitudinal online community rather than isolated star graphs:

- **Unified community nodes:** Normalizing Wikipedia usernames case-insensitively and mapping underscores to spaces merges **140 capitalization variants** (e.g., `Aitias`/`aitias`, `Adamfinmo`/`adamfinmo`), yielding **11,128 unique users** (`0%` missing voter or candidate usernames).
- **Repeated participation across elections:** Each voter participates in an average of **18.6 elections** (median 3; top active voters such as `Siva1979`, `Mailer diablo`, and `Wizardman` cast 807–1,225 votes).
- **Candidates are active prior voters:** **71.3%** of candidates (`2,473 / 3,468`) also voted in other elections, while **14.1%** (`490 / 3,468`) ran multiple times (up to 7 candidacies). Modeling all users in a single directed signed graph $u \xrightarrow{s \in \{+1, -1\}} v$ therefore unlocks rich behavioral context even for the **74.5%** of test candidates who have never previously run for adminship.
- **Asymmetric election length:** Overall election size has a median of **36 votes** (mean 46.2, IQR 12–69, max 277), but differs sharply by outcome: **Approved** elections have a median of **57 votes** (mean 61.3), whereas **Rejected** elections have a median of only **17 votes** (mean 33.0) due to early withdrawals and snowball closures.

![Distribution of Votes per RfA Election](../results/taskB/votes_distribution.png)

---

## 2. Evaluation Protocol & Leakage Prevention

### 2.1 Chronological Whole-Election Split
Random splitting is strictly avoided. All votes and comments from one election belong to the same split, ordered by election start timestamp $t_E$:

| Split | Years | Role |
|---|---|---|
| **Graph warm-up** | 2003 | Historical graph edges only (excluded from evaluation) |
| **Train** | 2004–2007 | Model fitting & feature/text preprocessing |
| **Validation** | 2008 | Hyperparameter, epoch, and late-fusion weight selection |
| **Test** | 2009–2012 | Single final held-out evaluation (refit on 2004–2008) |

> **Split alignment note:** Task A uses an election-grouped 70% / 15% / 15% chronological split over all dated elections (2003–2013) to maximize vote-level comment coverage, whereas Task B uses calendar-year boundaries (2004–2007 / 2008 / 2009–2012) so that 2003 initializes the historical network and every evaluation split spans complete calendar years.

### 2.2 Dual Observation-Window Protocols
Within each election, votes are sorted chronologically by `(timestamp, textid)` and truncated to the first $k$ votes:

1. **Deployment-Realistic Fixed-Vote Windows** (`N >= 20` common cohort; Train: 1,673 | Val: 361 | Test: 537):
   - Cutoffs: **`5 votes`**, **`10 votes`**, **`20 votes`**.
   - Realistic for live deployment because $k$ is known at prediction time without knowing the final election length $N$.
2. **Retrospective Percentage Windows** (`N >= 10` common cohort; Train: 2,188 | Val: 429 | Test: 641):
   - Cutoffs: **`10%`**, **`25%`**, **`50%`**, **`75%`**, with $k = \max(1, \lfloor w \cdot N \rfloor)$.
   - Standard retrospective benchmark measuring how predictability evolves across relative election progress.

The primary evaluation metric is **two-class Macro-F1** (balancing Approved and Rejected classes equally), reported with 95% bootstrap confidence intervals.

### 2.3 Rigorous Leakage-Prevention Safeguards
1. **Elimination of final election length ($N$) leakage:** Because Approved elections are ~3× longer than Rejected elections, including raw observed vote counts ($k = \lfloor w N \rfloor$) or cumulative elapsed time in percentage windows leaks final election length (a classifier using only `observed_votes` alone reaches 75.54% Macro-F1 on percentage windows; `elapsed_hours` alone reaches 82.8% at 75%). Therefore, all raw count columns (`observed_votes`, `support_votes`, `oppose_votes`, `neutral_votes`, `signed_votes`, `unique_voters`) and `elapsed_hours` are excluded from `vote_features`, retaining strictly **scale-invariant ratios, rates, and trends**.
2. **Strict temporal causality in historical graphs:**
   - Pre-election node, pair, and reciprocal histories aggregate strictly edges with $\text{timestamp} < t_E$.
   - Monthly Link Analysis snapshots (Signed PageRank & HITS) aggregate strictly edges before the election's calendar month: $\text{timestamp} < \text{month\_start}(t_E) \le t_E$.
   - Quarterly Signed GNN graphs $G_{<Q}$ aggregate strictly edges before the election's calendar quarter: $\text{timestamp} < \text{quarter\_start}(t_E) \le t_E$, with inductive node feature standardization fitted solely on training quarters.
3. **Clean modality separation:**
   - `Pure Graph (Link Analysis)` and `Pure Signed GNN` receive **zero** current-election vote signs (`stance`).
   - `TF-IDF` and `RoBERTa-base` receive **zero** vote signs, counts, user IDs, or graph features. Standard leading stance headers are stripped in `txt_clean` during preprocessing (~2.1% irregular variants remain).
4. **Zero test leakage in fusion:** TF-IDF vectorizers, feature scalers, base-model hyperparameters, and late-fusion meta-learner weights are selected strictly on Train / Validation (2004–2008) before touching Test (2009–2012).

---

## 3. Methodology: Models & How Each Works

### 3.1 Baselines
- **Majority Class (`majority_class`):** Always predicts the training majority outcome (`Approved`), establishing the class-imbalance floor.
- **Vote Statistics (`vote_statistics`):** Extracts **12 scale-invariant numerical features** from the observed prefix:
  - Signed ratios: `support_share_signed`, `oppose_share_signed`
  - Overall shares: `support_share_all`, `oppose_share_all`, `neutral_share_all`, `unique_voter_share`
  - Early velocity: `vote_rate_per_hour`, `support_rate_per_hour`, `oppose_rate_per_hour`
  - Trajectory: `first_half_support_share`, `second_half_support_share`, and `support_share_trend` (second half minus first half)
  - Standardized with `StandardScaler` and classified via class-balanced L2 `LogisticRegression` ($C \in \{0.01, 0.1, 1.0, 10.0\}$ tuned on Validation 2008).

### 3.2 Early-Comment Opinion Mining (Text-Only Models)
All comments with `text_status = ready` inside the first $k$ votes are concatenated in chronological order:
- **TF-IDF Text-Only (`text_only`):** Word unigrams and bigrams (`ngram_range=(1, 2)`, `min_df=2`, `max_features=40000`, `sublinear_tf=True`) + class-balanced Logistic Regression.
- **RoBERTa-base Text-Only (`roberta-base`):** Fine-tuned `roberta-base` (AdamW, `lr=2e-5`, effective batch size 16, linear warmup 10%, up to 3 epochs on Modal L4 GPUs). Because concatenated election discussions can exceed 512 tokens, long texts are tokenized into **overlapping 512-token chunks** (stride 64). During training, chunk losses are weighted inversely by chunk count and class frequency so every election contributes equally. At inference, chunk logits are averaged per election and passed through softmax to produce calibrated election probabilities $p_{\text{RoBERTa}} = P(\text{Approved} \mid \text{prefix text})$.

### 3.3 Temporal Signed-Network Link Analysis (`votelens/outcome/graph.py`, `features.py`)
At the start of each calendar month, we construct two directed weighted adjacency matrices from all strictly prior signed votes: a positive support graph $A^+$ (`stance = +1`) and a negative opposition graph $A^-$ (`stance = -1`). On each monthly snapshot, we compute:
- **Signed PageRank:** Weighted directed PageRank (damping $d = 0.85$) on $A^+$ (`pos_pr`) and $A^-$ (`neg_pr`), multiplied by the number of active nodes $N_t$ so the average score stays normalized at `1.0` across 2004–2012 (eliminating temporal scale drift as the network grows).
- **HITS Hub & Authority:** Power-iteration Hub (`pos_hub`) and Authority (`pos_auth`) scores on $A^+$, scaled by $\sqrt{N_t}$ so the RMS score stays invariant to network size. High-Authority nodes are well-endorsed community members; high-Hub nodes are veteran voters who regularly evaluate prominent candidates.

From these temporal graphs we form two cleanly separated feature sets:
1. **Pure Graph — Link Analysis (`pure_graph_only`, 26 features, ZERO current vote signs):**
   - *Candidate in-edges (6):* historical support, oppose, neutral, total, signed support share, and unique voters from prior candidacies.
   - *Candidate out-edges as past voter (4):* candidate's prior voting volume, support count, support tendency, and unique candidates evaluated (unlocking context for 71.3% of candidates).
   - *Candidate Link Analysis (4):* `candidate_pos_pagerank`, `candidate_neg_pagerank`, `candidate_pos_authority`, `candidate_pos_hub`.
   - *Observed early voters (7):* mean/median/max prior activity, mean historical support tendency, known-voter fraction, mean `pos_pagerank`, and mean `pos_hub`.
   - *Pairwise, Reciprocal, & Community structure (5):* prior `voter -> candidate` history (2), **reciprocal `candidate -> voter` history** (2 — whether the candidate previously supported/opposed the voters now evaluating them), and **early-voter co-voting Jaccard similarity** (1 — whether early voters come from one tight clique or independent parts of Wikipedia).
2. **Vote + Link Analysis (`vote_and_graph`, 44 features):** Combines the 12 vote features, 26 pure graph features, and **6 prestige-weighted early-vote interactions**:
   - `pagerank_weighted_support_share`: early signed support share weighted by $0.5 + \text{pos\_pr}(u_i)$
   - `hub_weighted_support_share`: weighted by $0.5 + \text{pos\_hub}(u_i)$
   - `activity_weighted_support_share`: weighted by $0.5 + \log(1 + \text{past\_total}(u_i))$
   - `prestige_support_delta`: $\text{pagerank\_weighted\_support\_share} - \text{support\_share\_signed}$ (positive when high-prestige veterans are more supportive than newcomers; negative when veterans oppose)
   - `current_vote_historical_alignment` and its coverage (whether early voters act consistently with or deviate from their historical voting habits)

### 3.4 Inductive Temporal Signed R-GCN + Attention Readout (`votelens/outcome/gnn.py`)
To capture **multi-hop signed structural balance** (e.g., *supporter of a supporter*, *opponent of a trusted user*) beyond 1-hop heuristics, we design a 2-layer inductive **Temporal Signed R-GCN** trained across quarterly historical graph snapshots $G_{<Q}$:

1. **Inductive Node Features ($X_Q \in \mathbb{R}^{N \times 14}$):** Strictly computed from edges before quarter $Q$ (`log1p` out/in support, oppose, neutral counts; out/in support shares; out/in known flags; `log1p` positive/negative PageRank and positive Hub/Authority). Using no learnable user-ID lookup table makes the encoder **100% inductive** to unseen users in 2009–2012.
2. **2-Layer Relational Signed Message Passing (`hidden_dim = 64`):** Separates 4 directed, log-count row-normalized sparse adjacency relations — `pos_out`, `pos_in`, `neg_out`, `neg_in` — with residual skip connections, LayerNorm, GELU, and Dropout (`0.25`):
   $$h^{(l+1)} = \text{LayerNorm}\!\left(\text{GELU}\!\left(W_0 h^{(l)} + \sum_{r \in \{+_{\text{out}}, +_{\text{in}}, -_{\text{out}}, -_{\text{in}}\}} W_r \tilde{A}_r h^{(l)}\right) + \text{skip}(h^{(l)})\right)$$
3. **Vectorized Election-Level Attention Readout:** For an election $E$ with candidate $c$ and observed early votes $(u_1, s_1), \dots, (u_k, s_k)$:
   - Each vote representation combines the 2-hop voter embedding $h_{u_i}$, candidate embedding $h_c$, interaction $h_{u_i} \odot h_c$, 4 pre-election pair/reciprocal edge counts $e_i$, and (in full mode) one-hot stance $\text{oh}(s_i)$:
     $$v_i = \text{MLP}\big([h_{u_i} \;\|\; h_c \;\|\; (h_{u_i} \odot h_c) \;\|\; e_i \;\|\; \text{oh}(s_i)]\big)$$
   - A learned attention network assigns normalized importance weights $\alpha_i = \text{softmax}_i(\text{Attn}(v_i))$ across the $k$ early votes, producing attention-pooled $z_{\text{attn}} = \sum_i \alpha_i v_i$, mean-pooled $z_{\text{mean}}$, and an attention-weighted signed support ratio.
   - Concatenating $[z_{\text{attn}} \;\|\; z_{\text{mean}} \;\|\; h_c \;\|\; \text{vote\_summary}]$ into a 2-layer MLP yields the election logit.
4. **Two evaluated variants (3-seed ensembles, trained on Modal L4 GPUs with class-weighted BCE + CosineAnnealingLR):**
   - **`signed_gnn_pure` (Ablation):** Masks out current stance $\text{oh}(s_i)$ and vote summary completely, predicting solely from who is running and who showed up in the 2-hop historical graph.
   - **`signed_gnn` (Full):** Uses the full signed early votes alongside 2-hop Signed R-GCN embeddings.

### 3.5 Multimodal Fusion Architectures Compared
We systematically compare **three multimodal fusion paradigms**:

1. **Early Fusion (deprecated baseline):** Raw `hstack` of 40,000 L2-normalized sparse TF-IDF columns with dense `StandardScaler` numerical features. Under L2 regularization ($C=0.1$), dense features dominated the small TF-IDF entries, causing the combined model to collapse identically onto the numerical branch at `50%` and `75%`.
2. **Intermediate Embedding-Concat Fusion (`joint_roberta_gnn`, `votelens/outcome/joint_fusion.py`):**
   - Extracts **3-fold out-of-fold 768-dim RoBERTa CLS embeddings** on training splits (preventing train-overfit dominance over the GNN branch) and full-model embeddings on validation/test.
   - Projects text and GNN representations to shared 64-dim LayerNorm spaces (`e_text`, `e_gnn`), applies **20% modality dropout** during training, and classifies `[e_text || e_gnn || (e_text ⊙ e_gnn) || vote_summary]` via a Joint MLP (3-seed ensemble on Modal L4 GPUs).
3. **Calibrated Late Fusion — Proposed (`multimodal_fusion`, `votelens/outcome/evaluate_all.py`):**
   - **Phase 1:** Independently train **RoBERTa-base (Text)**, **Signed GNN (2-hop Network)**, and **Vote + Link Analysis** on Train (2004–2007) to obtain unbiased out-of-sample probabilities on Validation (2008), and refit on Train+Val (2004–2008) for Test (2009–2012).
   - **Phase 2:** Transform each modality's probability into log-odds $\ell_m = \log\frac{p_m}{1-p_m}$, standardize using Validation (2008) statistics, and fit a class-balanced L2 `LogisticRegression` meta-learner on Validation (2008) with regularization $C \in \{0.05, 0.1, 0.25, 0.5, 1.0\}$ selected strictly by **5-fold CV Log-Loss** inside Validation (2008). The meta-learner is then applied once to Test (2009–2012).
   - We also include two Late Fusion ablations: `TF-IDF + Vote/Link` (`text_and_graph`, using 5-fold OOF stacking on Train+Val) and `RoBERTa + Vote/Link` (`roberta_and_graph`, 2-way stacking).

```text
  [Early Comments]       ──▶ RoBERTa-base (L4 GPU)          ──▶ logit_text ──┐
  [2-Hop Signed History] ──▶ Signed R-GCN + Attn (L4 GPU)   ──▶ logit_gnn  ──┼──▶ Calibrated Late Fusion ──▶ Outcome
  [Early Votes + Network]──▶ Vote + Signed PageRank/HITS    ──▶ logit_vote ──┘    (3-weight meta-learner)
```

---

## 4. Experimental Results

### 4.1 Main Results (Test Two-Class Macro-F1 %)

#### Deployment-Realistic Fixed-Vote Windows (`N >= 20`, 537 Test Elections)

| Model | 5 votes | 10 votes | 20 votes |
|---|---:|---:|---:|
| Majority class | 34.03 | 34.03 | 34.03 |
| Vote statistics (scale-invariant) | 78.77 | 83.29 | 85.76 |
| TF-IDF text-only | 76.13 | 79.65 | 84.73 |
| RoBERTa-base text-only | 78.95 | 81.74 | 86.57 |
| Vote + Link Analysis (Signed PageRank/HITS) | 79.69 | **83.32** | 87.12 |
| Signed GNN (2-hop R-GCN + Attention) | 78.20 | 81.56 | 86.03 |
| **Multimodal Late Fusion (RoBERTa + Signed GNN + Vote/Link)** | **79.77** | **83.32** | **88.80*** |

![Deployment-Realistic Fixed-Vote Windows](../results/taskB/task_b_fixed_windows.png)

#### Retrospective Percentage Windows (`N >= 10`, 641 Test Elections)

| Model | 10% | 25% | 50% | 75% |
|---|---:|---:|---:|---:|
| Majority class | 30.17 | 30.17 | 30.17 | 30.17 |
| Vote statistics (scale-invariant) | 79.86 | 86.79 | 92.22 | 96.01 |
| TF-IDF text-only | 77.47 | 85.40 | 88.42 | 90.75 |
| RoBERTa-base text-only | 80.01 | 87.47 | 91.56 | 93.40 |
| Vote + Link Analysis (Signed PageRank/HITS) | 81.73 | 88.22 | 92.07 | **96.34** |
| Signed GNN (2-hop R-GCN + Attention) | 81.75 | 87.93 | 91.82 | 94.87 |
| **Multimodal Late Fusion (RoBERTa + Signed GNN + Vote/Link)** | **82.91*** | **88.60*** | **92.83** | 95.84 |

![Retrospective Percentage Windows](../results/taskB/task_b_percentage_windows.png)

**Main takeaways:**
1. **`Vote statistics` wins 0 out of 7 windows** once leakage is removed and network/text signals are properly modeled.
2. **Even without seeing vote signs**, `RoBERTa-base` outperforms `TF-IDF` across **all 7/7 windows** (+1.8 to +3.1 Macro-F1; $p < 0.01$ at 50% and 75%) and even beats `Vote statistics` at `10%` (80.01%), `25%` (87.47%), `5 votes` (78.95%), and `20 votes` (86.57%).
3. **Standalone `Signed GNN`** is the strongest single model at `10%` (81.75%, +1.89 over Vote statistics) and surpasses `Vote statistics` at `25%` (87.93%) and `20 votes` (86.03%).
4. **`Multimodal Late Fusion`** achieves the highest overall performance across early and mid windows, reaching **82.91%** at `10%`, **88.60%** at `25%`, **92.83%** at `50%`, and **88.80%** at `20 votes`.

---

### 4.2 Statistical Significance (Paired Bootstrap & Exact McNemar Test)

We evaluate paired significance between **Multimodal Late Fusion** and **Vote Statistics** using 10,000 paired bootstrap resamples and exact two-sided McNemar tests on discordant test elections:

| Window | Multimodal F1 | Vote Stats F1 | $\Delta$ F1 | 95% CI of $\Delta$ | Bootstrap $p$ | Discordant (Wins / Losses) | McNemar $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **10%** | **82.91%** | 79.86% | **+3.05** | [+0.69, +5.43] | **0.0152** | **41 / 21** | **0.0151** |
| **25%** | **88.60%** | 86.79% | **+1.81** | [+0.20, +3.43] | **0.0276** | **20 / 8** | **0.0357** |
| 50% | 92.83% | 92.22% | +0.62 | [-0.85, +2.15] | 0.4764 | 14 / 10 | 0.5413 |
| 75% | 95.84% | 96.01% | -0.18 | [-1.48, +1.11] | 0.7200 | 8 / 9 | 1.0000 |
| 5 votes | 79.77% | 78.77% | +1.00 | [-1.30, +3.29] | 0.4000 | 22 / 18 | 0.6358 |
| 10 votes | 83.32% | 83.29% | +0.03 | [-1.69, +1.75] | 0.9628 | 12 / 12 | 1.0000 |
| **20 votes** | **88.80%** | 85.76% | **+3.04** | [+1.13, +5.06] | **0.0004** | **22 / 6** | **0.0037** |

Multimodal fusion delivers **statistically significant gains** over the vote-statistics baseline at **`10%`** ($p = 0.015$), **`25%`** ($p = 0.028$), and **`20 votes`** ($p = 0.0004$). At `10%`, Multimodal Fusion also significantly beats standalone `RoBERTa-base` (+2.90, $p_{\text{boot}} = 0.0148$, $p_{\text{McNemar}} = 0.0226$).

---

### 4.3 Ablation 1: Pure Historical Graph (1-Hop Link Analysis vs. 2-Hop Signed R-GCN)

Holding current election vote signs strictly hidden (`stance` masked out), we compare 1-hop Link Analysis (`pure_graph_only`) against 2-layer Signed R-GCN (`signed_gnn_pure`):

| Pure Historical Graph Model (No Current Votes) | 10% | 25% | 50% | 75% | 5 votes | 10 votes | 20 votes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pure Graph — 1-hop + Link Analysis (`pure_graph_only`) | 69.62 | 67.42 | 66.56 | 70.88 | 59.03 | 59.01 | 58.20 |
| **Pure Signed GNN — 2-hop R-GCN (`signed_gnn_pure`)** | **73.47** | **71.99** | **72.71** | **76.24** | **59.84** | **60.65** | **62.13** |
| **Gain of 2-hop Signed R-GCN** | **+3.85** | **+4.57** | **+6.15** | **+5.36** | **+0.81** | **+1.64** | **+3.93** |

**Finding:** 2-hop Signed R-GCN outperforms 1-hop Link Analysis on **all 7 out of 7 windows**, proving that relational signed message passing learns community standing and structural balance beyond local degree and PageRank features.

---

### 4.4 Ablation 2: Fusion Strategy Comparison & Learned Modality Weights

Comparing Intermediate Embedding Concatenation against 2-way and 3-way Late Fusion:

| Fusion Strategy | 10% | 25% | 50% | 75% | 5 votes | 10 votes | 20 votes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Intermediate Concat (`[h_RoBERTa \|\| h_SignedGNN]`) | 80.52 | 86.42 | 91.70 | 91.35 | 77.56 | 81.90 | 86.56 |
| Late Fusion — `TF-IDF + Vote/Link` | 81.70 | 88.75 | 92.38 | 95.20 | **80.34** | 83.18 | 88.26 |
| Late Fusion — `RoBERTa + Vote/Link` | 81.40 | **88.80** | **93.01** | **97.14** | 79.58 | **83.32** | 87.67 |
| **Late Fusion — `RoBERTa + Signed GNN + Vote/Link` (3-way)** | **82.91** | 88.60 | 92.83 | 95.84 | 79.77 | **83.32** | **88.80** |

**Two key ablation insights:**
1. **Late Fusion beats Intermediate Embedding Concatenation across all 7/7 windows** (+1.13 to +4.48 Macro-F1; significant at `25%` $p = 0.0196$ and `75%` $p < 0.0001$). On ~1,673–2,188 training elections, concatenating high-dimensional neural embeddings (`768d + 192d`) into a joint MLP overfits (e.g., at `75%`, validation F1 is 95.32% vs. test F1 91.35%), whereas stacking three calibrated log-odds scalars generalizes much more reliably.
2. **Additive contribution of Signed GNN:** Comparing `RoBERTa + Vote/Link` (without GNN) vs. 3-way `RoBERTa + Signed GNN + Vote/Link` shows that Signed GNN provides **+1.51 Macro-F1** at `10%` (`81.40% -> 82.91%`) and **+1.13 Macro-F1** at `20 votes` (`87.67% -> 88.80%`), while `RoBERTa + Vote/Link` alone peaks at **97.14%** in the late `75%` window.

**Validation-selected normalized fusion weights** confirm genuine three-way synergy across windows:

| Window | $w_{\text{RoBERTa}}$ | $w_{\text{Signed GNN}}$ | $w_{\text{Vote+Link}}$ |
|---|---:|---:|---:|
| `10%` | 28.0% | **49.6%** | 22.3% |
| `25%` | **38.3%** | 29.6% | 32.1% |
| `50%` | 32.4% | **37.4%** | 30.2% |
| `75%` | 18.9% | 39.4% | **41.7%** |
| `5 votes` | 24.7% | 10.3% | **65.1%** |
| `10 votes` | 31.7% | 3.7% | **64.6%** |
| `20 votes` | 16.5% | 27.6% | **55.9%** |

![Graph Representation Ablation and Multimodal Fusion Weights](../results/taskB/task_b_graph_and_fusion_analysis.png)

---

### 4.5 Early Disagreement Patterns & Borderline Election Analysis

#### Empirical Disagreement Patterns (2009–2012 Test Cohort, `N >= 20`, 537 Elections)
- **Timing of first opposition:** The median first `Oppose` vote arrives at **vote #3** in Rejected elections compared to **vote #31** in Approved elections.
- **Early opposition rate:** Only **10.8%** of Approved elections receive an oppose vote within the first 5 votes (mean 0.14 opposes), compared to **67.3%** of Rejected elections (mean 1.65 opposes).
- **Sharp approval decay:** Elections with `0` opposes in the first 5 votes (`n=332`) pass **74.4%** of the time; `1` oppose (`n=79`) drops approval to **29.1%**; `2` opposes (`n=43`) drops it to **14.0%**; and `3+` opposes (`n=83`) drops it to **1.2%**.

#### Stratified Performance: Contested vs. Unanimous Early Prefixes
Splitting test elections into **Contested** (both support and oppose appear in the early prefix) vs. **Unanimous** (all observed signed votes agree) reveals *where* each modality matters most:

| Regime & Window | $n$ | Vote Stats | RoBERTa | Vote + Link | Signed GNN | Multimodal Fusion |
|---|---:|---:|---:|---:|---:|---:|
| **Contested — 5 votes** | 172 | 53.46 | **71.44** | 61.46 | 53.06 | 64.50 |
| **Contested — 10 votes** | 268 | 75.17 | 75.10 | **77.30** | 69.65 | 74.44 |
| **Contested — 20 votes** | 347 | 79.94 | 80.49 | 82.90 | 78.40 | **84.68** |
| **Unanimous — 5 votes** | 365 | 66.88 | 68.06 | 71.19 | **71.73** | 70.12 |
| **Unanimous — 10 votes** | 269 | 60.63 | 60.25 | 62.40 | **67.22** | 63.87 |
| **Unanimous — 20 votes** | 190 | 70.10 | **72.00** | 70.93 | 70.10 | **72.00** |

![Borderline Contested vs. Unanimous Analysis](../results/taskB/task_b_borderline_analysis.png)

- **On contested 5-vote prefixes (`n=172`):** Simple vote counting collapses to **53.46% Macro-F1** (near random), whereas weighting votes by voter prestige (`Vote + Link Analysis`) jumps **+8.0 pts** (`61.46%`), `Multimodal Fusion` jumps **+11.0 pts** (`64.50%`), and `RoBERTa` reading the actual arguments jumps **+18.0 pts** (`71.44%`). At `20 votes` contested (`n=347`), `Multimodal Fusion` reaches **84.68%** (+4.74 over Vote statistics).
- **On unanimous 5–10 vote prefixes (`n=365`, `n=269`):** Even when all first 5 votes are Support, 25.6% still fail later. Here, `Signed GNN` outperforms every other model (**71.73%** at 5 votes, **+4.85 pts**; **67.22%** at 10 votes, **+6.59 pts**) by detecting community-level risk in the 2-hop historical graph.

---

## 5. Discussion, Limitations, & Future Work

### 5.1 Core Conclusions
1. **Early predictability:** RfA outcomes are predictable remarkably early (~80% Macro-F1 after 5 votes, 82.9% at 10%, and 88.8% after 20 votes).
2. **Complementary modalities:** Text semantics (`RoBERTa`) dominate early **contested** discussions where criticism distinguishes fatal concerns from minor reservations; 2-hop graph representations (`Signed GNN`) excel on **unanimous** early prefixes and pure-history prediction; and prestige-weighted early voting (`Vote + Link Analysis`) provides strong calibration across all stages.
3. **Why Late Fusion wins:** Combining heterogeneous pretrained language models, temporal GNNs, and tabular link-analysis models via calibrated log-odds stacking achieves statistically significant early gains (+3.04 Macro-F1 at 20 votes, $p=0.0004$) while avoiding the small-sample overfitting observed in dense embedding concatenation.

### 5.2 Limitations & Future Directions
- **Late-window saturation:** At `50%` and `75%`, the cumulative signed vote ratio already closely approximates the final consensus rule, so improvements over `Vote statistics` become smaller and non-significant ($p > 0.05$).
- **Residual irregular headers & account renames:** Preprocessing strips standard stance headers from `txt_clean` (~2.1% irregular variants remain in `election_model.csv`), and Wikipedia users who renamed accounts between elections appear as distinct nodes in the SNAP dataset.
- **Bayesian sequential stopping (Future Work):** Modeling the latent consensus rate $\theta_E$ with a Beta–Binomial posterior initialized by a `Pure Signed GNN` prior $\text{Beta}(\alpha_0, \beta_0)$ and updated sequentially as votes arrive would enable dynamic uncertainty-aware early stopping (predicting immediately when posterior certainty exceeds a threshold, and deferring ambiguous cases to later votes or deep text review).

---

## 6. Reproducibility Reference

```bash
# 1. CPU Baselines, Temporal Link Analysis (Signed PageRank/HITS), & OOF Late Fusion
python -m votelens.task_b --data data/election_model.csv --output outputs/task_b --protocol all

# 2. Inductive Temporal Signed R-GCN (Modal L4 GPUs in parallel, or local CLI)
modal run votelens/outcome/modal_runner.py --mode gnn
# Local fallback: python -m votelens.task_b_gnn --protocol all

# 3. RoBERTa-base with saved validation & test probabilities (Modal L4 GPUs in parallel)
modal run votelens/outcome/modal_runner.py --mode roberta

# 4. Intermediate Embedding-Concat Fusion ablation (Modal L4 GPUs in parallel)
modal run votelens/outcome/modal_runner.py --mode joint

# 5. Calibrated Multimodal Late Fusion, Significance Tests, Borderline Analysis, & Plots
python -m votelens.outcome.evaluate_all
```

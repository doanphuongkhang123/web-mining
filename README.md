# Wikipedia Requests for Adminship Web Mining

This project analyzes discussion and voting data from Wikipedia Requests for
Adminship (RfA). Its goals are to study support, opposition, and neutrality in
comments, analyze signed voting relationships, and predict election outcomes
from information available early in each election.

## Repository Overview

- [`data/`](data/) contains the raw SNAP records and the prepared modeling files.
- [`votelens/`](votelens/) contains data preparation and both experiments. The early
  outcome models and evaluation code live in [`votelens/outcome/`](votelens/outcome/).
- [`docs/`](docs/) explains the data preparation and experiment setup.
- [`results/`](results/) contains metrics and figures for both tasks.

## Data in the Repository

The source is [Stanford SNAP’s wiki-RfA dataset](https://snap.stanford.edu/data/wiki-RfA.html).
The repository provides three files for downstream tasks:

| File | Purpose |
|---|---|
| `data/stance_model.csv` | Comment-level data for stance classification |
| `data/election_model.csv` | Timestamped vote-level data for election-outcome prediction |
| `data/rfa_modeling.csv.summary.json` | Row counts, schema, text statuses, source checksums, and grouping metadata |

The two CSV files have been cleaned, joined, and assigned a unified
`model_election_id`. Each row represents one vote and, when available, its
associated comment.

## Main Columns

| Column | Meaning |
|---|---|
| `textid` | Unique ID for a vote/comment record from the SNAP data |
| `model_election_id` | Unified election ID after data integration |
| `election_id_source` | Indicates whether the election ID came from the graph or the seven-day grouping rule |
| `graph_election_id` | Election ID from the graph; may be empty when a direct graph match is unavailable |
| `timestamp` | Vote time in UTC |
| `timestamp_available` | Indicates whether the vote has a usable timestamp |
| `vote_order` | Position of the vote within its election |
| `voter` | User who cast the vote |
| `candidate` | Candidate requesting adminship |
| `stance` | Vote stance: `1` support, `0` neutral, `-1` oppose |
| `outcome` | Election outcome: `1` approved, `-1` rejected |
| `txt_clean` | Comment after removing vote labels, signatures, and wikitext |
| `text_status` | `ready`, `needs_review`, `empty`, or `symbols_only` |
| `text_flags` | Cleaning actions or warnings recorded during text preprocessing |
| `eligible_for_stance_model` | Indicates whether the row has usable clean text for stance modeling |
| `eligible_for_election_model` | Indicates whether the row has a timestamp, election ID, and outcome |

## Stance Dataset

Use `data/stance_model.csv`.

- Rows: 170,540.
- Input: `txt_clean`.
- Target: `stance`.
- Every row has `eligible_for_stance_model = True`.
- Every comment has `text_status = ready`.

Stance labels:

```text
 1 = Support
 0 = Neutral
-1 = Oppose
```

Recommended baseline:

```text
txt_clean -> TF-IDF -> Logistic Regression or Linear SVM -> stance
```

The primary metric is three-class macro-F1. Accuracy alone is insufficient
because the stance classes are imbalanced, particularly the Neutral class.

## Election Dataset

Use `data/election_model.csv`.

- Rows: 188,904.
- Every row has a timestamp, election ID, and outcome.
- Every row has `eligible_for_election_model = True`.
- Use `vote_order` to construct prefixes containing the first 5, 10, or 20
  votes.

To predict the election outcome:

1. Group rows by `model_election_id`.
2. Sort by `vote_order` or `timestamp`.
3. Keep only the prefix observed at the prediction time.
4. Build features from text, signed votes, or both.
5. Use `outcome` as the target.

The experiments compare text-only, vote-only, historical graph, and combined
models against a majority-class baseline. The vote-only model summarizes the
early tally using features such as signed support share, vote pace, and changes
in support.

## Chronological Train/Validation/Test Split

Do not use a random split. A realistic forecasting system can only use past
elections to predict future elections.

Task B uses the following split:

```text
Train:      2004-2007
Validation: 2008
Test:       2009-2012
```

Both tasks keep all votes and comments from the same election together. Task A
splits dated elections in chronological order, roughly 70/15/15 by election.
The primary metric for election-outcome prediction is two-class macro-F1.

## Leakage Prevention

- Never use `outcome` as an input feature.
- Task A removes leading `Support`, `Oppose`, and `Neutral` labels before
  classifying comments.
- Do not use votes occurring after a prediction point.
- Do not use the final election length to construct an early-window feature.
- Build graph features from voting history available before the target
  election starts.
- Fit TF-IDF and scalers on training data during model selection. The final
  refit can also use validation data.

## Election IDs

Election IDs were consolidated as follows:

1. When a vote matches the graph through `textid = record_id`, use the graph's
   `election_id`.
2. Propagate that graph ID to every vote in the same election, including neutral
   votes.
3. For elections without a graph match, use the inferred key:

```text
candidate + year + outcome + vote_start
```

`outcome` is used to distinguish historical inferred groups. During modeling,
it must be stored separately as the target and must never be used as an input
feature.

## Missing Values

Some fields may be empty without indicating a processing error:

- An empty `graph_election_id` means that the election did not match the graph
  directly.
- An empty `timestamp` means that the source data did not provide a valid time.
- An empty `txt_clean` means that no usable comment remained after
  preprocessing.
- An empty `text_flags` usually means that no warning or special cleaning action
  was recorded.

The task-specific files have already been filtered with the corresponding
`eligible_for_*` flag. Do not automatically remove every row containing a
missing value.

## Data Summary

`data/rfa_modeling.csv.summary.json` records:

- 198,275 rows before task-specific filtering.
- 4,120 unified elections.
- 170,540 rows for the stance model.
- 188,904 rows for the election model.
- Text-status counts.
- Source-file SHA-256 checksums.
- The election-ID construction rules.

## Completed Experiments

Run the CPU commands from the repository root with Python 3.12 and dependencies
installed via `python -m pip install -r requirements.txt`.

### Task A: Vote-level stance mining

The vote-level stance experiment uses `data/stance_model.csv` and predicts `oppose`, `neutral`, or
`support` from cleaned comment text (`txt_clean`) under a chronological election-grouped split.
The TF-IDF baselines use words and two-word phrases. Fine-tuned RoBERTa-base
uses the surrounding text to interpret those phrases.

RoBERTa-base achieves **0.833 three-class Macro-F1** (0.924 accuracy), improving by +0.093 Macro-F1
over TF-IDF + Linear SVM (0.740).

```sh
python -m votelens.stance
```

See [`docs/task_A_experiment.md`](docs/task_A_experiment.md) and
[`results/taskA/README.md`](results/taskA/README.md) for full metrics, confusion matrices, and GPU
reproduction commands.

### Task B: Early election-outcome prediction

The election-level early prediction experiment uses `data/election_model.csv` (2004–2007 train,
2008 validation, 2009–2012 test; 2003 graph warm-up) across both deployment-realistic fixed-vote
windows (`5`, `10`, `20 votes`) and retrospective percentage windows (`10%`, `25%`, `50%`, `75%`).
It compares scale-invariant vote baselines, temporal signed-network Link Analysis (monthly Signed
PageRank & HITS, candidate-as-voter history, reciprocal edges), a 2-layer inductive **Temporal
Signed R-GCN + Attention Readout**, **RoBERTa-base**, and calibrated **Multimodal Late Fusion**.

Link Analysis summarizes past voting relationships. The R-GCN also learns from
neighbors up to two hops away and uses attention to summarize the early voters.
Late fusion learns how to combine the text, graph, and vote/link predictions on
the validation set. Each fixed-vote cutoff uses the same test elections, all of
which reached at least 20 timestamped votes.

Highlights:

- **Multimodal Late Fusion (RoBERTa + Signed GNN + Vote/Link)** achieves **88.80%** Macro-F1 at
  `20 votes` (+3.04 over Vote statistics, $p = 0.0004$), **82.91%** at `10%` (+3.05, $p = 0.015$),
  and **88.60%** at `25%` (+1.81, $p = 0.028$).
- Without seeing any current vote signs, **Pure Signed GNN (2-hop R-GCN)** beats 1-hop Link
  Analysis across all 7/7 observation windows (up to **76.24%** Macro-F1).
- On **contested 5-vote elections** (mixed early votes), Vote statistics drops to **53.46%**,
  while **RoBERTa** reaches **71.44%** (+18.0 pts) and **Multimodal Fusion** reaches **64.50%**
  (+11.0 pts).

Run the CPU models first, then use an authenticated Modal CLI for the GNN and
RoBERTa runs. The final command combines their saved predictions.

```sh
python -m votelens.task_b
modal run votelens/outcome/modal_runner.py --mode gnn
modal run votelens/outcome/modal_runner.py --mode roberta
python -m votelens.outcome.evaluate_all
```

See [`docs/task_B.md`](docs/task_B.md) and [`results/taskB/README.md`](results/taskB/README.md) for
complete tables, statistical significance tests, borderline analysis, and figures.

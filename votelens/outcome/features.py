"""Build leakage-safe election prefixes, Link Analysis, and numerical features."""

from collections import defaultdict

import numpy as np
import pandas as pd

from .graph import (
    compute_monthly_link_snapshots,
    lookup_link_score,
    normalize_user,
    voter_covoting_jaccard,
)
from .protocol import Election, LABELS, Sample, split_for_year


PURE_GRAPH_FEATURE_NAMES = (
    # Candidate past as candidate (in-edges)
    "candidate_past_support",
    "candidate_past_oppose",
    "candidate_past_neutral",
    "candidate_past_total",
    "candidate_past_signed_support_share",
    "candidate_past_unique_voters",
    # Candidate past as voter (out-edges -- unlocks ~71% of candidates)
    "candidate_as_voter_past_total",
    "candidate_as_voter_past_support",
    "candidate_as_voter_past_signed_support_share",
    "candidate_as_voter_past_unique_candidates",
    # Candidate temporal Link Analysis (strictly edge_time < month_start <= election_start)
    "candidate_pos_pagerank",
    "candidate_neg_pagerank",
    "candidate_pos_authority",
    "candidate_pos_hub",
    # Observed early voters history & Link Analysis
    "observed_voter_past_total_mean",
    "observed_voter_past_total_median",
    "observed_voter_past_total_max",
    "observed_voter_past_signed_support_share_mean",
    "observed_voter_known_fraction",
    "observed_voter_pos_pagerank_mean",
    "observed_voter_pos_hub_mean",
    # Pairwise & Reciprocal history + Voter Co-voting structure
    "observed_pair_past_total_mean",
    "observed_pair_past_signed_support_share_mean",
    "observed_reciprocal_past_total_mean",
    "observed_reciprocal_past_signed_support_share_mean",
    "observed_voter_covoting_jaccard",
)
GRAPH_FEATURE_NAMES = PURE_GRAPH_FEATURE_NAMES

PRESTIGE_VOTE_FEATURE_NAMES = (
    "pagerank_weighted_support_share",
    "hub_weighted_support_share",
    "activity_weighted_support_share",
    "prestige_support_delta",
    "current_vote_historical_alignment",
    "current_vote_historical_alignment_coverage",
)

VOTE_FEATURE_NAMES = (
    "support_share_signed",
    "oppose_share_signed",
    "support_share_all",
    "oppose_share_all",
    "neutral_share_all",
    "unique_voter_share",
    "vote_rate_per_hour",
    "support_rate_per_hour",
    "oppose_rate_per_hour",
    "first_half_support_share",
    "second_half_support_share",
    "support_share_trend",
)


def safe_ratio(numerator, denominator, default=0.0):
    return float(numerator / denominator) if denominator else float(default)


def stance_statistics(values):
    support = int(values.get("support", 0))
    oppose = int(values.get("oppose", 0))
    neutral = int(values.get("neutral", 0))
    signed = support + oppose
    return {
        "support": support,
        "oppose": oppose,
        "neutral": neutral,
        "total": support + oppose + neutral,
        "support_share": safe_ratio(support, signed, 0.5),
        "signed": signed,
    }


def add_history_event(state, row):
    sign = int(row.stance)
    key = "support" if sign == 1 else "oppose" if sign == -1 else "neutral"
    candidate = row.candidate_norm
    state["candidates"][candidate][key] += 1
    voter = row.voter_norm
    if voter is None:
        return
    state["voters"][voter][key] += 1
    state["pairs"][(voter, candidate)][key] += 1
    cand_id = state["cand_to_id"].get(candidate)
    if cand_id is None:
        cand_id = len(state["cand_to_id"])
        state["cand_to_id"][candidate] = cand_id
    state["voter_candidates"][voter].add(cand_id)
    state["candidate_voters"][candidate].add(voter)


def _link_bundle(snapshot, user_to_idx, user):
    return {
        "pos_pr": lookup_link_score(snapshot, user_to_idx, user, "pos_pr"),
        "neg_pr": lookup_link_score(snapshot, user_to_idx, user, "neg_pr"),
        "pos_hub": lookup_link_score(snapshot, user_to_idx, user, "pos_hub"),
        "pos_auth": lookup_link_score(snapshot, user_to_idx, user, "pos_auth"),
        "neg_hub": lookup_link_score(snapshot, user_to_idx, user, "neg_hub"),
        "neg_auth": lookup_link_score(snapshot, user_to_idx, user, "neg_auth"),
    }


def snapshot_history(state, candidate, voters, first_voters, link_snapshot, user_to_idx):
    candidate_counts = stance_statistics(state["candidates"][candidate])
    candidate_as_voter = stance_statistics(state["voters"][candidate])
    candidate_link = _link_bundle(link_snapshot, user_to_idx, candidate)

    voter_snapshots = {}
    pair_snapshots = {}
    reciprocal_snapshots = {}
    for voter in voters:
        voter_snapshots[voter] = {
            **stance_statistics(state["voters"][voter]),
            **_link_bundle(link_snapshot, user_to_idx, voter),
        }
        pair_snapshots[voter] = stance_statistics(state["pairs"][(voter, candidate)])
        reciprocal_snapshots[voter] = stance_statistics(
            state["pairs"][(candidate, voter)]
        )

    voter_cand_sets = {
        voter: frozenset(state["voter_candidates"][voter])
        for voter in first_voters
        if state["voter_candidates"][voter]
    }
    return {
        "candidate": {
            **candidate_counts,
            "unique_voters": len(state["candidate_voters"][candidate]),
            "as_voter_total": candidate_as_voter["total"],
            "as_voter_support": candidate_as_voter["support"],
            "as_voter_support_share": candidate_as_voter["support_share"],
            "as_voter_unique_candidates": len(state["voter_candidates"][candidate]),
            **candidate_link,
        },
        "voters": voter_snapshots,
        "pairs": pair_snapshots,
        "reciprocals": reciprocal_snapshots,
        "voter_cand_sets": voter_cand_sets,
    }


def validate_data(frame):
    required = {
        "model_election_id",
        "timestamp",
        "vote_order",
        "voter",
        "candidate",
        "stance",
        "outcome",
        "txt_clean",
        "text_status",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    for column in ("stance", "outcome"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if not frame.stance.isin(LABELS + (0,)).all():
        raise ValueError("Invalid stance values")
    if not frame.outcome.isin(LABELS).all():
        raise ValueError("Invalid outcome values")
    timestamps = pd.to_datetime(frame.timestamp, errors="coerce", utc=True)
    if timestamps.isna().any():
        raise ValueError("election_model.csv contains rows with invalid timestamps")
    frame["timestamp"] = timestamps
    frame["candidate_norm"] = frame.candidate.map(normalize_user)
    frame["voter_norm"] = [
        None if pd.isna(value) else normalize_user(value)
        for value in frame.voter.tolist()
    ]


def build_elections(frame):
    frame = frame.copy()
    validate_data(frame)
    state = {
        "voters": defaultdict(lambda: defaultdict(int)),
        "candidates": defaultdict(lambda: defaultdict(int)),
        "pairs": defaultdict(lambda: defaultdict(int)),
        "voter_candidates": defaultdict(set),
        "candidate_voters": defaultdict(set),
        "cand_to_id": {},
    }
    ordered_events = list(
        frame.sort_values(["timestamp", "textid"]).itertuples(index=False)
    )
    event_position = 0

    groups = [
        (election_id, election.sort_values(["timestamp", "textid"]).copy())
        for election_id, election in frame.groupby(
            "model_election_id", sort=False, dropna=False
        )
    ]
    groups.sort(key=lambda item: (item[1].timestamp.iloc[0], str(item[0])))

    month_starts = [
        pd.Timestamp(year=rows.timestamp.iloc[0].year, month=rows.timestamp.iloc[0].month, day=1, tz="UTC")
        for _, rows in groups
    ]
    user_to_idx, link_snapshots = compute_monthly_link_snapshots(
        ordered_events, month_starts
    )

    elections = []
    for (election_id, rows), month_start in zip(groups, month_starts):
        start = rows.timestamp.iloc[0]
        while (
            event_position < len(ordered_events)
            and ordered_events[event_position].timestamp < start
        ):
            add_history_event(state, ordered_events[event_position])
            event_position += 1

        if rows.outcome.nunique() != 1:
            raise ValueError(f"Election {election_id} has inconsistent outcomes")
        if rows.candidate_norm.nunique() != 1:
            raise ValueError(f"Election {election_id} has inconsistent candidates")
        split = split_for_year(int(start.year))
        if split == "excluded":
            continue
        candidate = rows.candidate_norm.iloc[0]
        ordered_voters = [v for v in rows.voter_norm.tolist() if v is not None]
        voters = set(ordered_voters)
        first_voters = list(dict.fromkeys(ordered_voters))[:25]
        elections.append(
            Election(
                election_id=str(election_id),
                start=start,
                outcome=int(rows.outcome.iloc[0]),
                rows=rows,
                history=snapshot_history(
                    state,
                    candidate,
                    voters,
                    first_voters,
                    link_snapshots[month_start],
                    user_to_idx,
                ),
                split=split,
            )
        )
    return elections


def prefix_length(window, total_votes):
    if window.kind == "percentage":
        return max(1, int(window.value * total_votes))
    return int(window.value)


def vote_features(rows):
    stances = rows.stance.astype(int).to_numpy()
    support = int(np.count_nonzero(stances == 1))
    oppose = int(np.count_nonzero(stances == -1))
    neutral = int(np.count_nonzero(stances == 0))
    signed = support + oppose
    total = len(rows)
    elapsed = max(
        float((rows.timestamp.iloc[-1] - rows.timestamp.iloc[0]).total_seconds() / 3600),
        0.0,
    )
    midpoint = max(1, total // 2)
    first = stances[:midpoint]
    second = stances[midpoint:]
    first_support_share = safe_ratio(
        int(np.count_nonzero(first == 1)),
        int(np.count_nonzero((first == 1) | (first == -1))),
        0.5,
    )
    second_support_share = safe_ratio(
        int(np.count_nonzero(second == 1)),
        int(np.count_nonzero((second == 1) | (second == -1))),
        first_support_share,
    )
    support_share_signed = safe_ratio(support, signed, 0.5)
    return np.asarray(
        (
            support_share_signed,
            safe_ratio(oppose, signed, 0.5),
            safe_ratio(support, total),
            safe_ratio(oppose, total),
            safe_ratio(neutral, total),
            safe_ratio(rows.voter_norm.nunique(dropna=True), total),
            total / (elapsed + 1.0),
            support / (elapsed + 1.0),
            oppose / (elapsed + 1.0),
            first_support_share,
            second_support_share,
            second_support_share - first_support_share,
        ),
        dtype=np.float64,
    )


def pure_graph_features(rows, history):
    """Strictly historical network & Link Analysis features (no current vote signs)."""
    candidate = history["candidate"]
    voters_list = [v for v in rows.voter_norm.tolist() if v is not None]
    voter_values = [history["voters"][voter] for voter in voters_list]
    pair_values = [history["pairs"][voter] for voter in voters_list]
    recip_values = [history["reciprocals"][voter] for voter in voters_list]

    known_voters = [value for value in voter_values if value["total"] > 0]
    known_pairs = [value for value in pair_values if value["total"] > 0]
    known_recips = [value for value in recip_values if value["total"] > 0]

    voter_totals = [value["total"] for value in voter_values]
    voter_shares = [value["support_share"] for value in known_voters]
    voter_pos_pr = [value["pos_pr"] for value in voter_values]
    voter_pos_hub = [value["pos_hub"] for value in voter_values]

    pair_totals = [value["total"] for value in pair_values]
    pair_shares = [value["support_share"] for value in known_pairs]
    recip_totals = [value["total"] for value in recip_values]
    recip_shares = [value["support_share"] for value in known_recips]

    unique_prefix_voters = list(dict.fromkeys(voters_list))
    covoting_jaccard = voter_covoting_jaccard(
        history["voter_cand_sets"], unique_prefix_voters, max_voters=25
    )

    return np.asarray(
        (
            candidate["support"],
            candidate["oppose"],
            candidate["neutral"],
            candidate["total"],
            candidate["support_share"],
            candidate["unique_voters"],
            candidate["as_voter_total"],
            candidate["as_voter_support"],
            candidate["as_voter_support_share"],
            candidate["as_voter_unique_candidates"],
            candidate["pos_pr"],
            candidate["neg_pr"],
            candidate["pos_auth"],
            candidate["pos_hub"],
            float(np.mean(voter_totals)) if voter_totals else 0.0,
            float(np.median(voter_totals)) if voter_totals else 0.0,
            float(np.max(voter_totals)) if voter_totals else 0.0,
            float(np.mean(voter_shares)) if voter_shares else 0.5,
            safe_ratio(len(known_voters), len(voter_values)),
            float(np.mean(voter_pos_pr)) if voter_pos_pr else 0.0,
            float(np.mean(voter_pos_hub)) if voter_pos_hub else 0.0,
            float(np.mean(pair_totals)) if pair_totals else 0.0,
            float(np.mean(pair_shares)) if pair_shares else 0.5,
            float(np.mean(recip_totals)) if recip_totals else 0.0,
            float(np.mean(recip_shares)) if recip_shares else 0.5,
            covoting_jaccard,
        ),
        dtype=np.float64,
    )


def prestige_vote_features(rows, history, raw_support_share_signed):
    """Interaction between current early vote signs and historical voter prestige."""
    pr_sup = pr_tot = 0.0
    hub_sup = hub_tot = 0.0
    act_sup = act_tot = 0.0
    aligned = []

    for row in rows.itertuples(index=False):
        stance = int(row.stance)
        voter = row.voter_norm
        if stance == 0 or voter is None:
            continue
        prior = history["voters"].get(voter)
        if prior is None:
            continue
        is_sup = 1.0 if stance == 1 else 0.0

        w_pr = 0.5 + float(prior["pos_pr"])
        pr_tot += w_pr
        pr_sup += w_pr * is_sup

        w_hub = 0.5 + float(prior["pos_hub"])
        hub_tot += w_hub
        hub_sup += w_hub * is_sup

        w_act = float(np.log1p(prior["total"])) + 0.5
        act_tot += w_act
        act_sup += w_act * is_sup

        if prior["signed"] > 0:
            prior_sign = 1 if prior["support_share"] >= 0.5 else -1
            aligned.append(float(stance == prior_sign))

    pr_share = safe_ratio(pr_sup, pr_tot, raw_support_share_signed)
    hub_share = safe_ratio(hub_sup, hub_tot, raw_support_share_signed)
    act_share = safe_ratio(act_sup, act_tot, raw_support_share_signed)

    return np.asarray(
        (
            pr_share,
            hub_share,
            act_share,
            pr_share - raw_support_share_signed,
            float(np.mean(aligned)) if aligned else 0.5,
            safe_ratio(len(aligned), len(rows)),
        ),
        dtype=np.float64,
    )


def build_samples(elections, windows):
    samples = []
    for window in windows:
        minimum = 10 if window.kind == "percentage" else 20
        for election in elections:
            total = len(election.rows)
            if total < minimum:
                continue
            count = prefix_length(window, total)
            prefix = election.rows.iloc[:count]
            text_rows = prefix.loc[
                prefix.text_status.eq("ready") & prefix.txt_clean.notna()
            ]
            text = " ".join(
                str(value).strip() for value in text_rows.txt_clean if str(value).strip()
            )
            v_feat = vote_features(prefix)
            g_feat = pure_graph_features(prefix, election.history)
            pv_feat = prestige_vote_features(prefix, election.history, float(v_feat[0]))
            samples.append(
                Sample(
                    window=window.label,
                    election_id=election.election_id,
                    split=election.split,
                    outcome=election.outcome,
                    start=election.start,
                    total_votes=total,
                    observed_votes=count,
                    text=text,
                    vote_features=v_feat,
                    graph_features=g_feat,
                    prestige_vote_features=pv_feat,
                )
            )
    return samples

"""Inductive Temporal Signed R-GCN + Vectorized Attention Readout for Task B."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

from .features import prefix_length, safe_ratio, validate_data
from .graph import _build_csr, _hits, _pagerank
from .protocol import LABELS, protocol_windows, split_for_year


def _quarter_start(ts: pd.Timestamp) -> pd.Timestamp:
    q_month = ((ts.month - 1) // 3) * 3 + 1
    return pd.Timestamp(year=ts.year, month=q_month, day=1, tz="UTC")


def _row_normalized_coo(edge_counts: dict[tuple[int, int], int], n_nodes: int):
    """Build row-normalized sparse COO indices & log1p-weighted values."""
    if not edge_counts or n_nodes == 0:
        return (
            np.zeros((2, 0), dtype=np.int64),
            np.zeros(0, dtype=np.float32),
        )
    rows = np.fromiter((u for u, _ in edge_counts), dtype=np.int64, count=len(edge_counts))
    cols = np.fromiter((v for _, v in edge_counts), dtype=np.int64, count=len(edge_counts))
    raw_w = np.log1p(np.fromiter(edge_counts.values(), dtype=np.float32, count=len(edge_counts)))
    deg = np.zeros(n_nodes, dtype=np.float32)
    np.add.at(deg, rows, raw_w)
    norm_w = raw_w / np.maximum(deg[rows], 1e-6)
    indices = np.vstack([rows, cols])
    return indices, norm_w


def build_temporal_gnn_dataset(data_path: Path):
    """Build strictly leakage-free quarterly signed graphs & election records.

    For every election starting in quarter Q, the historical signed graph G_{<Q}
    contains ONLY edges with timestamp < quarter_start(Q) <= election_start.
    Pair/reciprocal edge features use strictly edge_timestamp < election_start.
    """
    frame = pd.read_csv(
        data_path,
        usecols=[
            "textid",
            "model_election_id",
            "timestamp",
            "vote_order",
            "voter",
            "candidate",
            "stance",
            "outcome",
            "txt_clean",
            "text_status",
        ],
    )
    validate_data(frame)

    all_users = sorted(
        set(frame["candidate_norm"].tolist())
        | {v for v in frame["voter_norm"].tolist() if v is not None}
    )
    user_to_idx = {u: i for i, u in enumerate(all_users)}
    n_nodes = len(all_users)

    ordered_events = list(
        frame.sort_values(["timestamp", "textid"]).itertuples(index=False)
    )
    groups = [
        (election_id, election.sort_values(["timestamp", "textid"]).copy())
        for election_id, election in frame.groupby(
            "model_election_id", sort=False, dropna=False
        )
    ]
    groups.sort(key=lambda item: (item[1].timestamp.iloc[0], str(item[0])))

    quarter_starts = sorted({_quarter_start(rows.timestamp.iloc[0]) for _, rows in groups})

    # 1. Build strictly-past quarterly graph snapshots (edge_time < q_start)
    q_event_pos = 0
    pos_out = defaultdict(int)
    pos_in = defaultdict(int)
    neg_out = defaultdict(int)
    neg_in = defaultdict(int)
    node_stats = np.zeros((n_nodes, 6), dtype=np.float32)

    quarterly_graphs = {}
    for q_start in quarter_starts:
        while (
            q_event_pos < len(ordered_events)
            and ordered_events[q_event_pos].timestamp < q_start
        ):
            ev = ordered_events[q_event_pos]
            q_event_pos += 1
            c_id = user_to_idx[ev.candidate_norm]
            sign = int(ev.stance)
            if sign == 1:
                node_stats[c_id, 3] += 1.0
            elif sign == -1:
                node_stats[c_id, 4] += 1.0
            else:
                node_stats[c_id, 5] += 1.0

            if ev.voter_norm is None:
                continue
            v_id = user_to_idx[ev.voter_norm]
            if sign == 1:
                node_stats[v_id, 0] += 1.0
                pos_out[(v_id, c_id)] += 1
                pos_in[(c_id, v_id)] += 1
            elif sign == -1:
                node_stats[v_id, 1] += 1.0
                neg_out[(v_id, c_id)] += 1
                neg_in[(c_id, v_id)] += 1
            else:
                node_stats[v_id, 2] += 1.0

        pos_csr = _build_csr(pos_out, n_nodes)
        neg_csr = _build_csr(neg_out, n_nodes)
        pos_pr = _pagerank(pos_csr).astype(np.float32)
        neg_pr = _pagerank(neg_csr).astype(np.float32)
        pos_hub, pos_auth = _hits(pos_csr)
        pos_hub = pos_hub.astype(np.float32)
        pos_auth = pos_auth.astype(np.float32)

        out_signed = node_stats[:, 0] + node_stats[:, 1]
        in_signed = node_stats[:, 3] + node_stats[:, 4]
        out_tot = out_signed + node_stats[:, 2]
        in_tot = in_signed + node_stats[:, 5]

        out_share = np.where(out_signed > 0, node_stats[:, 0] / np.maximum(out_signed, 1.0), 0.5)
        in_share = np.where(in_signed > 0, node_stats[:, 3] / np.maximum(in_signed, 1.0), 0.5)

        x_q = np.column_stack(
            [
                np.log1p(node_stats[:, 0]),
                np.log1p(node_stats[:, 1]),
                np.log1p(node_stats[:, 2]),
                out_share.astype(np.float32),
                (out_tot > 0).astype(np.float32),
                np.log1p(node_stats[:, 3]),
                np.log1p(node_stats[:, 4]),
                np.log1p(node_stats[:, 5]),
                in_share.astype(np.float32),
                (in_tot > 0).astype(np.float32),
                np.log1p(np.maximum(pos_pr, 0.0)),
                np.log1p(np.maximum(neg_pr, 0.0)),
                np.log1p(np.maximum(pos_hub, 0.0)),
                np.log1p(np.maximum(pos_auth, 0.0)),
            ]
        ).astype(np.float32)

        quarterly_graphs[q_start] = {
            "x": x_q,
            "pos_out": _row_normalized_coo(pos_out, n_nodes),
            "pos_in": _row_normalized_coo(pos_in, n_nodes),
            "neg_out": _row_normalized_coo(neg_out, n_nodes),
            "neg_in": _row_normalized_coo(neg_in, n_nodes),
        }

    # 2. Build election records with exact pre-election pair/reciprocal histories
    pair_sup = defaultdict(int)
    pair_opp = defaultdict(int)
    ev_pos = 0
    elections = []
    for election_id, rows in groups:
        start = rows.timestamp.iloc[0]
        while ev_pos < len(ordered_events) and ordered_events[ev_pos].timestamp < start:
            ev = ordered_events[ev_pos]
            ev_pos += 1
            if ev.voter_norm is None:
                continue
            sign = int(ev.stance)
            if sign == 1:
                pair_sup[(ev.voter_norm, ev.candidate_norm)] += 1
            elif sign == -1:
                pair_opp[(ev.voter_norm, ev.candidate_norm)] += 1

        split = split_for_year(int(start.year))
        if split == "excluded":
            continue

        cand_norm = rows.candidate_norm.iloc[0]
        cand_id = user_to_idx[cand_norm]
        q_start = _quarter_start(start)

        voter_ids = []
        stances = []
        edge_feats = []
        for row in rows.itertuples(index=False):
            if row.voter_norm is None:
                continue
            v_norm = row.voter_norm
            voter_ids.append(user_to_idx[v_norm])
            stances.append(int(row.stance))
            ps = pair_sup[(v_norm, cand_norm)]
            po = pair_opp[(v_norm, cand_norm)]
            rs = pair_sup[(cand_norm, v_norm)]
            ro = pair_opp[(cand_norm, v_norm)]
            edge_feats.append(
                (np.log1p(ps), np.log1p(po), np.log1p(rs), np.log1p(ro))
            )
        if not voter_ids:
            continue

        elections.append(
            {
                "election_id": str(election_id),
                "start": start,
                "quarter": q_start,
                "split": split,
                "outcome": int(rows.outcome.iloc[0]),
                "total_votes": len(rows),
                "cand_id": cand_id,
                "voter_ids": np.asarray(voter_ids, dtype=np.int64),
                "stances": np.asarray(stances, dtype=np.int64),
                "edge_feats": np.asarray(edge_feats, dtype=np.float32),
            }
        )

    return n_nodes, quarterly_graphs, elections


def _build_model_classes():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SignedRGCNLayer(nn.Module):
        """Relational signed message passing separating +1/-1 and in/out directions."""

        def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.25):
            super().__init__()
            self.w_self = nn.Linear(in_dim, out_dim)
            self.w_pos_out = nn.Linear(in_dim, out_dim, bias=False)
            self.w_pos_in = nn.Linear(in_dim, out_dim, bias=False)
            self.w_neg_out = nn.Linear(in_dim, out_dim, bias=False)
            self.w_neg_in = nn.Linear(in_dim, out_dim, bias=False)
            self.skip = nn.Linear(in_dim, out_dim, bias=False) if in_dim != out_dim else nn.Identity()
            self.norm = nn.LayerNorm(out_dim)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x, adjs):
            h = self.w_self(x)
            if adjs["pos_out"]._nnz() > 0:
                h = h + self.w_pos_out(torch.sparse.mm(adjs["pos_out"], x))
            if adjs["pos_in"]._nnz() > 0:
                h = h + self.w_pos_in(torch.sparse.mm(adjs["pos_in"], x))
            if adjs["neg_out"]._nnz() > 0:
                h = h + self.w_neg_out(torch.sparse.mm(adjs["neg_out"], x))
            if adjs["neg_in"]._nnz() > 0:
                h = h + self.w_neg_in(torch.sparse.mm(adjs["neg_in"], x))
            h = F.gelu(h)
            h = self.dropout(h)
            return self.norm(h + self.skip(x))

    class SignedElectionGNN(nn.Module):
        """2-layer Signed R-GCN + Fully Vectorized Attention Readout."""

        def __init__(
            self,
            in_dim: int,
            hidden_dim: int = 64,
            dropout: float = 0.25,
            use_current_stance: bool = True,
        ):
            super().__init__()
            self.use_current_stance = use_current_stance
            self.gnn1 = SignedRGCNLayer(in_dim, hidden_dim, dropout=dropout)
            self.gnn2 = SignedRGCNLayer(hidden_dim, hidden_dim, dropout=dropout)

            vote_in_dim = hidden_dim * 3 + 4 + (3 if use_current_stance else 0)
            self.vote_mlp = nn.Sequential(
                nn.Linear(vote_in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.attn_score = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.Tanh(),
                nn.Linear(hidden_dim // 2, 1),
            )
            extra_summary = 4 if use_current_stance else 0
            head_in_dim = hidden_dim * 3 + extra_summary
            self.classifier = nn.Sequential(
                nn.Linear(head_in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

        def encode_graph(self, x, adjs):
            h = self.gnn1(x, adjs)
            h = self.gnn2(h, adjs)
            return h

        def predict_quarter_batch(self, h_nodes, q_batch):
            """Vectorized attention pooling across all elections in a quarter (zero Python loops)."""
            device = h_nodes.device
            dtype = h_nodes.dtype
            b_size = q_batch["num_elections"]
            hidden_dim = h_nodes.shape[1]

            elec_idx = q_batch["flat_elec_idx"]
            h_v = h_nodes[q_batch["flat_voter_ids"]]  # [M, D]
            h_c = h_nodes[q_batch["flat_cand_ids"]]  # [M, D]

            parts = [h_v, h_c, h_v * h_c, q_batch["flat_edge_feats"]]
            if self.use_current_stance:
                parts.append(q_batch["flat_stance_onehot"])
            vote_repr = self.vote_mlp(torch.cat(parts, dim=-1))  # [M, D]

            # Numerically stable segmented softmax per election
            raw_a = self.attn_score(vote_repr).squeeze(-1)  # [M]
            raw_a = raw_a.clamp(-20.0, 20.0)
            exp_a = torch.exp(raw_a)
            sum_exp = torch.zeros(b_size, device=device, dtype=dtype).index_add(0, elec_idx, exp_a)
            attn_w = exp_a / sum_exp[elec_idx].clamp_min(1e-8)  # [M]

            # Pooled election embeddings
            z_attn = torch.zeros((b_size, hidden_dim), device=device, dtype=dtype).index_add(
                0, elec_idx, vote_repr * attn_w.unsqueeze(-1)
            )
            z_mean = (
                torch.zeros((b_size, hidden_dim), device=device, dtype=dtype).index_add(
                    0, elec_idx, vote_repr
                )
                / q_batch["elec_counts"].unsqueeze(-1)
            )
            h_cand_e = h_nodes[q_batch["elec_cand_ids"]]

            head_parts = [z_attn, z_mean, h_cand_e]
            if self.use_current_stance:
                s_val = q_batch["flat_stance_float"]
                signed_w = attn_w * (s_val != 0).float()
                sup_num = torch.zeros(b_size, device=device, dtype=dtype).index_add(
                    0, elec_idx, signed_w * (s_val == 1).float()
                )
                sup_den = torch.zeros(b_size, device=device, dtype=dtype).index_add(
                    0, elec_idx, signed_w
                )
                attn_sup = torch.where(
                    sup_den > 1e-6,
                    sup_num / sup_den.clamp_min(1e-6),
                    torch.full_like(sup_den, 0.5),
                )
                head_parts.extend([attn_sup.unsqueeze(-1), q_batch["elec_summaries"]])

            return self.classifier(torch.cat(head_parts, dim=-1)).squeeze(-1)

    return SignedElectionGNN


def _prepare_torch_graphs(quarterly_graphs, n_nodes, train_quarters, device):
    import torch

    train_x = np.concatenate(
        [quarterly_graphs[q]["x"] for q in train_quarters], axis=0
    )
    active = np.any(train_x != 0, axis=1)
    ref = train_x[active] if np.any(active) else train_x
    mean = ref.mean(axis=0, keepdims=True)
    std = np.where(ref.std(axis=0, keepdims=True) < 1e-6, 1.0, ref.std(axis=0, keepdims=True))

    torch_graphs = {}
    for q, data in quarterly_graphs.items():
        x_norm = ((data["x"] - mean) / std).astype(np.float32)
        adjs = {}
        for rel in ("pos_out", "pos_in", "neg_out", "neg_in"):
            idx, vals = data[rel]
            t_idx = torch.from_numpy(idx).to(device)
            t_vals = torch.from_numpy(vals).to(device)
            adjs[rel] = torch.sparse_coo_tensor(
                t_idx, t_vals, size=(n_nodes, n_nodes), device=device
            ).coalesce()
        torch_graphs[q] = {
            "x": torch.from_numpy(x_norm).to(device),
            "adjs": adjs,
        }
    return torch_graphs


def _pack_quarter_batches(items, device):
    """Pre-pack elections per quarter into flat contiguous GPU tensors."""
    import torch

    by_q = defaultdict(list)
    for item in items:
        by_q[item["quarter"]].append(item)

    packed = {}
    for q, q_items in by_q.items():
        flat_v = []
        flat_c = []
        flat_e = []
        flat_ef = []
        flat_oh = []
        flat_sf = []
        e_cands = []
        e_counts = []
        e_sums = []
        e_labels = []
        e_ids = []

        for e_i, item in enumerate(q_items):
            k = len(item["voter_ids"])
            flat_v.append(item["voter_ids"])
            flat_c.append(np.full(k, item["cand_id"], dtype=np.int64))
            flat_e.append(np.full(k, e_i, dtype=np.int64))
            flat_ef.append(item["edge_feats"])
            flat_oh.append(item["stance_onehot"])
            flat_sf.append(item["stance_float"])
            e_cands.append(item["cand_id"])
            e_counts.append(float(k))
            e_sums.append(item["summary"])
            e_labels.append(item["label"])
            e_ids.append(item["election_id"])

        packed[q] = {
            "num_elections": len(q_items),
            "election_ids": e_ids,
            "flat_voter_ids": torch.from_numpy(np.concatenate(flat_v)).to(device),
            "flat_cand_ids": torch.from_numpy(np.concatenate(flat_c)).to(device),
            "flat_elec_idx": torch.from_numpy(np.concatenate(flat_e)).to(device),
            "flat_edge_feats": torch.from_numpy(np.vstack(flat_ef)).to(device),
            "flat_stance_onehot": torch.from_numpy(np.vstack(flat_oh)).to(device),
            "flat_stance_float": torch.from_numpy(np.concatenate(flat_sf)).to(device),
            "elec_cand_ids": torch.tensor(e_cands, dtype=torch.long, device=device),
            "elec_counts": torch.tensor(e_counts, dtype=torch.float32, device=device),
            "elec_summaries": torch.tensor(np.vstack(e_sums), dtype=torch.float32, device=device),
            "labels": torch.tensor(e_labels, dtype=torch.float32, device=device),
        }
    return packed


def _prepare_window_items(elections, window):
    minimum = 10 if window.kind == "percentage" else 20
    by_split = {"train": [], "validation": [], "test": []}
    for el in elections:
        if el["total_votes"] < minimum:
            continue
        k = min(prefix_length(window, el["total_votes"]), len(el["voter_ids"]))
        v_ids = el["voter_ids"][:k]
        st = el["stances"][:k]
        ef = el["edge_feats"][:k]

        onehot = np.zeros((k, 3), dtype=np.float32)
        onehot[st == -1, 0] = 1.0
        onehot[st == 0, 1] = 1.0
        onehot[st == 1, 2] = 1.0

        sup = float(np.count_nonzero(st == 1))
        opp = float(np.count_nonzero(st == -1))
        signed = sup + opp
        sup_signed = safe_ratio(sup, signed, 0.5)
        sup_all = safe_ratio(sup, k, 0.0)
        opp_all = safe_ratio(opp, k, 0.0)

        by_split[el["split"]].append(
            {
                "election_id": el["election_id"],
                "start": el["start"],
                "quarter": el["quarter"],
                "total_votes": el["total_votes"],
                "observed_votes": k,
                "outcome": el["outcome"],
                "label": 1.0 if el["outcome"] == 1 else 0.0,
                "cand_id": el["cand_id"],
                "voter_ids": v_ids,
                "stance_onehot": onehot,
                "stance_float": st.astype(np.float32),
                "edge_feats": ef,
                "summary": np.asarray([sup_signed, sup_all, opp_all], dtype=np.float32),
            }
        )
    return by_split


def _eval_gnn(model, torch_graphs, packed_eval, items):
    import torch

    model.eval()
    probs_map = {}
    with torch.no_grad():
        for q, q_batch in packed_eval.items():
            g = torch_graphs[q]
            h = model.encode_graph(g["x"], g["adjs"])
            logits = model.predict_quarter_batch(h, q_batch)
            probs = torch.sigmoid(logits).cpu().numpy()
            for eid, p in zip(q_batch["election_ids"], probs):
                probs_map[eid] = float(p)
    probs_arr = np.asarray([probs_map[item["election_id"]] for item in items], dtype=np.float64)
    labels_arr = np.asarray([item["outcome"] for item in items], dtype=int)
    preds_arr = np.where(probs_arr >= 0.5, 1, -1)
    score = float(f1_score(labels_arr, preds_arr, labels=LABELS, average="macro", zero_division=0))
    return score, probs_arr, preds_arr


def _fit_single_gnn(
    model_cls,
    in_dim,
    torch_graphs,
    packed_train,
    packed_val,
    train_items,
    val_items,
    hidden_dim,
    dropout,
    lr,
    weight_decay,
    epochs,
    seed,
    use_current_stance,
    select_best=True,
):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    device = next(iter(torch_graphs.values()))["x"].device
    model = model_cls(
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
        use_current_stance=use_current_stance,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    pos_count = sum(1 for item in train_items if item["outcome"] == 1)
    neg_count = len(train_items) - pos_count
    pos_weight = torch.tensor([neg_count / max(pos_count, 1)], dtype=torch.float32, device=device)

    train_quarters = sorted(packed_train.keys())
    best_f1 = -np.inf
    best_epoch = epochs
    best_val_probs = None
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_quarters))
        for idx in order:
            q = train_quarters[int(idx)]
            q_batch = packed_train[q]
            g = torch_graphs[q]
            optimizer.zero_grad(set_to_none=True)
            h = model.encode_graph(g["x"], g["adjs"])
            logits = model.predict_quarter_batch(h, q_batch)
            loss = F.binary_cross_entropy_with_logits(
                logits, q_batch["labels"], pos_weight=pos_weight
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        if select_best and packed_val is not None:
            val_f1, val_probs, _ = _eval_gnn(model, torch_graphs, packed_val, val_items)
            if val_f1 > best_f1:
                best_f1 = val_f1
                best_epoch = epoch
                best_val_probs = val_probs
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if select_best and best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, best_f1, best_epoch, best_val_probs


def _bootstrap_f1(actual, pred, iterations, seed):
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(iterations):
        idx = rng.integers(0, len(actual), size=len(actual))
        scores.append(
            f1_score(actual[idx], pred[idx], labels=LABELS, average="macro", zero_division=0)
        )
    low, high = np.quantile(scores, [0.025, 0.975])
    return float(low), float(high)


def run_signed_gnn_window(
    data_path: Path,
    window_label: str,
    model_name: str = "signed_gnn",
    use_current_stance: bool = True,
    hidden_dim: int = 64,
    dropout: float = 0.25,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    epochs: int = 40,
    seeds: tuple[int, ...] = (7, 17, 27),
    bootstrap: int = 500,
    preloaded=None,
):
    """Train ensemble of inductive Temporal Signed R-GCN models for one window."""
    import torch

    if preloaded is None:
        n_nodes, quarterly_graphs, elections = build_temporal_gnn_dataset(data_path)
    else:
        n_nodes, quarterly_graphs, elections = preloaded

    all_windows = {w.label: w for w in protocol_windows("all")}
    window = all_windows[window_label]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    by_split = _prepare_window_items(elections, window)
    train_items = by_split["train"]
    val_items = by_split["validation"]
    test_items = by_split["test"]

    packed_train = _pack_quarter_batches(train_items, device)
    packed_val = _pack_quarter_batches(val_items, device)
    packed_fit = _pack_quarter_batches(train_items + val_items, device)
    packed_test = _pack_quarter_batches(test_items, device)

    train_quarters = sorted(packed_train.keys())
    fit_quarters = sorted(packed_fit.keys())
    in_dim = next(iter(quarterly_graphs.values()))["x"].shape[1]
    model_cls = _build_model_classes()

    # Phase 1: Train on Train (2004-2007), select best epoch & collect val probs
    torch_graphs_tr = _prepare_torch_graphs(quarterly_graphs, n_nodes, train_quarters, device)
    val_prob_list = []
    best_epochs = []
    for s in seeds:
        _, _, best_ep, val_probs = _fit_single_gnn(
            model_cls,
            in_dim,
            torch_graphs_tr,
            packed_train,
            packed_val,
            train_items,
            val_items,
            hidden_dim,
            dropout,
            lr,
            weight_decay,
            epochs,
            s,
            use_current_stance=use_current_stance,
            select_best=True,
        )
        val_prob_list.append(val_probs)
        best_epochs.append(best_ep)

    val_probs_ens = np.mean(val_prob_list, axis=0)
    val_actual = np.asarray([item["outcome"] for item in val_items], dtype=int)
    val_pred_ens = np.where(val_probs_ens >= 0.5, 1, -1)
    val_macro_f1 = float(
        f1_score(val_actual, val_pred_ens, labels=LABELS, average="macro", zero_division=0)
    )
    selected_epoch = int(round(float(np.median(best_epochs))))

    # Phase 2: Refit on Train + Validation (2004-2008), predict Test (2009-2012)
    torch_graphs_fit = _prepare_torch_graphs(quarterly_graphs, n_nodes, fit_quarters, device)
    test_prob_list = []
    for s in seeds:
        final_model, _, _, _ = _fit_single_gnn(
            model_cls,
            in_dim,
            torch_graphs_fit,
            packed_fit,
            None,
            train_items + val_items,
            None,
            hidden_dim,
            dropout,
            lr,
            weight_decay,
            max(selected_epoch, 5),
            s + 100,
            use_current_stance=use_current_stance,
            select_best=False,
        )
        _, test_probs, _ = _eval_gnn(final_model, torch_graphs_fit, packed_test, test_items)
        test_prob_list.append(test_probs)

    test_probs_ens = np.mean(test_prob_list, axis=0)
    test_actual = np.asarray([item["outcome"] for item in test_items], dtype=int)
    test_pred_ens = np.where(test_probs_ens >= 0.5, 1, -1)
    macro_f1 = float(
        f1_score(test_actual, test_pred_ens, labels=LABELS, average="macro", zero_division=0)
    )
    precision, recall, class_f1, _ = precision_recall_fscore_support(
        test_actual, test_pred_ens, labels=LABELS, zero_division=0
    )
    low, high = _bootstrap_f1(test_actual, test_pred_ens, bootstrap, seeds[0])

    row = {
        "window": window.label,
        "model": model_name,
        "macro_f1": macro_f1,
        "macro_f1_low": low,
        "macro_f1_high": high,
        "test_elections": len(test_actual),
        "rejected_test": int(np.count_nonzero(test_actual == -1)),
        "approved_test": int(np.count_nonzero(test_actual == 1)),
        "rejected_precision": float(precision[0]),
        "rejected_recall": float(recall[0]),
        "rejected_f1": float(class_f1[0]),
        "approved_precision": float(precision[1]),
        "approved_recall": float(recall[1]),
        "approved_f1": float(class_f1[1]),
        "train_elections": len(train_items),
        "validation_elections": len(val_items),
        "validation_macro_f1": val_macro_f1,
        "selected_epoch": selected_epoch,
        "protocol": window.kind,
    }
    test_preds = pd.DataFrame(
        [
            {
                "window": window.label,
                "model": model_name,
                "election_id": item["election_id"],
                "start": item["start"],
                "total_votes": item["total_votes"],
                "observed_votes": item["observed_votes"],
                "outcome": item["outcome"],
                "prediction": int(pred),
                "prob_approved": float(prob),
            }
            for item, pred, prob in zip(test_items, test_pred_ens, test_probs_ens)
        ]
    )
    val_preds = pd.DataFrame(
        [
            {
                "window": window.label,
                "model": model_name,
                "election_id": item["election_id"],
                "start": item["start"],
                "total_votes": item["total_votes"],
                "observed_votes": item["observed_votes"],
                "outcome": item["outcome"],
                "prediction": int(pred),
                "prob_approved": float(prob),
            }
            for item, pred, prob in zip(val_items, val_pred_ens, val_probs_ens)
        ]
    )
    print(
        json.dumps(
            {
                "window": window.label,
                "model": model_name,
                "val_macro_f1": round(val_macro_f1 * 100, 2),
                "test_macro_f1": round(macro_f1 * 100, 2),
                "selected_epoch": selected_epoch,
            }
        ),
        flush=True,
    )
    return row, test_preds, val_preds

"""Leakage-safe temporal signed-graph Link Analysis (Signed PageRank & HITS)."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix


def normalize_user(name) -> str:
    """Normalize Wikipedia usernames (case-insensitive, underscore -> space)."""
    return " ".join(str(name).strip().replace("_", " ").split()).casefold()


def _build_csr(edge_counts: dict[tuple[int, int], int], n_nodes: int) -> csr_matrix:
    if not edge_counts or n_nodes == 0:
        return csr_matrix((n_nodes, n_nodes), dtype=np.float64)
    rows = np.fromiter((u for u, _ in edge_counts), dtype=np.int32, count=len(edge_counts))
    cols = np.fromiter((v for _, v in edge_counts), dtype=np.int32, count=len(edge_counts))
    data = np.fromiter(edge_counts.values(), dtype=np.float64, count=len(edge_counts))
    return csr_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes), dtype=np.float64)


def _pagerank(adj: csr_matrix, damping: float = 0.85, max_iter: int = 30) -> np.ndarray:
    """Directed weighted PageRank scaled by N so the average node score is 1.0."""
    n = adj.shape[0]
    if n == 0 or adj.nnz == 0:
        return np.zeros(n, dtype=np.float64)
    out_sum = np.asarray(adj.sum(axis=1)).ravel()
    dangling = out_sum == 0.0
    inv_out = np.zeros(n, dtype=np.float64)
    inv_out[~dangling] = 1.0 / out_sum[~dangling]
    # Transition matrix transpose: column-stochastic for non-dangling nodes
    trans_t = adj.T.tocsr()
    rank = np.full(n, 1.0 / n, dtype=np.float64)
    teleport = (1.0 - damping) / n
    for _ in range(max_iter):
        dangling_mass = damping * rank[dangling].sum() / n
        next_rank = damping * (trans_t @ (rank * inv_out)) + dangling_mass + teleport
        if np.abs(next_rank - rank).sum() < 1e-6:
            rank = next_rank
            break
        rank = next_rank
    return rank * n


def _hits(adj: csr_matrix, max_iter: int = 25) -> tuple[np.ndarray, np.ndarray]:
    """HITS Hub & Authority scores scaled by sqrt(N) so RMS score is ~1.0."""
    n = adj.shape[0]
    if n == 0 or adj.nnz == 0:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
    adj_t = adj.T.tocsr()
    hub = np.full(n, 1.0 / np.sqrt(n), dtype=np.float64)
    auth = np.full(n, 1.0 / np.sqrt(n), dtype=np.float64)
    for _ in range(max_iter):
        next_auth = adj_t @ hub
        auth_norm = np.linalg.norm(next_auth)
        if auth_norm == 0.0:
            return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
        next_auth /= auth_norm
        next_hub = adj @ next_auth
        hub_norm = np.linalg.norm(next_hub)
        if hub_norm == 0.0:
            return np.zeros(n, dtype=np.float64), next_auth * np.sqrt(n)
        next_hub /= hub_norm
        if np.linalg.norm(next_hub - hub) + np.linalg.norm(next_auth - auth) < 1e-5:
            hub, auth = next_hub, next_auth
            break
        hub, auth = next_hub, next_auth
    scale = np.sqrt(n)
    return hub * scale, auth * scale


def compute_monthly_link_snapshots(ordered_events, month_starts):
    """Compute strictly-past monthly Link Analysis snapshots (edge_time < month_start).

    Returns:
        user_to_idx: dict[str, int]
        snapshots: dict[pd.Timestamp, dict[str, np.ndarray]]
    """
    user_to_idx: dict[str, int] = {}
    pos_counts: dict[tuple[int, int], int] = defaultdict(int)
    neg_counts: dict[tuple[int, int], int] = defaultdict(int)

    def get_id(user: str) -> int:
        idx = user_to_idx.get(user)
        if idx is None:
            idx = len(user_to_idx)
            user_to_idx[user] = idx
        return idx

    event_pos = 0
    total_events = len(ordered_events)
    snapshots = {}
    for month_start in sorted(set(month_starts)):
        while event_pos < total_events and ordered_events[event_pos].timestamp < month_start:
            ev = ordered_events[event_pos]
            event_pos += 1
            if ev.voter_norm is None:
                continue
            sign = int(ev.stance)
            if sign == 0:
                continue
            u = get_id(ev.voter_norm)
            v = get_id(ev.candidate_norm)
            if sign == 1:
                pos_counts[(u, v)] += 1
            elif sign == -1:
                neg_counts[(u, v)] += 1

        n_nodes = len(user_to_idx)
        pos_adj = _build_csr(pos_counts, n_nodes)
        neg_adj = _build_csr(neg_counts, n_nodes)
        pos_pr = _pagerank(pos_adj)
        neg_pr = _pagerank(neg_adj)
        pos_hub, pos_auth = _hits(pos_adj)
        neg_hub, neg_auth = _hits(neg_adj)
        snapshots[month_start] = {
            "n_nodes": n_nodes,
            "pos_pr": pos_pr,
            "neg_pr": neg_pr,
            "pos_hub": pos_hub,
            "pos_auth": pos_auth,
            "neg_hub": neg_hub,
            "neg_auth": neg_auth,
        }
    return user_to_idx, snapshots


def lookup_link_score(snapshot: dict, user_to_idx: dict[str, int], user: str, key: str) -> float:
    idx = user_to_idx.get(user)
    if idx is None or idx >= snapshot["n_nodes"]:
        return 0.0
    return float(snapshot[key][idx])


def voter_covoting_jaccard(voter_candidates: dict[str, set[str]], voters: list[str], max_voters: int = 25) -> float:
    """Mean pairwise Jaccard similarity of past voted-on candidates among early voters."""
    sets = [voter_candidates[v] for v in voters[:max_voters] if voter_candidates.get(v)]
    if len(sets) < 2:
        return 0.0
    overlaps = []
    for i in range(len(sets)):
        s_i = sets[i]
        for j in range(i + 1, len(sets)):
            s_j = sets[j]
            inter = len(s_i & s_j)
            union = len(s_i) + len(s_j) - inter
            if union > 0:
                overlaps.append(inter / union)
    return float(np.mean(overlaps)) if overlaps else 0.0

"""Aggregate Task B results, run Multimodal Late Fusion, significance tests, and plots."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold

from .features import build_elections, build_samples
from .protocol import LABELS, protocol_windows


PERCENTAGE_WINDOWS = ["10%", "25%", "50%", "75%"]
FIXED_WINDOWS = ["5 votes", "10 votes", "20 votes"]
ALL_WINDOWS = PERCENTAGE_WINDOWS + FIXED_WINDOWS

MODEL_DISPLAY = {
    "majority_class": "Majority class",
    "pure_graph_only": "Pure Graph (Link Analysis)",
    "signed_gnn_pure": "Pure Signed GNN (no early votes)",
    "text_only": "TF-IDF text-only",
    "roberta-base": "RoBERTa-base text-only",
    "vote_statistics": "Vote statistics",
    "vote_and_graph": "Vote + Link Analysis",
    "signed_gnn": "Signed GNN (R-GCN + Attn)",
    "text_and_graph": "TF-IDF + Vote/Graph (Late Fusion)",
    "multimodal_fusion": "Multimodal Fusion (RoBERTa + GNN + Vote/Link)",
}


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(clipped / (1.0 - clipped))


def _simplex_grid(step: float = 0.05) -> list[tuple[float, float, float]]:
    n = int(round(1.0 / step))
    pts = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            k = n - i - j
            pts.append((round(i * step, 4), round(j * step, 4), round(k * step, 4)))
    return pts


def _fast_macro_f1_matrix(actual_bin: np.ndarray, pred_bin: np.ndarray) -> np.ndarray:
    """Vectorized 2-class macro-F1 along axis=1 for boolean arrays of shape (B, N)."""
    tp = np.sum(actual_bin & pred_bin, axis=1).astype(np.float64)
    fp = np.sum(~actual_bin & pred_bin, axis=1).astype(np.float64)
    fn = np.sum(actual_bin & ~pred_bin, axis=1).astype(np.float64)
    tn = np.sum(~actual_bin & ~pred_bin, axis=1).astype(np.float64)
    f1_pos = np.where((2 * tp + fp + fn) > 0, (2 * tp) / np.maximum(2 * tp + fp + fn, 1.0), 0.0)
    f1_neg = np.where((2 * tn + fn + fp) > 0, (2 * tn) / np.maximum(2 * tn + fn + fp, 1.0), 0.0)
    return 0.5 * (f1_pos + f1_neg)


def _bootstrap_f1(actual: np.ndarray, pred: np.ndarray, iterations: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(actual), size=(iterations, len(actual)))
    scores = _fast_macro_f1_matrix(actual[idx] == 1, pred[idx] == 1)
    low, high = np.quantile(scores, [0.025, 0.975])
    return float(low), float(high)


def paired_bootstrap_test(
    actual: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    iterations: int = 10000,
    seed: int = 42,
) -> dict:
    """Two-sided paired bootstrap test + exact McNemar test for Model A vs Model B."""
    f1_a = float(f1_score(actual, pred_a, labels=LABELS, average="macro", zero_division=0))
    f1_b = float(f1_score(actual, pred_b, labels=LABELS, average="macro", zero_division=0))
    diff = f1_a - f1_b

    rng = np.random.default_rng(seed)
    n = len(actual)
    idx = rng.integers(0, n, size=(iterations, n))
    act_b = actual[idx] == 1
    sa = _fast_macro_f1_matrix(act_b, pred_a[idx] == 1)
    sb = _fast_macro_f1_matrix(act_b, pred_b[idx] == 1)
    diffs = sa - sb
    ci_low, ci_high = np.quantile(diffs, [0.025, 0.975])
    p_le = float(np.mean(diffs <= 0.0))
    p_ge = float(np.mean(diffs >= 0.0))
    p_boot = float(min(1.0, 2.0 * min(p_le, p_ge)))

    a_ok = pred_a == actual
    b_ok = pred_b == actual
    n10 = int(np.sum(a_ok & ~b_ok))
    n01 = int(np.sum(~a_ok & b_ok))
    p_mcnemar = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0

    return {
        "f1_a": f1_a,
        "f1_b": f1_b,
        "diff": diff,
        "diff_ci_low": float(ci_low),
        "diff_ci_high": float(ci_high),
        "p_bootstrap": p_boot,
        "a_wins_b_loses": n10,
        "b_wins_a_loses": n01,
        "p_mcnemar": p_mcnemar,
    }


def fit_multimodal_late_fusion(
    val_preds: pd.DataFrame,
    test_preds: pd.DataFrame,
    base_results: pd.DataFrame,
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit leakage-free simplex Late Fusion of RoBERTa + Signed GNN + Vote/Link Analysis."""
    grid = _simplex_grid(0.05)
    fusion_rows = []
    fusion_test_frames = []
    fusion_val_frames = []
    weight_rows = []

    proto_map = (
        base_results[["window", "protocol"]]
        .drop_duplicates()
        .set_index("window")["protocol"]
        .to_dict()
    )
    train_count_map = (
        base_results[["window", "train_elections"]]
        .drop_duplicates()
        .set_index("window")["train_elections"]
        .to_dict()
    )

    for w_idx, window in enumerate(ALL_WINDOWS):
        val_sub = val_preds[val_preds["window"] == window]
        test_sub = test_preds[test_preds["window"] == window]

        def align_three(df_sub: pd.DataFrame):
            m_rob = df_sub[df_sub["model"] == "roberta-base"][
                ["election_id", "start", "total_votes", "observed_votes", "outcome", "prob_approved"]
            ].rename(columns={"prob_approved": "p_rob"})
            m_gnn = df_sub[df_sub["model"] == "signed_gnn"][
                ["election_id", "prob_approved"]
            ].rename(columns={"prob_approved": "p_gnn"})
            m_vg = df_sub[df_sub["model"] == "vote_and_graph"][
                ["election_id", "prob_approved"]
            ].rename(columns={"prob_approved": "p_vg"})
            merged = m_rob.merge(m_gnn, on="election_id", how="inner").merge(
                m_vg, on="election_id", how="inner"
            )
            return merged.sort_values("election_id").reset_index(drop=True)

        v_df = align_three(val_sub)
        t_df = align_three(test_sub)
        if v_df.empty or t_df.empty:
            raise ValueError(f"Missing aligned probabilities for window {window}")

        v_logits = np.column_stack(
            [
                _prob_to_logit(v_df["p_rob"].to_numpy()),
                _prob_to_logit(v_df["p_gnn"].to_numpy()),
                _prob_to_logit(v_df["p_vg"].to_numpy()),
            ]
        )
        t_logits = np.column_stack(
            [
                _prob_to_logit(t_df["p_rob"].to_numpy()),
                _prob_to_logit(t_df["p_gnn"].to_numpy()),
                _prob_to_logit(t_df["p_vg"].to_numpy()),
            ]
        )
        # Standardize each modality's log-odds using validation stats (zero test leakage)
        mu = v_logits.mean(axis=0, keepdims=True)
        sd = np.where(v_logits.std(axis=0, keepdims=True) < 1e-6, 1.0, v_logits.std(axis=0, keepdims=True))
        v_z = (v_logits - mu) / sd
        t_z = (t_logits - mu) / sd

        y_val = v_df["outcome"].to_numpy(dtype=int)
        y_test = t_df["outcome"].to_numpy(dtype=int)

        # Textbook calibrated Late Fusion: L2 LogisticRegression meta-learner on standardized
        # modality log-odds [RoBERTa, Signed GNN, Vote+Link], with C selected strictly by
        # 5-fold CV Log-Loss inside Validation (2008) (zero test leakage).
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import log_loss

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + w_idx)
        folds = list(skf.split(v_z, y_val))
        best_c = 0.2
        best_cv_nll = np.inf
        for c_val in (0.05, 0.1, 0.25, 0.5, 1.0):
            fold_nlls = []
            for f_tr, f_va in folds:
                meta = LogisticRegression(
                    C=c_val, class_weight="balanced", max_iter=1000, solver="lbfgs"
                )
                meta.fit(v_z[f_tr], y_val[f_tr])
                pos_i = list(meta.classes_).index(1)
                p_va = meta.predict_proba(v_z[f_va])[:, pos_i]
                fold_nlls.append(log_loss((y_val[f_va] == 1).astype(int), p_va))
            mean_nll = float(np.mean(fold_nlls))
            if mean_nll < best_cv_nll:
                best_cv_nll = mean_nll
                best_c = c_val

        # Refit meta-learner on full Validation (2008) with CV-selected C (still zero test leakage)
        meta_final = LogisticRegression(
            C=best_c, class_weight="balanced", max_iter=1000, solver="lbfgs"
        )
        meta_final.fit(v_z, y_val)
        pos_i = list(meta_final.classes_).index(1)
        # Normalized non-negative share of modality weights for interpretability plot
        raw_coef = np.maximum(meta_final.coef_[0], 0.0)
        best_w = tuple((raw_coef / max(raw_coef.sum(), 1e-8)).tolist())

        # Out-of-fold validation predictions for unbiased validation macro-F1 reporting
        val_prob = np.zeros(len(y_val), dtype=np.float64)
        for f_tr, f_va in folds:
            m_cv = LogisticRegression(
                C=best_c, class_weight="balanced", max_iter=1000, solver="lbfgs"
            )
            m_cv.fit(v_z[f_tr], y_val[f_tr])
            val_prob[f_va] = m_cv.predict_proba(v_z[f_va])[:, list(m_cv.classes_).index(1)]

        test_prob = meta_final.predict_proba(t_z)[:, pos_i]
        val_pred = np.where(val_prob >= 0.5, 1, -1)
        test_pred = np.where(test_prob >= 0.5, 1, -1)
        best_full_val = float(f1_score(y_val, val_pred, labels=LABELS, average="macro", zero_division=0))

        macro_f1 = float(f1_score(y_test, test_pred, labels=LABELS, average="macro", zero_division=0))
        precision, recall, class_f1, _ = precision_recall_fscore_support(
            y_test, test_pred, labels=LABELS, zero_division=0
        )
        low, high = _bootstrap_f1(y_test, test_pred, iterations=1000, seed=seed + w_idx * 17)

        fusion_rows.append(
            {
                "window": window,
                "model": "multimodal_fusion",
                "macro_f1": macro_f1,
                "macro_f1_low": low,
                "macro_f1_high": high,
                "test_elections": len(y_test),
                "rejected_test": int(np.count_nonzero(y_test == -1)),
                "approved_test": int(np.count_nonzero(y_test == 1)),
                "rejected_precision": float(precision[0]),
                "rejected_recall": float(recall[0]),
                "rejected_f1": float(class_f1[0]),
                "approved_precision": float(precision[1]),
                "approved_recall": float(recall[1]),
                "approved_f1": float(class_f1[1]),
                "train_elections": int(train_count_map[window]),
                "validation_elections": len(y_val),
                "validation_macro_f1": best_full_val,
                "protocol": proto_map[window],
            }
        )
        weight_rows.append(
            {
                "window": window,
                "protocol": proto_map[window],
                "w_roberta": best_w[0],
                "w_signed_gnn": best_w[1],
                "w_vote_and_graph": best_w[2],
                "val_macro_f1": best_full_val,
                "test_macro_f1": macro_f1,
            }
        )
        t_out = t_df[["election_id", "start", "total_votes", "observed_votes", "outcome"]].copy()
        t_out.insert(0, "model", "multimodal_fusion")
        t_out.insert(0, "window", window)
        t_out["prediction"] = test_pred
        t_out["prob_approved"] = test_prob
        fusion_test_frames.append(t_out)

        v_out = v_df[["election_id", "start", "total_votes", "observed_votes", "outcome"]].copy()
        v_out.insert(0, "model", "multimodal_fusion")
        v_out.insert(0, "window", window)
        v_out["prediction"] = val_pred
        v_out["prob_approved"] = val_prob
        fusion_val_frames.append(v_out)

    return (
        pd.DataFrame(fusion_rows),
        pd.concat(fusion_test_frames, ignore_index=True),
        pd.concat(fusion_val_frames, ignore_index=True),
        pd.DataFrame(weight_rows),
    )


def compute_borderline_analysis(data_path: Path, all_test_preds: pd.DataFrame) -> pd.DataFrame:
    """Stratify test elections into Unanimous vs Contested (mixed early votes)."""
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
    elections = build_elections(frame)
    windows = protocol_windows("all")
    samples = build_samples(elections, windows)

    # Identify unanimous vs contested for each (window, election_id) on test
    meta_rows = []
    for s in samples:
        if s.split != "test":
            continue
        sup_share = float(s.vote_features[0])  # support_share_signed
        # Contested = both support and oppose present in early prefix (0 < sup_share < 1)
        is_contested = (sup_share > 0.0) and (sup_share < 1.0)
        meta_rows.append(
            {
                "window": s.window,
                "election_id": s.election_id,
                "sup_share": sup_share,
                "regime": "Contested (mixed votes)" if is_contested else "Unanimous (one-sided)",
            }
        )
    meta_df = pd.DataFrame(meta_rows)
    merged = all_test_preds.merge(meta_df, on=["window", "election_id"], how="inner")

    rows = []
    for (window, regime, model), grp in merged.groupby(["window", "regime", "model"]):
        actual = grp["outcome"].to_numpy(dtype=int)
        pred = grp["prediction"].to_numpy(dtype=int)
        f1 = float(f1_score(actual, pred, labels=LABELS, average="macro", zero_division=0))
        acc = float(np.mean(actual == pred))
        rows.append(
            {
                "window": window,
                "regime": regime,
                "model": model,
                "n_elections": len(grp),
                "approved_rate": float(np.mean(actual == 1)),
                "macro_f1": f1,
                "accuracy": acc,
            }
        )
    return pd.DataFrame(rows)


def generate_plots(
    all_results: pd.DataFrame,
    weight_df: pd.DataFrame,
    borderline_df: pd.DataFrame,
    out_dir: Path,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    palette = {
        "multimodal_fusion": ("#dc2626", "o", 2.8, "-"),
        "signed_gnn": ("#7c3aed", "D", 2.3, "-"),
        "vote_and_graph": ("#2563eb", "s", 2.1, "-"),
        "vote_statistics": ("#111827", "^", 2.1, "--"),
        "roberta-base": ("#059669", "P", 2.1, "-."),
        "text_only": ("#d97706", "v", 1.7, ":"),
        "pure_graph_only": ("#0891b2", "X", 1.8, ":"),
        "signed_gnn_pure": ("#9333ea", "x", 1.8, "--"),
    }

    # 1 & 2. Window progression plots (Percentage & Fixed)
    for proto, windows, fname, title in [
        (
            "percentage",
            PERCENTAGE_WINDOWS,
            "task_b_percentage_windows.png",
            "Task B: Early Outcome Prediction Across Percentage Windows (Test Macro-F1)",
        ),
        (
            "fixed",
            FIXED_WINDOWS,
            "task_b_fixed_windows.png",
            "Task B: Deployment-Realistic Fixed-Vote Windows (Test Macro-F1)",
        ),
    ]:
        fig, ax = plt.subplots(figsize=(10.5, 6.0))
        sub = all_results[all_results["protocol"] == proto]
        x = np.arange(len(windows))
        plot_models = [
            "multimodal_fusion",
            "signed_gnn",
            "vote_and_graph",
            "vote_statistics",
            "roberta-base",
            "text_only",
            "pure_graph_only",
        ]
        for model in plot_models:
            m_df = sub[sub["model"] == model].set_index("window").reindex(windows)
            if m_df["macro_f1"].isna().all():
                continue
            y = m_df["macro_f1"].to_numpy() * 100.0
            color, marker, lw, ls = palette[model]
            ax.plot(
                x,
                y,
                label=MODEL_DISPLAY.get(model, model),
                color=color,
                marker=marker,
                linewidth=lw,
                linestyle=ls,
                markersize=7,
            )
            if model == "multimodal_fusion":
                low = m_df["macro_f1_low"].to_numpy() * 100.0
                high = m_df["macro_f1_high"].to_numpy() * 100.0
                ax.fill_between(x, low, high, color=color, alpha=0.10)
                for xi, yi in zip(x, y):
                    ax.annotate(
                        f"{yi:.2f}",
                        (xi, yi),
                        textcoords="offset points",
                        xytext=(0, 8),
                        ha="center",
                        fontsize=9,
                        fontweight="bold",
                        color=color,
                    )

        ax.set_xticks(x)
        ax.set_xticklabels(windows, fontsize=11)
        ax.set_ylabel("Test Two-Class Macro-F1 (%)", fontsize=11.5)
        ax.set_xlabel("Observation Window", fontsize=11.5)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
        ax.set_ylim(54 if proto == "fixed" else 63, 99.5 if proto == "percentage" else 93)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            fontsize=9.2,
            frameon=True,
            ncol=3,
        )
        ax.grid(True, linestyle=":", alpha=0.6)
        plt.tight_layout()
        fig.savefig(out_dir / fname, dpi=220, bbox_inches="tight")
        plt.close(fig)

    # 3. Borderline / Contested vs Unanimous Analysis (5, 10, 20 votes)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True)
    focus_windows = ["5 votes", "10 votes", "20 votes"]
    focus_models = ["vote_statistics", "roberta-base", "signed_gnn", "multimodal_fusion"]
    bar_colors = ["#374151", "#059669", "#7c3aed", "#dc2626"]
    for ax, regime in zip(axes, ["Contested (mixed votes)", "Unanimous (one-sided)"]):
        sub = borderline_df[
            (borderline_df["regime"] == regime) & (borderline_df["window"].isin(focus_windows))
        ]
        x = np.arange(len(focus_windows))
        width = 0.19
        for i, (m, c) in enumerate(zip(focus_models, bar_colors)):
            vals = [
                sub[(sub["window"] == w) & (sub["model"] == m)]["macro_f1"].mean() * 100.0
                for w in focus_windows
            ]
            bars = ax.bar(x + (i - 1.5) * width, vals, width, label=MODEL_DISPLAY[m], color=c, alpha=0.88)
            for bar, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        v + 0.6,
                        f"{v:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=8.2,
                        fontweight="bold" if m == "multimodal_fusion" else "normal",
                    )
        counts = [
            int(sub[sub["window"] == w]["n_elections"].iloc[0])
            if not sub[sub["window"] == w].empty
            else 0
            for w in focus_windows
        ]
        ax.set_xticks(x)
        ax.set_xticklabels([f"{w}\n(n={n})" for w, n in zip(focus_windows, counts)], fontsize=10)
        ax.set_title(regime, fontsize=12, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.6)
    axes[0].set_ylabel("Test Macro-F1 (%)", fontsize=11)
    axes[0].set_ylim(45, 92)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.07),
        ncol=4,
        fontsize=9.2,
        frameon=True,
    )
    fig.suptitle(
        "Where Do Text & Signed GNN Help Most? Contested vs. Unanimous Early Elections",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_dir / "task_b_borderline_analysis.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 4. Pure Graph Ablation & Learned Multimodal Fusion Weights
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))
    x = np.arange(len(ALL_WINDOWS))
    width = 0.28
    # Left: Pure Graph (Link Analysis) vs Pure Signed GNN vs Full Signed GNN
    for idx, (m, c) in enumerate(
        [
            ("pure_graph_only", "#0891b2"),
            ("signed_gnn_pure", "#9333ea"),
            ("signed_gnn", "#4c1d95"),
        ]
    ):
        m_df = all_results[all_results["model"] == m].set_index("window").reindex(ALL_WINDOWS)
        vals = m_df["macro_f1"].to_numpy() * 100.0
        ax1.bar(x + (idx - 1) * width, vals, width, label=MODEL_DISPLAY[m], color=c, alpha=0.88)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ALL_WINDOWS, rotation=20, fontsize=9.5)
    ax1.set_ylabel("Test Macro-F1 (%)", fontsize=11)
    ax1.set_ylim(45, 102)
    ax1.set_title("Graph Representation Ablation (Pure History vs. Signed GNN)", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.8, frameon=True)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)

    # Right: Stacked bar chart of learned Late Fusion modality weights
    w_df = weight_df.set_index("window").reindex(ALL_WINDOWS)
    w_rob = w_df["w_roberta"].to_numpy() * 100.0
    w_gnn = w_df["w_signed_gnn"].to_numpy() * 100.0
    w_vg = w_df["w_vote_and_graph"].to_numpy() * 100.0
    ax2.bar(x, w_rob, label="RoBERTa (Text)", color="#059669", alpha=0.88)
    ax2.bar(x, w_gnn, bottom=w_rob, label="Signed GNN (2-hop Network)", color="#7c3aed", alpha=0.88)
    ax2.bar(x, w_vg, bottom=w_rob + w_gnn, label="Vote + Link Analysis", color="#2563eb", alpha=0.88)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ALL_WINDOWS, rotation=20, fontsize=9.5)
    ax2.set_ylabel("Validation-Selected Fusion Weight (%)", fontsize=11)
    ax2.set_ylim(0, 105)
    ax2.set_title("Multimodal Late Fusion Weights Across Windows", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8.8, frameon=True)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    fig.savefig(out_dir / "task_b_graph_and_fusion_analysis.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    base_res = pd.read_csv("outputs/task_b/results.csv")
    base_test = pd.read_csv("outputs/task_b/test_predictions.csv")
    base_val = pd.read_csv("outputs/task_b/val_predictions.csv")

    gnn_res = pd.read_csv("outputs/task_b_gnn/gnn_results.csv")
    gnn_test = pd.read_csv("outputs/task_b_gnn/gnn_test_predictions.csv")
    gnn_val = pd.read_csv("outputs/task_b_gnn/gnn_val_predictions.csv")

    rob_res = pd.read_csv("outputs/task_b_roberta/roberta_results.csv")
    rob_test = pd.read_csv("outputs/task_b_roberta/roberta_test_predictions.csv")
    rob_val = pd.read_csv("outputs/task_b_roberta/roberta_val_predictions.csv")

    combined_val = pd.concat([base_val, gnn_val, rob_val], ignore_index=True)
    combined_test = pd.concat([base_test, gnn_test, rob_test], ignore_index=True)
    combined_res = pd.concat([base_res, gnn_res, rob_res], ignore_index=True)

    fusion_res, fusion_test, fusion_val, weight_df = fit_multimodal_late_fusion(
        combined_val, combined_test, combined_res
    )

    all_results = pd.concat([combined_res, fusion_res], ignore_index=True)
    all_test_preds = pd.concat([combined_test, fusion_test], ignore_index=True)
    all_val_preds = pd.concat([combined_val, fusion_val], ignore_index=True)

    final_dir = Path("outputs/task_b_final")
    final_dir.mkdir(parents=True, exist_ok=True)
    all_results.to_csv(final_dir / "all_model_results.csv", index=False)
    all_test_preds.to_csv(final_dir / "all_test_predictions.csv", index=False)
    all_val_preds.to_csv(final_dir / "all_val_predictions.csv", index=False)
    weight_df.to_csv(final_dir / "fusion_weights.csv", index=False)

    # Paired bootstrap significance tests
    comparisons = [
        ("multimodal_fusion", "vote_statistics"),
        ("multimodal_fusion", "roberta-base"),
        ("multimodal_fusion", "vote_and_graph"),
        ("signed_gnn", "vote_statistics"),
        ("vote_and_graph", "vote_statistics"),
        ("roberta-base", "text_only"),
    ]
    sig_rows = []
    for window in ALL_WINDOWS:
        sub = all_test_preds[all_test_preds["window"] == window]
        for model_a, model_b in comparisons:
            da = sub[sub["model"] == model_a].sort_values("election_id")
            db = sub[sub["model"] == model_b].sort_values("election_id")
            merged = da[["election_id", "outcome", "prediction"]].merge(
                db[["election_id", "prediction"]],
                on="election_id",
                suffixes=("_a", "_b"),
            )
            stats = paired_bootstrap_test(
                merged["outcome"].to_numpy(dtype=int),
                merged["prediction_a"].to_numpy(dtype=int),
                merged["prediction_b"].to_numpy(dtype=int),
                iterations=5000,
                seed=42,
            )
            sig_rows.append({"window": window, "model_a": model_a, "model_b": model_b, **stats})
    sig_df = pd.DataFrame(sig_rows)
    sig_df.to_csv(final_dir / "significance_tests.csv", index=False)

    # Borderline / Early Disagreement analysis
    borderline_df = compute_borderline_analysis(Path("data/election_model.csv"), all_test_preds)
    borderline_df.to_csv(final_dir / "borderline_analysis.csv", index=False)

    # Save plots & CSVs into tracked results/taskB/ directory
    results_dir = Path("results/taskB")
    results_dir.mkdir(parents=True, exist_ok=True)
    generate_plots(all_results, weight_df, borderline_df, results_dir)
    all_results.to_csv(results_dir / "all_model_results.csv", index=False)
    weight_df.to_csv(results_dir / "fusion_weights.csv", index=False)
    sig_df.to_csv(results_dir / "significance_tests.csv", index=False)
    borderline_df.to_csv(results_dir / "borderline_analysis.csv", index=False)

    # Print clean summary tables
    model_order = [
        "majority_class",
        "pure_graph_only",
        "signed_gnn_pure",
        "text_only",
        "roberta-base",
        "vote_statistics",
        "vote_and_graph",
        "signed_gnn",
        "text_and_graph",
        "multimodal_fusion",
    ]
    print("\n=== FINAL PERCENTAGE WINDOWS (Test Macro-F1 %) ===")
    print(
        all_results[all_results["protocol"] == "percentage"]
        .pivot(index="model", columns="window", values="macro_f1")
        .reindex(model_order)
        .reindex(columns=PERCENTAGE_WINDOWS)
        .mul(100)
        .round(2)
        .to_string()
    )
    print("\n=== FINAL FIXED-VOTE WINDOWS (Test Macro-F1 %) ===")
    print(
        all_results[all_results["protocol"] == "fixed"]
        .pivot(index="model", columns="window", values="macro_f1")
        .reindex(model_order)
        .reindex(columns=FIXED_WINDOWS)
        .mul(100)
        .round(2)
        .to_string()
    )
    print("\n=== LEARNED MULTIMODAL LATE FUSION WEIGHTS ===")
    print(weight_df.to_string(index=False))
    print("\n=== PAIRED BOOTSTRAP: MULTIMODAL FUSION vs VOTE STATISTICS ===")
    mv = sig_df[(sig_df["model_a"] == "multimodal_fusion") & (sig_df["model_b"] == "vote_statistics")]
    print(
        mv[["window", "f1_a", "f1_b", "diff", "p_bootstrap", "a_wins_b_loses", "b_wins_a_loses", "p_mcnemar"]]
        .to_string(index=False)
    )
    print("\n=== BORDERLINE (CONTESTED) ANALYSIS ON FIXED WINDOWS ===")
    bd = borderline_df[
        (borderline_df["regime"] == "Contested (mixed votes)")
        & (borderline_df["window"].isin(FIXED_WINDOWS))
    ]
    print(
        bd.pivot(index="model", columns="window", values="macro_f1")
        .reindex(["vote_statistics", "roberta-base", "vote_and_graph", "signed_gnn", "multimodal_fusion"])
        .reindex(columns=FIXED_WINDOWS)
        .mul(100)
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()

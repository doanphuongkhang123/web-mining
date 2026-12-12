"""Parallel Modal GPU runner for Task B Signed GNN and RoBERTa-base."""

from __future__ import annotations

import io
import json
from pathlib import Path

import modal


app = modal.App("votelens-task-b-gpu")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.44,<5",
        "accelerate>=0.34,<2",
        "scikit-learn>=1.5,<2",
        "pandas>=2.2,<3",
        "numpy>=1.26,<3",
        "scipy>=1.13,<2",
    )
    .add_local_dir("votelens", remote_path="/root/votelens")
    .add_local_file("data/election_model.csv", remote_path="/root/data/election_model.csv")
)

ALL_WINDOWS = ["10%", "25%", "50%", "75%", "5 votes", "10 votes", "20 votes"]


@app.function(image=image, gpu="L4", timeout=1200)
def run_gnn_for_window(window_label: str) -> dict:
    """Train both Signed GNN (with early votes) and Pure Signed GNN on one window."""
    import sys

    sys.path.insert(0, "/root")
    from pathlib import Path
    from votelens.outcome.gnn import build_temporal_gnn_dataset, run_signed_gnn_window

    data_path = Path("/root/data/election_model.csv")
    preloaded = build_temporal_gnn_dataset(data_path)

    row_full, test_full, val_full = run_signed_gnn_window(
        data_path=data_path,
        window_label=window_label,
        model_name="signed_gnn",
        use_current_stance=True,
        hidden_dim=64,
        dropout=0.25,
        lr=2e-3,
        weight_decay=1e-2,
        epochs=35,
        seeds=(7, 17, 27),
        bootstrap=500,
        preloaded=preloaded,
    )
    row_pure, test_pure, val_pure = run_signed_gnn_window(
        data_path=data_path,
        window_label=window_label,
        model_name="signed_gnn_pure",
        use_current_stance=False,
        hidden_dim=64,
        dropout=0.25,
        lr=2e-3,
        weight_decay=1e-2,
        epochs=35,
        seeds=(7, 17, 27),
        bootstrap=500,
        preloaded=preloaded,
    )
    return {
        "rows": [row_full, row_pure],
        "test_csvs": [test_full.to_csv(index=False), test_pure.to_csv(index=False)],
        "val_csvs": [val_full.to_csv(index=False), val_pure.to_csv(index=False)],
    }


@app.function(image=image, gpu="L4", timeout=3600)
def run_roberta_for_window(window_label: str, window_index: int) -> dict:
    """Fine-tune RoBERTa-base on one window and return val + test probabilities."""
    import sys

    sys.path.insert(0, "/root")
    from pathlib import Path
    from votelens.outcome.protocol import protocol_windows
    from votelens.outcome.transformer import read_windows, run_window

    data_path = Path("/root/data/election_model.csv")
    _, samples, _ = read_windows(data_path, "all", smoke_limit=None)
    windows_map = {w.label: w for w in protocol_windows("all")}
    window = windows_map[window_label]
    window_samples = [s for s in samples if s.window == window_label]

    row, test_preds, val_preds = run_window(
        window=window,
        samples=window_samples,
        model_name="roberta-base",
        output=Path("/tmp/roberta_out"),
        epochs=3,
        learning_rate=2e-5,
        batch_size=8,
        max_length=512,
        gradient_accumulation=2,
        warmup_ratio=0.1,
        bootstrap=500,
        seed=7 + window_index * 100,
        save_checkpoints=False,
    )
    return {
        "row": row,
        "test_csv": test_preds.to_csv(index=False),
        "val_csv": val_preds.to_csv(index=False),
    }


@app.function(image=image, gpu="L4", timeout=3600)
def run_joint_for_window(window_label: str, window_index: int) -> dict:
    """Train Intermediate Embedding-Concat Fusion ([h_RoBERTa || h_SignedGNN]) on one window."""
    import sys

    sys.path.insert(0, "/root")
    from pathlib import Path
    from votelens.outcome.joint_fusion import run_joint_fusion_window

    data_path = Path("/root/data/election_model.csv")
    row, test_preds, val_preds = run_joint_fusion_window(
        data_path=data_path,
        window_label=window_label,
        window_index=window_index,
        batch_size=16,
        gradient_accumulation=1,
        oof_epochs=2,
        roberta_epochs=3,
        gnn_epochs=40,
        seeds=(7, 17, 27),
        bootstrap=500,
    )
    return {
        "row": row,
        "test_csv": test_preds.to_csv(index=False),
        "val_csv": val_preds.to_csv(index=False),
    }


@app.local_entrypoint()
def main(mode: str = "all"):
    """Run GNN, RoBERTa, or both in parallel on Modal GPUs and save locally."""
    import pandas as pd

    if mode in ("gnn", "all"):
        print(f"Launching Signed GNN on Modal L4 GPUs for {len(ALL_WINDOWS)} windows...", flush=True)
        gnn_outputs = list(run_gnn_for_window.map(ALL_WINDOWS))
        rows = []
        test_frames = []
        val_frames = []
        for out in gnn_outputs:
            rows.extend(out["rows"])
            for csv_str in out["test_csvs"]:
                test_frames.append(pd.read_csv(io.StringIO(csv_str)))
            for csv_str in out["val_csvs"]:
                val_frames.append(pd.read_csv(io.StringIO(csv_str)))

        gnn_dir = Path("outputs/task_b_gnn")
        gnn_dir.mkdir(parents=True, exist_ok=True)
        res_df = pd.DataFrame(rows)
        res_df.to_csv(gnn_dir / "gnn_results.csv", index=False)
        pd.concat(test_frames, ignore_index=True).to_csv(
            gnn_dir / "gnn_test_predictions.csv", index=False
        )
        pd.concat(val_frames, ignore_index=True).to_csv(
            gnn_dir / "gnn_val_predictions.csv", index=False
        )
        (gnn_dir / "gnn_metadata.json").write_text(
            json.dumps(
                {
                    "models": ["signed_gnn", "signed_gnn_pure"],
                    "architecture": "2-layer Inductive Temporal Signed R-GCN (4 directed signed relations) + Attention Readout",
                    "hidden_dim": 64,
                    "dropout": 0.25,
                    "lr": 2e-3,
                    "epochs": 35,
                    "ensemble_seeds": [7, 17, 27],
                    "windows": ALL_WINDOWS,
                    "temporal_granularity": "strictly past quarterly snapshots (edge_timestamp < quarter_start <= election_start)",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print("\n=== SIGNED GNN RESULTS (macro_f1 %) ===", flush=True)
        print(
            res_df.pivot(index="model", columns="window", values="macro_f1")
            .reindex(columns=ALL_WINDOWS)
            .mul(100)
            .round(2)
            .to_string(),
            flush=True,
        )

    if mode in ("roberta", "all"):
        print(f"\nLaunching RoBERTa-base (with val/test probs) on Modal L4 GPUs for {len(ALL_WINDOWS)} windows...", flush=True)
        args = [(w, i) for i, w in enumerate(ALL_WINDOWS)]
        rob_outputs = list(run_roberta_for_window.starmap(args))
        rows = [out["row"] for out in rob_outputs]
        test_frames = [pd.read_csv(io.StringIO(out["test_csv"])) for out in rob_outputs]
        val_frames = [pd.read_csv(io.StringIO(out["val_csv"])) for out in rob_outputs]

        rob_dir = Path("outputs/task_b_roberta")
        rob_dir.mkdir(parents=True, exist_ok=True)
        res_df = pd.DataFrame(rows)
        res_df.to_csv(rob_dir / "roberta_results.csv", index=False)
        pd.concat(test_frames, ignore_index=True).to_csv(
            rob_dir / "roberta_test_predictions.csv", index=False
        )
        pd.concat(val_frames, ignore_index=True).to_csv(
            rob_dir / "roberta_val_predictions.csv", index=False
        )
        (rob_dir / "roberta_metadata.json").write_text(
            json.dumps(
                {
                    "model": "roberta-base",
                    "windows": ALL_WINDOWS,
                    "completed_windows": len(ALL_WINDOWS),
                    "text_only": True,
                    "saves_probabilities": True,
                    "epochs": 3,
                    "learning_rate": 2e-5,
                    "effective_batch_size": 16,
                    "max_length": 512,
                    "runner": "modal L4 GPU parallel",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print("\n=== ROBERTA RESULTS (macro_f1 %) ===", flush=True)
        print(
            res_df.pivot(index="model", columns="window", values="macro_f1")
            .reindex(columns=ALL_WINDOWS)
            .mul(100)
            .round(2)
            .to_string(),
            flush=True,
        )

    if mode in ("joint", "all"):
        print(
            f"\nLaunching Intermediate Embedding-Concat Fusion ([h_RoBERTa || h_SignedGNN]) on Modal L4 GPUs for {len(ALL_WINDOWS)} windows...",
            flush=True,
        )
        args = [(w, i) for i, w in enumerate(ALL_WINDOWS)]
        joint_outputs = list(run_joint_for_window.starmap(args))
        rows = [out["row"] for out in joint_outputs]
        test_frames = [pd.read_csv(io.StringIO(out["test_csv"])) for out in joint_outputs]
        val_frames = [pd.read_csv(io.StringIO(out["val_csv"])) for out in joint_outputs]

        joint_dir = Path("outputs/task_b_joint")
        joint_dir.mkdir(parents=True, exist_ok=True)
        res_df = pd.DataFrame(rows)
        res_df.to_csv(joint_dir / "joint_results.csv", index=False)
        pd.concat(test_frames, ignore_index=True).to_csv(
            joint_dir / "joint_test_predictions.csv", index=False
        )
        pd.concat(val_frames, ignore_index=True).to_csv(
            joint_dir / "joint_val_predictions.csv", index=False
        )
        (joint_dir / "joint_metadata.json").write_text(
            json.dumps(
                {
                    "model": "joint_roberta_gnn",
                    "architecture": "Intermediate Representation Fusion: [Proj(768d OOF RoBERTa) || Proj(Signed R-GCN + Attn) || Elementwise Product] -> Joint MLP",
                    "oof_folds": 3,
                    "modality_dropout": 0.20,
                    "ensemble_seeds": [7, 17, 27],
                    "windows": ALL_WINDOWS,
                    "runner": "modal L4 GPU parallel",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print("\n=== INTERMEDIATE EMBEDDING-CONCAT FUSION RESULTS (macro_f1 %) ===", flush=True)
        print(
            res_df.pivot(index="model", columns="window", values="macro_f1")
            .reindex(columns=ALL_WINDOWS)
            .mul(100)
            .round(2)
            .to_string(),
            flush=True,
        )

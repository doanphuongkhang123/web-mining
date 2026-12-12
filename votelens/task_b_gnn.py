"""Command-line entry point for Task B Inductive Temporal Signed R-GCN."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .outcome.gnn import build_temporal_gnn_dataset, run_signed_gnn_window
from .outcome.protocol import protocol_windows
from .source import DATA_DIR, OUTPUT_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DIR / "election_model.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "task_b_gnn")
    parser.add_argument(
        "--protocol", choices=("percentage", "fixed", "all"), default="all"
    )
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args()

    if not args.data.is_file():
        raise FileNotFoundError(f"Missing election dataset: {args.data}")

    preloaded = build_temporal_gnn_dataset(args.data)
    windows = protocol_windows(args.protocol)

    rows = []
    test_frames = []
    val_frames = []
    for window in windows:
        for model_name, use_stance in (("signed_gnn", True), ("signed_gnn_pure", False)):
            row, test_df, val_df = run_signed_gnn_window(
                data_path=args.data,
                window_label=window.label,
                model_name=model_name,
                use_current_stance=use_stance,
                hidden_dim=args.hidden_dim,
                dropout=args.dropout,
                lr=args.lr,
                epochs=args.epochs,
                seeds=tuple(args.seeds),
                bootstrap=args.bootstrap,
                preloaded=preloaded,
            )
            rows.append(row)
            test_frames.append(test_df)
            val_frames.append(val_df)

    args.output.mkdir(parents=True, exist_ok=True)
    res_df = pd.DataFrame(rows)
    res_df.to_csv(args.output / "gnn_results.csv", index=False)
    pd.concat(test_frames, ignore_index=True).to_csv(
        args.output / "gnn_test_predictions.csv", index=False
    )
    pd.concat(val_frames, ignore_index=True).to_csv(
        args.output / "gnn_val_predictions.csv", index=False
    )
    metadata = {
        "models": ["signed_gnn", "signed_gnn_pure"],
        "architecture": "2-layer Inductive Temporal Signed R-GCN + Vectorized Attention Readout",
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "lr": args.lr,
        "epochs": args.epochs,
        "seeds": args.seeds,
        "windows": [w.label for w in windows],
    }
    (args.output / "gnn_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()

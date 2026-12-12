"""Intermediate Representation-Level Fusion: [h_RoBERTa || h_SignedGNN] Joint Model."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold

from .features import build_elections, build_samples
from .gnn import (
    _bootstrap_f1,
    _build_model_classes,
    _pack_quarter_batches,
    _prepare_torch_graphs,
    _prepare_window_items,
    build_temporal_gnn_dataset,
)
from .protocol import LABELS, protocol_windows
from .transformer import build_loaders, fit_model, outcome_to_index


def _extract_roberta_embeddings(model, loader, device, num_samples: int) -> np.ndarray:
    """Extract chunk-averaged 768-dim CLS embeddings from fine-tuned RoBERTa."""
    import torch

    model.eval()
    hidden_size = int(model.config.hidden_size)
    emb_sums = np.zeros((num_samples, hidden_size), dtype=np.float64)
    chunk_counts = np.zeros(num_samples, dtype=np.int64)
    with torch.no_grad():
        for batch in loader:
            batch.pop("labels")
            sample_indexes = batch.pop("sample_indexes").numpy()
            batch.pop("weights")
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                cls_hidden = model.roberta(**batch).last_hidden_state[:, 0, :].float().cpu().numpy()
            np.add.at(emb_sums, sample_indexes, cls_hidden)
            np.add.at(chunk_counts, sample_indexes, 1)
    if np.any(chunk_counts == 0):
        raise ValueError("At least one election produced no token chunks during embedding extraction")
    return (emb_sums / chunk_counts[:, None]).astype(np.float32)


def _extract_oof_and_target_embeddings(
    train_samples,
    target_samples,
    model_name: str,
    device,
    epochs: int,
    oof_epochs: int,
    learning_rate: float,
    batch_size: int,
    max_length: int,
    gradient_accumulation: int,
    warmup_ratio: float,
    seed: int,
    select_epoch: bool = True,
    fixed_epochs: int | None = None,
    n_folds: int = 3,
):
    """Extract leak-free K-fold OOF RoBERTa embeddings on train + full-model embeddings on target.

    Using OOF embeddings on train prevents the downstream fusion MLP from seeing
    artificially overfitted RoBERTa features on training elections and ignoring the GNN branch.
    """
    import torch

    n_train = len(train_samples)
    y_train = np.asarray([outcome_to_index(s.outcome) for s in train_samples], dtype=int)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    oof_emb = None
    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(n_train), y_train)):
        fold_tr = [train_samples[i] for i in tr_idx]
        fold_va = [train_samples[i] for i in va_idx]
        torch.manual_seed(seed + fold_idx * 13)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + fold_idx * 13)
        model, tokenizer, _, _, _, _ = fit_model(
            model_name=model_name,
            train=fold_tr,
            validation=fold_va,
            device=device,
            epochs=oof_epochs,
            learning_rate=learning_rate,
            batch_size=batch_size,
            max_length=max_length,
            gradient_accumulation=gradient_accumulation,
            warmup_ratio=warmup_ratio,
            seed=seed + fold_idx * 13,
            num_training_epochs=oof_epochs,
            select_epoch=False,
        )
        _, va_loader = build_loaders(tokenizer, fold_va, fold_va, batch_size * 2, max_length)
        va_emb = _extract_roberta_embeddings(model, va_loader, device, len(fold_va))
        if oof_emb is None:
            oof_emb = np.zeros((n_train, va_emb.shape[1]), dtype=np.float32)
        oof_emb[va_idx] = va_emb
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Full train -> target embeddings (and select best_epoch on validation if requested)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    req_epochs = fixed_epochs if fixed_epochs is not None else epochs
    full_model, tokenizer, val_f1, best_epoch, _, _ = fit_model(
        model_name=model_name,
        train=train_samples,
        validation=target_samples,
        device=device,
        epochs=req_epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        max_length=max_length,
        gradient_accumulation=gradient_accumulation,
        warmup_ratio=warmup_ratio,
        seed=seed,
        num_training_epochs=None if select_epoch else req_epochs,
        select_epoch=select_epoch,
    )
    # If select_epoch was True, refit to exact best_epoch if best_epoch < req_epochs
    if select_epoch and best_epoch < req_epochs:
        del full_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        full_model, tokenizer, _, _, _, _ = fit_model(
            model_name=model_name,
            train=train_samples,
            validation=target_samples,
            device=device,
            epochs=best_epoch,
            learning_rate=learning_rate,
            batch_size=batch_size,
            max_length=max_length,
            gradient_accumulation=gradient_accumulation,
            warmup_ratio=warmup_ratio,
            seed=seed,
            num_training_epochs=best_epoch,
            select_epoch=False,
        )

    _, target_loader = build_loaders(tokenizer, target_samples, target_samples, batch_size * 2, max_length)
    target_emb = _extract_roberta_embeddings(full_model, target_loader, device, len(target_samples))
    del full_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return (
        {s.election_id: oof_emb[i] for i, s in enumerate(train_samples)},
        {s.election_id: target_emb[i] for i, s in enumerate(target_samples)},
        best_epoch,
        val_f1,
    )


def _build_joint_model_class():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    SignedElectionGNN = _build_model_classes()

    class JointRoBERTaSignedGNN(nn.Module):
        """End-to-end Signed R-GCN concatenated with projected RoBERTa election embeddings."""

        def __init__(
            self,
            node_in_dim: int,
            text_dim: int = 768,
            hidden_dim: int = 64,
            dropout: float = 0.30,
            modality_dropout: float = 0.20,
        ):
            super().__init__()
            self.modality_dropout = modality_dropout
            self.gnn = SignedElectionGNN(
                in_dim=node_in_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
                use_current_stance=True,
            )
            gnn_feat_dim = hidden_dim * 3 + 4
            self.gnn_proj = nn.Sequential(
                nn.Linear(gnn_feat_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.text_proj = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(text_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            # Concatenation [e_text || e_gnn || (e_text * e_gnn)] + direct vote summary skip
            self.joint_head = nn.Sequential(
                nn.Linear(hidden_dim * 3 + 4, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

        def encode_graph(self, x, adjs):
            return self.gnn.encode_graph(x, adjs)

        def predict_quarter_batch(self, h_nodes, q_batch):
            device = h_nodes.device
            dtype = h_nodes.dtype
            b_size = q_batch["num_elections"]
            hidden_dim = h_nodes.shape[1]

            elec_idx = q_batch["flat_elec_idx"]
            h_v = h_nodes[q_batch["flat_voter_ids"]]
            h_c = h_nodes[q_batch["flat_cand_ids"]]

            vote_repr = self.gnn.vote_mlp(
                torch.cat(
                    [h_v, h_c, h_v * h_c, q_batch["flat_edge_feats"], q_batch["flat_stance_onehot"]],
                    dim=-1,
                )
            )
            raw_a = self.gnn.attn_score(vote_repr).squeeze(-1).clamp(-20.0, 20.0)
            exp_a = torch.exp(raw_a)
            sum_exp = torch.zeros(b_size, device=device, dtype=dtype).index_add(0, elec_idx, exp_a)
            attn_w = exp_a / sum_exp[elec_idx].clamp_min(1e-8)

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
            vote_summary = torch.cat([attn_sup.unsqueeze(-1), q_batch["elec_summaries"]], dim=-1)

            raw_gnn = torch.cat([z_attn, z_mean, h_cand_e, vote_summary], dim=-1)
            e_gnn = self.gnn_proj(raw_gnn)
            e_text = self.text_proj(q_batch["text_embs"])

            # Modality dropout during training prevents either branch from dominating
            if self.training and self.modality_dropout > 0.0:
                u = torch.rand(b_size, 1, device=device)
                drop_text = (u < self.modality_dropout * 0.5).float()
                drop_gnn = (
                    (u >= self.modality_dropout * 0.5) & (u < self.modality_dropout)
                ).float()
                e_text = e_text * (1.0 - drop_text)
                e_gnn = e_gnn * (1.0 - drop_gnn)

            fused = torch.cat([e_text, e_gnn, e_text * e_gnn, vote_summary], dim=-1)
            return self.joint_head(fused).squeeze(-1)

    return JointRoBERTaSignedGNN


def _attach_text_embeddings(packed_batches, emb_map, mean, std, device):
    import torch

    for q_batch in packed_batches.values():
        mat = np.vstack([emb_map[eid] for eid in q_batch["election_ids"]]).astype(np.float32)
        mat_norm = ((mat - mean) / std).astype(np.float32)
        q_batch["text_embs"] = torch.from_numpy(mat_norm).to(device)


def _eval_joint(model, torch_graphs, packed_eval, items):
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


def _fit_single_joint(
    joint_cls,
    node_in_dim: int,
    text_dim: int,
    torch_graphs,
    packed_train,
    packed_val,
    train_items,
    val_items,
    hidden_dim: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    epochs: int,
    seed: int,
    select_best: bool = True,
):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    device = next(iter(torch_graphs.values()))["x"].device
    model = joint_cls(
        node_in_dim=node_in_dim,
        text_dim=text_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
        modality_dropout=0.20,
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
            val_f1, val_probs, _ = _eval_joint(model, torch_graphs, packed_val, val_items)
            if val_f1 > best_f1:
                best_f1 = val_f1
                best_epoch = epoch
                best_val_probs = val_probs
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if select_best and best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, best_f1, best_epoch, best_val_probs


def run_joint_fusion_window(
    data_path: Path,
    window_label: str,
    window_index: int = 0,
    model_name: str = "roberta-base",
    roberta_epochs: int = 3,
    oof_epochs: int = 2,
    learning_rate: float = 2e-5,
    batch_size: int = 16,
    max_length: int = 512,
    gradient_accumulation: int = 1,
    gnn_epochs: int = 40,
    gnn_lr: float = 1.5e-3,
    hidden_dim: int = 64,
    seeds: tuple[int, ...] = (7, 17, 27),
    bootstrap: int = 500,
):
    """Run leak-free Intermediate Embedding-Concat Fusion ([h_RoBERTa || h_SignedGNN])."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_base = 7 + window_index * 100

    # 1. Load text samples for RoBERTa embedding extraction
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
    elections_text = build_elections(frame)
    windows_map = {w.label: w for w in protocol_windows("all")}
    window = windows_map[window_label]
    samples = build_samples(elections_text, [window])

    tr_text = [s for s in samples if s.split == "train"]
    va_text = [s for s in samples if s.split == "validation"]
    te_text = [s for s in samples if s.split == "test"]

    print(f"[{window_label}] Phase 1: Extracting 3-fold OOF Train + Val RoBERTa embeddings...", flush=True)
    tr_emb_map, va_emb_map, best_rob_ep, rob_val_f1 = _extract_oof_and_target_embeddings(
        train_samples=tr_text,
        target_samples=va_text,
        model_name=model_name,
        device=device,
        epochs=roberta_epochs,
        oof_epochs=oof_epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        max_length=max_length,
        gradient_accumulation=gradient_accumulation,
        warmup_ratio=0.1,
        seed=seed_base,
        select_epoch=True,
        n_folds=3,
    )

    print(f"[{window_label}] Phase 2: Extracting 3-fold OOF Train+Val + Test RoBERTa embeddings (best_ep={best_rob_ep})...", flush=True)
    fit_emb_map, te_emb_map, _, _ = _extract_oof_and_target_embeddings(
        train_samples=tr_text + va_text,
        target_samples=te_text,
        model_name=model_name,
        device=device,
        epochs=best_rob_ep,
        oof_epochs=oof_epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        max_length=max_length,
        gradient_accumulation=gradient_accumulation,
        warmup_ratio=0.1,
        seed=seed_base + 50,
        select_epoch=False,
        fixed_epochs=best_rob_ep,
        n_folds=3,
    )

    # 2. Load temporal Signed GNN graphs & pack batches
    n_nodes, quarterly_graphs, gnn_elections = build_temporal_gnn_dataset(data_path)
    by_split = _prepare_window_items(gnn_elections, window)
    train_items = [x for x in by_split["train"] if x["election_id"] in tr_emb_map]
    val_items = [x for x in by_split["validation"] if x["election_id"] in va_emb_map]
    test_items = [x for x in by_split["test"] if x["election_id"] in te_emb_map]
    fit_items = [x for x in (by_split["train"] + by_split["validation"]) if x["election_id"] in fit_emb_map]

    packed_train = _pack_quarter_batches(train_items, device)
    packed_val = _pack_quarter_batches(val_items, device)
    packed_fit = _pack_quarter_batches(fit_items, device)
    packed_test = _pack_quarter_batches(test_items, device)

    # Standardize text embeddings strictly using training split stats
    tr_mat = np.vstack([tr_emb_map[x["election_id"]] for x in train_items])
    mu_tr = tr_mat.mean(axis=0, keepdims=True)
    sd_tr = np.where(tr_mat.std(axis=0, keepdims=True) < 1e-6, 1.0, tr_mat.std(axis=0, keepdims=True))
    _attach_text_embeddings(packed_train, tr_emb_map, mu_tr, sd_tr, device)
    _attach_text_embeddings(packed_val, va_emb_map, mu_tr, sd_tr, device)

    fit_mat = np.vstack([fit_emb_map[x["election_id"]] for x in fit_items])
    mu_fit = fit_mat.mean(axis=0, keepdims=True)
    sd_fit = np.where(fit_mat.std(axis=0, keepdims=True) < 1e-6, 1.0, fit_mat.std(axis=0, keepdims=True))
    _attach_text_embeddings(packed_fit, fit_emb_map, mu_fit, sd_fit, device)
    _attach_text_embeddings(packed_test, te_emb_map, mu_fit, sd_fit, device)

    node_in_dim = next(iter(quarterly_graphs.values()))["x"].shape[1]
    text_dim = tr_mat.shape[1]
    joint_cls = _build_joint_model_class()

    # 3. Train Joint [h_RoBERTa || h_SignedGNN] (Phase 1: Train -> Val)
    torch_graphs_tr = _prepare_torch_graphs(
        quarterly_graphs, n_nodes, sorted(packed_train.keys()), device
    )
    val_prob_list = []
    best_epochs = []
    for s in seeds:
        _, _, best_ep, val_probs = _fit_single_joint(
            joint_cls,
            node_in_dim,
            text_dim,
            torch_graphs_tr,
            packed_train,
            packed_val,
            train_items,
            val_items,
            hidden_dim=hidden_dim,
            dropout=0.30,
            lr=gnn_lr,
            weight_decay=2e-2,
            epochs=gnn_epochs,
            seed=s,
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

    # 4. Refit Joint [h_RoBERTa || h_SignedGNN] (Phase 2: Train+Val -> Test)
    torch_graphs_fit = _prepare_torch_graphs(
        quarterly_graphs, n_nodes, sorted(packed_fit.keys()), device
    )
    test_prob_list = []
    for s in seeds:
        final_model, _, _, _ = _fit_single_joint(
            joint_cls,
            node_in_dim,
            text_dim,
            torch_graphs_fit,
            packed_fit,
            None,
            fit_items,
            None,
            hidden_dim=hidden_dim,
            dropout=0.30,
            lr=gnn_lr,
            weight_decay=2e-2,
            epochs=max(selected_epoch, 6),
            seed=s + 100,
            select_best=False,
        )
        _, test_probs, _ = _eval_joint(final_model, torch_graphs_fit, packed_test, test_items)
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
        "model": "joint_roberta_gnn",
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
                "model": "joint_roberta_gnn",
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
                "model": "joint_roberta_gnn",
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
                "model": "joint_roberta_gnn",
                "val_macro_f1": round(val_macro_f1 * 100, 2),
                "test_macro_f1": round(macro_f1 * 100, 2),
                "selected_epoch": selected_epoch,
                "rob_val_f1": round(rob_val_f1 * 100, 2),
            }
        ),
        flush=True,
    )
    return row, test_preds, val_preds

"""Train and evaluate Task B baseline model families with Late Fusion stacking."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .protocol import LABELS


DEFAULT_C_VALUES = (0.01, 0.1, 1.0, 10.0)


def _prob_to_logit(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probs, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(clipped / (1.0 - clipped))


def vectorize_text(train_text, validation_text, test_text, max_features):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=max_features,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    train_matrix = vectorizer.fit_transform(train_text)
    validation_matrix = vectorizer.transform(validation_text)
    refit_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=max_features,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    fit_matrix = refit_vectorizer.fit_transform(train_text + validation_text)
    test_matrix = refit_vectorizer.transform(test_text)
    return train_matrix, validation_matrix, fit_matrix, test_matrix


def scale_numeric(train_values, validation_values, test_values):
    scaler = StandardScaler()
    train_matrix = csr_matrix(scaler.fit_transform(train_values))
    validation_matrix = csr_matrix(scaler.transform(validation_values))
    refit_scaler = StandardScaler()
    fit_values = np.vstack([train_values, validation_values])
    fit_matrix = csr_matrix(refit_scaler.fit_transform(fit_values))
    test_matrix = csr_matrix(refit_scaler.transform(test_values))
    return train_matrix, validation_matrix, fit_matrix, test_matrix


def logistic_model(c_value):
    return LogisticRegression(
        C=c_value,
        class_weight="balanced",
        max_iter=3000,
        solver="liblinear",
    )


def _positive_proba(model, matrix) -> np.ndarray:
    classes = list(model.classes_)
    pos_idx = classes.index(1)
    return model.predict_proba(matrix)[:, pos_idx]


def tune_and_predict(
    train_matrix,
    validation_matrix,
    fit_matrix,
    test_matrix,
    train_targets,
    validation_targets,
    fit_targets,
    c_values,
):
    best_score = -np.inf
    best_c = c_values[0]
    best_val_probs = None
    for c_value in c_values:
        model = logistic_model(c_value)
        model.fit(train_matrix, train_targets)
        val_probs = _positive_proba(model, validation_matrix)
        prediction = np.where(val_probs >= 0.5, 1, -1)
        score = f1_score(
            validation_targets,
            prediction,
            labels=LABELS,
            average="macro",
            zero_division=0,
        )
        if score > best_score:
            best_score = score
            best_c = c_value
            best_val_probs = val_probs
    final_model = logistic_model(best_c)
    final_model.fit(fit_matrix, fit_targets)
    test_probs = _positive_proba(final_model, test_matrix)
    test_pred = np.where(test_probs >= 0.5, 1, -1)
    return test_pred, test_probs, best_val_probs, best_c, float(best_score)


def _oof_numeric_probs(values: np.ndarray, targets: np.ndarray, c_value: float, seed: int) -> np.ndarray:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(targets), dtype=np.float64)
    for tr_idx, va_idx in skf.split(values, targets):
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(values[tr_idx])
        x_va = scaler.transform(values[va_idx])
        model = logistic_model(c_value)
        model.fit(x_tr, targets[tr_idx])
        oof[va_idx] = _positive_proba(model, x_va)
    return oof


def _oof_text_probs(texts: list[str], targets: np.ndarray, c_value: float, max_features: int, seed: int) -> np.ndarray:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(targets), dtype=np.float64)
    text_arr = np.asarray(texts, dtype=object)
    for tr_idx, va_idx in skf.split(np.zeros(len(targets)), targets):
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=max_features,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        x_tr = vec.fit_transform(text_arr[tr_idx].tolist())
        x_va = vec.transform(text_arr[va_idx].tolist())
        model = logistic_model(c_value)
        model.fit(x_tr, targets[tr_idx])
        oof[va_idx] = _positive_proba(model, x_va)
    return oof


def late_fusion_stack(
    train_prob_cols: list[np.ndarray],
    val_prob_cols: list[np.ndarray],
    fit_prob_cols: list[np.ndarray],
    test_prob_cols: list[np.ndarray],
    train_targets: np.ndarray,
    validation_targets: np.ndarray,
    fit_targets: np.ndarray,
    c_values,
):
    """Scale-safe Late Fusion stacking on calibrated base-model log-odds."""
    x_tr = np.column_stack([_prob_to_logit(col) for col in train_prob_cols])
    x_va = np.column_stack([_prob_to_logit(col) for col in val_prob_cols])
    x_fit = np.column_stack([_prob_to_logit(col) for col in fit_prob_cols])
    x_te = np.column_stack([_prob_to_logit(col) for col in test_prob_cols])
    matrices = scale_numeric(x_tr, x_va, x_te)
    # Use fit_prob_cols (OOF on train+val) for final refit rather than raw vstack
    refit_scaler = StandardScaler()
    fit_mat = csr_matrix(refit_scaler.fit_transform(x_fit))
    test_mat = csr_matrix(refit_scaler.transform(x_te))
    return tune_and_predict(
        matrices[0],
        matrices[1],
        fit_mat,
        test_mat,
        train_targets,
        validation_targets,
        fit_targets,
        c_values,
    )


def metric_row(
    model_name,
    window,
    samples,
    prediction,
    bootstrap_iterations,
    seed,
):
    actual = np.asarray([sample.outcome for sample in samples], dtype=int)
    prediction = np.asarray(prediction, dtype=int)
    score = f1_score(
        actual, prediction, labels=LABELS, average="macro", zero_division=0
    )
    precision, recall, class_f1, _ = precision_recall_fscore_support(
        actual, prediction, labels=LABELS, zero_division=0
    )
    rng = np.random.default_rng(seed)
    bootstrap = []
    if bootstrap_iterations > 0 and len(actual):
        for _ in range(bootstrap_iterations):
            indexes = rng.integers(0, len(actual), size=len(actual))
            bootstrap.append(
                f1_score(
                    actual[indexes],
                    prediction[indexes],
                    labels=LABELS,
                    average="macro",
                    zero_division=0,
                )
            )
    low, high = (
        tuple(float(value) for value in np.quantile(bootstrap, [0.025, 0.975]))
        if bootstrap
        else (np.nan, np.nan)
    )
    return {
        "window": window,
        "model": model_name,
        "macro_f1": float(score),
        "macro_f1_low": low,
        "macro_f1_high": high,
        "test_elections": len(actual),
        "rejected_test": int(np.count_nonzero(actual == -1)),
        "approved_test": int(np.count_nonzero(actual == 1)),
        "rejected_precision": float(precision[0]),
        "rejected_recall": float(recall[0]),
        "rejected_f1": float(class_f1[0]),
        "approved_precision": float(precision[1]),
        "approved_recall": float(recall[1]),
        "approved_f1": float(class_f1[1]),
    }


def _record_predictions(bucket, model_name, samples, preds, probs):
    for sample, pred, prob in zip(samples, preds, probs):
        bucket.append(
            {
                "window": sample.window,
                "model": model_name,
                "election_id": sample.election_id,
                "start": sample.start,
                "total_votes": sample.total_votes,
                "observed_votes": sample.observed_votes,
                "outcome": sample.outcome,
                "prediction": int(pred),
                "prob_approved": float(prob),
            }
        )


def run_protocol(
    samples,
    window,
    c_values,
    max_features,
    bootstrap_iterations,
    seed,
):
    train = [sample for sample in samples if sample.split == "train"]
    validation = [sample for sample in samples if sample.split == "validation"]
    test = [sample for sample in samples if sample.split == "test"]
    if not train or not validation or not test:
        raise ValueError(f"Window {window} does not have all chronological splits")

    train_targets = np.asarray([sample.outcome for sample in train])
    validation_targets = np.asarray([sample.outcome for sample in validation])
    fit_targets = np.concatenate([train_targets, validation_targets])
    rows = []
    test_preds_records = []
    val_preds_records = []

    # 1. Majority-class baseline
    train_majority = int(pd.Series(train_targets).mode().iloc[0])
    majority_prediction = np.full(len(test), train_majority, dtype=int)
    majority_prob = np.full(len(test), 1.0 if train_majority == 1 else 0.0, dtype=float)
    rows.append(
        metric_row(
            "majority_class",
            window,
            test,
            majority_prediction,
            bootstrap_iterations,
            seed,
        )
    )
    _record_predictions(test_preds_records, "majority_class", test, majority_prediction, majority_prob)

    # 2. Pure historical graph + Link Analysis (ZERO current vote signs)
    pure_g_train = np.vstack([sample.graph_features for sample in train])
    pure_g_val = np.vstack([sample.graph_features for sample in validation])
    pure_g_test = np.vstack([sample.graph_features for sample in test])
    pure_g_matrices = scale_numeric(pure_g_train, pure_g_val, pure_g_test)
    pg_pred, pg_test_prob, pg_val_prob, pg_c, pg_score = tune_and_predict(
        *pure_g_matrices, train_targets, validation_targets, fit_targets, c_values
    )
    row = metric_row(
        "pure_graph_only",
        window,
        test,
        pg_pred,
        bootstrap_iterations,
        seed + 1,
    )
    row.update(validation_macro_f1=pg_score, selected_c=pg_c)
    rows.append(row)
    _record_predictions(test_preds_records, "pure_graph_only", test, pg_pred, pg_test_prob)
    _record_predictions(
        val_preds_records,
        "pure_graph_only",
        validation,
        np.where(pg_val_prob >= 0.5, 1, -1),
        pg_val_prob,
    )

    # 3. Vote statistics (12 scale-invariant features, zero length leakage)
    vote_train = np.vstack([sample.vote_features for sample in train])
    vote_val = np.vstack([sample.vote_features for sample in validation])
    vote_test = np.vstack([sample.vote_features for sample in test])
    vote_matrices = scale_numeric(vote_train, vote_val, vote_test)
    vote_pred, vote_test_prob, vote_val_prob, vote_c, vote_score = tune_and_predict(
        *vote_matrices, train_targets, validation_targets, fit_targets, c_values
    )
    row = metric_row(
        "vote_statistics",
        window,
        test,
        vote_pred,
        bootstrap_iterations,
        seed + 2,
    )
    row.update(validation_macro_f1=vote_score, selected_c=vote_c)
    rows.append(row)
    _record_predictions(test_preds_records, "vote_statistics", test, vote_pred, vote_test_prob)
    _record_predictions(
        val_preds_records,
        "vote_statistics",
        validation,
        np.where(vote_val_prob >= 0.5, 1, -1),
        vote_val_prob,
    )

    # 4. TF-IDF text-only
    train_text = [sample.text for sample in train]
    val_text = [sample.text for sample in validation]
    test_text = [sample.text for sample in test]
    text_matrices = vectorize_text(train_text, val_text, test_text, max_features)
    text_pred, text_test_prob, text_val_prob, text_c, text_score = tune_and_predict(
        *text_matrices, train_targets, validation_targets, fit_targets, c_values
    )
    row = metric_row(
        "text_only", window, test, text_pred, bootstrap_iterations, seed + 3
    )
    row.update(validation_macro_f1=text_score, selected_c=text_c)
    rows.append(row)
    _record_predictions(test_preds_records, "text_only", test, text_pred, text_test_prob)
    _record_predictions(
        val_preds_records,
        "text_only",
        validation,
        np.where(text_val_prob >= 0.5, 1, -1),
        text_val_prob,
    )

    # 5. Vote + Link Analysis / Graph History (12 vote + 26 pure graph + 6 prestige-vote)
    pv_train = np.vstack([sample.prestige_vote_features for sample in train])
    pv_val = np.vstack([sample.prestige_vote_features for sample in validation])
    pv_test = np.vstack([sample.prestige_vote_features for sample in test])
    vg_train = np.hstack([vote_train, pure_g_train, pv_train])
    vg_val = np.hstack([vote_val, pure_g_val, pv_val])
    vg_test = np.hstack([vote_test, pure_g_test, pv_test])
    vg_matrices = scale_numeric(vg_train, vg_val, vg_test)
    vg_pred, vg_test_prob, vg_val_prob, vg_c, vg_score = tune_and_predict(
        *vg_matrices, train_targets, validation_targets, fit_targets, c_values
    )
    row = metric_row(
        "vote_and_graph",
        window,
        test,
        vg_pred,
        bootstrap_iterations,
        seed + 4,
    )
    row.update(validation_macro_f1=vg_score, selected_c=vg_c)
    rows.append(row)
    _record_predictions(test_preds_records, "vote_and_graph", test, vg_pred, vg_test_prob)
    _record_predictions(
        val_preds_records,
        "vote_and_graph",
        validation,
        np.where(vg_val_prob >= 0.5, 1, -1),
        vg_val_prob,
    )

    # 6. Text + Graph via Late Fusion Stacking (fixes early-fusion scale collapse!)
    text_oof_tr = _oof_text_probs(train_text, train_targets, text_c, max_features, seed)
    text_oof_fit = _oof_text_probs(
        train_text + val_text, fit_targets, text_c, max_features, seed + 10
    )
    vg_oof_tr = _oof_numeric_probs(vg_train, train_targets, vg_c, seed)
    vg_oof_fit = _oof_numeric_probs(
        np.vstack([vg_train, vg_val]), fit_targets, vg_c, seed + 10
    )
    vote_oof_tr = _oof_numeric_probs(vote_train, train_targets, vote_c, seed)
    vote_oof_fit = _oof_numeric_probs(
        np.vstack([vote_train, vote_val]), fit_targets, vote_c, seed + 10
    )

    comb_pred, comb_test_prob, comb_val_prob, comb_c, comb_score = late_fusion_stack(
        [text_oof_tr, vg_oof_tr, vote_oof_tr],
        [text_val_prob, vg_val_prob, vote_val_prob],
        [text_oof_fit, vg_oof_fit, vote_oof_fit],
        [text_test_prob, vg_test_prob, vote_test_prob],
        train_targets,
        validation_targets,
        fit_targets,
        c_values,
    )
    row = metric_row(
        "text_and_graph",
        window,
        test,
        comb_pred,
        bootstrap_iterations,
        seed + 5,
    )
    row.update(validation_macro_f1=comb_score, selected_c=comb_c)
    rows.append(row)
    _record_predictions(test_preds_records, "text_and_graph", test, comb_pred, comb_test_prob)
    _record_predictions(
        val_preds_records,
        "text_and_graph",
        validation,
        np.where(comb_val_prob >= 0.5, 1, -1),
        comb_val_prob,
    )

    for row in rows:
        row["train_elections"] = len(train)
        row["validation_elections"] = len(validation)
    return (
        pd.DataFrame(rows),
        pd.DataFrame(test_preds_records),
        pd.DataFrame(val_preds_records),
    )

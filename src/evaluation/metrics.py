"""Comprehensive binary evaluation metrics, probability calibration, and error analysis.

Implemented with exact vectorized NumPy formulations (no Cython pairwise-distance
DLL dependency) so evaluation runs deterministically across strict Windows
Application Control environments and Linux containers alike.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[int, int, int, int]:
    """Return (tn, fp, fn, tp)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tp = int(np.sum((yt == 1) & (yp == 1)))
    return tn, fp, fn, tp


def roc_curve_np(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact ROC curve (FPR, TPR) handling ties cleanly."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-ys, kind="mergesort")
    yt_sorted = yt[order]
    ys_sorted = ys[order]
    distinct = np.where(np.diff(ys_sorted))[0]
    thresh_idx = np.r_[distinct, len(yt_sorted) - 1]
    tps = np.cumsum(yt_sorted)[thresh_idx]
    fps = (1 + thresh_idx) - tps
    total_pos = max(int(yt.sum()), 1)
    total_neg = max(int((yt == 0).sum()), 1)
    tpr = np.r_[0.0, tps / total_pos]
    fpr = np.r_[0.0, fps / total_neg]
    return fpr, tpr


def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact trapezoidal ROC-AUC."""
    yt = np.asarray(y_true, dtype=np.int64)
    if len(np.unique(yt)) < 2:
        return 0.5
    fpr, tpr = roc_curve_np(yt, y_score)
    return float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))


def pr_curve_np(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact Precision-Recall curve and Average Precision (PR-AUC)."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    if yt.sum() == 0:
        return np.array([0.0, 1.0]), np.array([1.0, 0.0]), 0.0
    order = np.argsort(-ys, kind="mergesort")
    yt_sorted = yt[order]
    ys_sorted = ys[order]
    distinct = np.where(np.diff(ys_sorted))[0]
    thresh_idx = np.r_[distinct, len(yt_sorted) - 1]
    tps = np.cumsum(yt_sorted)[thresh_idx]
    fps = (1 + thresh_idx) - tps
    precision = tps / np.maximum(tps + fps, 1)
    recall = tps / max(int(yt.sum()), 1)
    # Append (recall=0, precision=1) matching sklearn average_precision_score step sum
    rec_full = np.r_[0.0, recall]
    prec_full = np.r_[1.0, precision]
    ap = float(np.sum(np.diff(rec_full) * precision))
    return rec_full, prec_full, ap


def fit_temperature_scaling(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit post-hoc temperature scalar T > 0 on validation logits via golden-section search."""
    logits_arr = np.asarray(logits, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.float64)

    def nll(temp: float) -> float:
        probs = np.clip(sigmoid_np(logits_arr / temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(labels_arr * np.log(probs) + (1.0 - labels_arr) * np.log(1.0 - probs)))

    a, b = 0.25, 6.0
    gr = (np.sqrt(5.0) - 1.0) / 2.0
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = nll(c), nll(d)
    for _ in range(48):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = nll(d)
    return float(round((a + b) / 2.0, 4))


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    t = max(float(temperature), 0.1)
    return sigmoid_np(np.asarray(logits, dtype=np.float64) / t)


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Tuple[float, List[Dict]]:
    """Compute ECE and reliability curve bins."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: List[Dict] = []
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        conf = float(y_prob[mask].mean())
        acc = float(y_true[mask].mean())
        ece += (count / max(n, 1)) * abs(acc - conf)
        bins_out.append({
            "bin_start": round(float(lo), 2),
            "bin_end": round(float(hi), 2),
            "mean_confidence": round(conf, 4),
            "empirical_positive_rate": round(acc, 4),
            "count": count,
        })
    return round(float(ece), 4), bins_out


def downsample_curve(xs: np.ndarray, ys: np.ndarray, max_points: int = 80) -> List[Dict]:
    if len(xs) <= max_points:
        idxs = np.arange(len(xs))
    else:
        idxs = np.linspace(0, len(xs) - 1, max_points).astype(int)
    return [{"x": round(float(xs[i]), 4), "y": round(float(ys[i]), 4)} for i in idxs]


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    include_curves: bool = False,
) -> Dict:
    """Compute full suite of classification, calibration, and diagnostic metrics."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pred = (yp >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_counts(yt, pred)
    n = max(len(yt), 1)
    acc = (tn + tp) / n
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    bal_acc = 0.5 * (rec + spec)
    f1 = (2.0 * prec * rec) / max(prec + rec, 1e-12) if (prec + rec) > 0 else 0.0
    denom_mcc = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = float((tp * tn - fp * fn) / denom_mcc) if denom_mcc > 0 else 0.0

    brier = float(np.mean((yp - yt.astype(np.float64)) ** 2))
    logloss = float(-np.mean(yt * np.log(yp) + (1 - yt) * np.log(1.0 - yp)))
    both_classes = len(np.unique(yt)) == 2
    roc_auc = roc_auc_score_np(yt, yp) if both_classes else 0.5
    rec_c, prec_c, pr_auc = pr_curve_np(yt, yp) if both_classes else (np.array([0.0, 1.0]), np.array([1.0, 0.0]), 0.5)
    ece, cal_bins = expected_calibration_error(yt, yp, n_bins=10)

    out: Dict = {
        "n_samples": int(len(yt)),
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(acc), 4),
        "balanced_accuracy": round(float(bal_acc) if both_classes else float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "sensitivity": round(float(rec), 4),
        "specificity": round(float(spec), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "mcc": round(float(mcc), 4),
        "brier_score": round(brier, 4),
        "log_loss": round(logloss, 4),
        "ece": ece,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "false_positive_rate": round(float(fp / max(fp + tn, 1)), 4),
        "false_negative_rate": round(float(fn / max(fn + tp, 1)), 4),
    }

    if include_curves and both_classes:
        fpr, tpr = roc_curve_np(yt, yp)
        out["roc_curve"] = downsample_curve(fpr, tpr, max_points=65)
        out["pr_curve"] = downsample_curve(rec_c, prec_c, max_points=65)
        out["calibration_curve"] = cal_bins

    return out


def analyze_errors(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    top_k: int = 12,
) -> Dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    fp_idx = np.where((y_true == 0) & (y_pred == 1))[0]
    fn_idx = np.where((y_true == 1) & (y_pred == 0))[0]
    fp_sorted = fp_idx[np.argsort(-y_prob[fp_idx])][:top_k]
    fn_sorted = fn_idx[np.argsort(y_prob[fn_idx])][:top_k]

    return {
        "total_fp": int(len(fp_idx)),
        "total_fn": int(len(fn_idx)),
        "fp_mean_prob": round(float(y_prob[fp_idx].mean()), 4) if len(fp_idx) else 0.0,
        "fn_mean_prob": round(float(y_prob[fn_idx].mean()), 4) if len(fn_idx) else 0.0,
        "top_fp_indices": [int(i) for i in fp_sorted],
        "top_fp_probs": [round(float(y_prob[i]), 4) for i in fp_sorted],
        "top_fn_indices": [int(i) for i in fn_sorted],
        "top_fn_probs": [round(float(y_prob[i]), 4) for i in fn_sorted],
    }


def composite_selection_score(metrics: Dict) -> float:
    return round(
        0.30 * float(metrics.get("roc_auc", 0.0))
        + 0.20 * float(metrics.get("pr_auc", 0.0))
        + 0.20 * float(metrics.get("f1", 0.0))
        + 0.15 * float(metrics.get("balanced_accuracy", 0.0))
        + 0.15 * max(0.0, 1.0 - float(metrics.get("brier_score", 1.0))),
        4,
    )

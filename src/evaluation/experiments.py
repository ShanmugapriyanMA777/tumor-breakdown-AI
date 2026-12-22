"""Research-grade experiment suite (Experiments 1–10) & ensemble optimizer for HistoVision AI.

Never fabricates metrics: every reported number is computed directly from real
PyTorch model checkpoints evaluated on real PatchCamelyon (PCam) and PathMNIST images.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.architectures.factory import build_model
from src.config import get_device, load_config, resolve_path, set_seed
from src.evaluation.metrics import (
    analyze_errors,
    apply_temperature,
    composite_selection_score,
    compute_binary_metrics,
    roc_auc_score_np,
    sigmoid_np,
)
from src.explainability.xai import (
    _extract_cam_pair,
    _to_tensor,
    compare_attributions,
    map_statistics,
    overlay_heatmap,
)
from src.preprocessing.dataset import (
    PCamIndexedDataset,
    build_transforms,
    load_pathmnist_binary_subset,
    load_split_arrays,
)
from src.quality_assessment.image_quality import assess_image_quality, degrade_image
from src.training.trainer import predict_logits, train_and_evaluate_model
from src.uncertainty.estimator import estimate_uncertainty


def _load_trained_model(ckpt_path: Path, device: torch.device):
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(payload["arch_id"], pretrained=False)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, payload


def build_and_evaluate_ensemble(
    model_results: List[Dict],
    experiments_dir: Path,
    ensemble_dir: Path,
    top_k: int = 3,
) -> Dict:
    """Optimize soft-voting and validation-weighted ensemble from saved OOF/val predictions."""
    ensemble_dir.mkdir(parents=True, exist_ok=True)
    # Exclude baseline CNN and non-architecture ablation runs
    candidates = [r for r in model_results if r["arch_id"] != "baseline_cnn"]
    candidates.sort(key=lambda r: r.get("val_composite_score", r["composite_selection_score"]), reverse=True)
    selected = candidates[: min(top_k, len(candidates))]

    val_probs_list, test_probs_list = [], []
    val_y, test_y = None, None
    val_scores = []

    for r in selected:
        npz = np.load(experiments_dir / f"{r['tag']}_preds.npz")
        val_probs_list.append(npz["val_probs_cal"])
        test_probs_list.append(npz["test_probs_cal"])
        val_y = npz["val_labels"]
        test_y = npz["test_labels"]
        val_scores.append(max(r.get("val_composite_score", 0.5) - 0.5, 0.01))

    # 1. Uniform Soft Voting
    soft_val = np.mean(np.vstack(val_probs_list), axis=0)
    soft_test = np.mean(np.vstack(test_probs_list), axis=0)
    soft_val_m = compute_binary_metrics(val_y, soft_val, include_curves=True)
    soft_test_m = compute_binary_metrics(test_y, soft_test, include_curves=True)

    # 2. Validation-based weighted probability averaging (grid search over simplex for 3 models)
    weights = np.array(val_scores, dtype=np.float64)
    weights = weights / weights.sum()

    best_w = weights.copy()
    best_score = composite_selection_score(soft_val_m)
    if len(selected) == 3:
        rng = np.random.default_rng(42)
        for _ in range(250):
            cand_w = rng.dirichlet(np.ones(3) * 2.0)
            p_v = np.tensordot(cand_w, np.vstack(val_probs_list), axes=1)
            sc = composite_selection_score(compute_binary_metrics(val_y, p_v))
            if sc > best_score:
                best_score = sc
                best_w = cand_w
    elif len(selected) == 2:
        for w0 in np.linspace(0.2, 0.8, 13):
            cand_w = np.array([w0, 1.0 - w0])
            p_v = np.tensordot(cand_w, np.vstack(val_probs_list), axes=1)
            sc = composite_selection_score(compute_binary_metrics(val_y, p_v))
            if sc > best_score:
                best_score = sc
                best_w = cand_w

    best_w = best_w / best_w.sum()
    weighted_val = np.tensordot(best_w, np.vstack(val_probs_list), axes=1)
    weighted_test = np.tensordot(best_w, np.vstack(test_probs_list), axes=1)
    w_val_m = compute_binary_metrics(val_y, weighted_val, include_curves=True)
    w_test_m = compute_binary_metrics(test_y, weighted_test, include_curves=True)

    members = [
        {
            "id": r["tag"],
            "model_name": r["model_name"],
            "arch_id": r["arch_id"],
            "weight": round(float(w), 4),
            "val_roc_auc": r["val_metrics"]["roc_auc"],
            "test_roc_auc": r["test_metrics"]["roc_auc"],
        }
        for r, w in zip(selected, best_w)
    ]

    ens_config = {
        "name": f"Weighted Ensemble (Top-{len(selected)})",
        "method": "validation_weighted_probability_average",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "members": members,
        "val_metrics": w_val_m,
        "test_metrics": w_test_m,
        "soft_voting": {
            "val_metrics": soft_val_m,
            "test_metrics": soft_test_m,
        },
        "composite_selection_score": composite_selection_score(w_test_m),
        "error_analysis": analyze_errors(test_y, weighted_test, threshold=0.5, top_k=10),
    }

    (ensemble_dir / "ensemble_config.json").write_text(json.dumps(ens_config, indent=2), encoding="utf-8")
    np.savez_compressed(
        experiments_dir / "ensemble_preds.npz",
        val_labels=val_y,
        val_probs_cal=weighted_val,
        test_labels=test_y,
        test_probs_cal=weighted_test,
    )
    return ens_config


def run_xai_comparison_experiment(
    model_ckpt: Path,
    test_imgs: np.ndarray,
    test_labels: np.ndarray,
    device: torch.device,
    out_dir: Path,
    n_samples: int = 24,
) -> Dict:
    """Experiment 5: Quantitative Grad-CAM vs Grad-CAM++ localization comparison."""
    model, payload = _load_trained_model(model_ckpt, device)
    input_size = int(payload["input_size"])
    pos_idx = np.where(test_labels == 1)[0][:n_samples]

    pearsons, ious, gc_center, pp_center, gc_area, pp_area = [], [], [], [], [], []
    for idx in pos_idx:
        pil = Image.fromarray(test_imgs[idx], mode="RGB")
        x = _to_tensor(pil, input_size, device)
        gc_map, pp_map, _ = _extract_cam_pair(model, x, target_class=1, out_size=(96, 96))
        cmp = compare_attributions(gc_map, pp_map)
        s_gc = map_statistics(gc_map)
        s_pp = map_statistics(pp_map)
        pearsons.append(cmp["pearson_correlation"])
        ious.append(cmp["top25_iou"])
        gc_center.append(s_gc["center_32x32_energy_fraction"])
        pp_center.append(s_pp["center_32x32_energy_fraction"])
        gc_area.append(s_gc["high_salience_area_fraction"])
        pp_area.append(s_pp["high_salience_area_fraction"])

    # Save a sample visual comparison figure
    fig, axes = plt.subplots(3, 4, figsize=(9.5, 7.2))
    for row in range(3):
        rgb = test_imgs[pos_idx[row]]
        pil = Image.fromarray(rgb, mode="RGB")
        x = _to_tensor(pil, input_size, device)
        gc_map, pp_map, prob = _extract_cam_pair(model, x, target_class=1, out_size=(96, 96))
        gc_raw, gc_ov = overlay_heatmap(rgb, gc_map, alpha=0.48)
        _, pp_ov = overlay_heatmap(rgb, pp_map, alpha=0.48)
        axes[row, 0].imshow(rgb); axes[row, 0].set_title(f"Original (p={prob:.2f})", fontsize=9)
        axes[row, 1].imshow(gc_raw); axes[row, 1].set_title("Grad-CAM Map", fontsize=9)
        axes[row, 2].imshow(gc_ov); axes[row, 2].set_title("Grad-CAM Overlay", fontsize=9)
        axes[row, 3].imshow(pp_ov); axes[row, 3].set_title("Grad-CAM++ Overlay", fontsize=9)
        for c in range(4):
            axes[row, c].axis("off")
    fig.suptitle(f"Experiment 5: Grad-CAM vs Grad-CAM++ ({payload['model_name']}, Tumor Patches)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "exp5_gradcam_comparison.png", dpi=140)
    plt.close(fig)

    return {
        "model_evaluated": payload["model_name"],
        "n_tumor_patches": int(len(pos_idx)),
        "mean_pearson_r": round(float(np.mean(pearsons)), 4),
        "std_pearson_r": round(float(np.std(pearsons)), 4),
        "mean_top25_iou": round(float(np.mean(ious)), 4),
        "gradcam_center_energy_mean": round(float(np.mean(gc_center)), 4),
        "gradcam_plus_center_energy_mean": round(float(np.mean(pp_center)), 4),
        "gradcam_high_salience_area_mean": round(float(np.mean(gc_area)), 4),
        "gradcam_plus_high_salience_area_mean": round(float(np.mean(pp_area)), 4),
        "note": "Attribution maps are model-attribution visualizations, not biological tumour boundaries.",
    }


def run_degradation_experiment(
    model_ckpt: Path,
    test_imgs: np.ndarray,
    test_labels: np.ndarray,
    device: torch.device,
    out_dir: Path,
    n_samples: int = 300,
) -> Dict:
    """Experiment 6: Robustness under image quality degradation."""
    model, payload = _load_trained_model(model_ckpt, device)
    input_size = int(payload["input_size"])
    temperature = float(payload.get("temperature", 1.0))
    eval_tf = build_transforms(input_size=input_size, is_train=False)

    imgs = test_imgs[:n_samples]
    lbls = test_labels[:n_samples]

    def eval_arr(arr: np.ndarray) -> Dict:
        ds = PCamIndexedDataset(arr, lbls, transform=eval_tf)
        loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
        logits, y = predict_logits(model, loader, device)
        probs = apply_temperature(logits, temperature)
        return compute_binary_metrics(y, probs, include_curves=False)

    baseline_m = eval_arr(imgs)
    conditions = [
        ("clean", 0.0, baseline_m),
    ]
    modes = ["gaussian_blur", "brightness_shift", "low_contrast", "gaussian_noise", "jpeg_compression"]
    rows = [{"mode": "clean", "severity": 0.0, "accuracy": baseline_m["accuracy"], "roc_auc": baseline_m["roc_auc"], "f1": baseline_m["f1"], "brier_score": baseline_m["brier_score"]}]
    for mode in modes:
        for sev in (0.35, 0.70):
            deg = np.stack([degrade_image(im, mode=mode, severity=sev) for im in imgs], axis=0)
            m = eval_arr(deg)
            rows.append({
                "mode": mode,
                "severity": sev,
                "accuracy": m["accuracy"],
                "roc_auc": m["roc_auc"],
                "f1": m["f1"],
                "brier_score": m["brier_score"],
                "auc_drop": round(baseline_m["roc_auc"] - m["roc_auc"], 4),
            })

    # Plot degradation bar chart
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    labels_x = ["Clean"] + [f"{r['mode'].replace('_', ' ').title()}\n({r['severity']})" for r in rows[1:]]
    aucs = [r["roc_auc"] for r in rows]
    colors = ["#0F766E"] + ["#64748B" if r["severity"] == 0.35 else "#B91C1C" for r in rows[1:]]
    ax.bar(np.arange(len(rows)), aucs, color=colors, width=0.68)
    ax.set_xticks(np.arange(len(rows)))
    ax.set_xticklabels(labels_x, rotation=28, ha="right", fontsize=8)
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("Test ROC-AUC")
    ax.set_title(f"Experiment 6: Robustness Under Image Degradation ({payload['model_name']}, n={n_samples})")
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.7)
    fig.tight_layout()
    fig.savefig(out_dir / "exp6_degradation_robustness.png", dpi=140)
    plt.close(fig)

    return {"model_evaluated": payload["model_name"], "n_samples": n_samples, "results": rows}


def run_uncertainty_experiment(
    model_ckpt: Path,
    test_imgs: np.ndarray,
    test_labels: np.ndarray,
    device: torch.device,
    n_samples: int = 160,
) -> Dict:
    """Experiment 7: Uncertainty & selective-prediction error detection."""
    model, payload = _load_trained_model(model_ckpt, device)
    input_size = int(payload["input_size"])
    temperature = float(payload.get("temperature", 1.0))

    u_scores, errors, entropies, stds = [], [], [], []
    is_uncertain_flags = []
    for i in range(min(n_samples, len(test_imgs))):
        pil = Image.fromarray(test_imgs[i], mode="RGB")
        u = estimate_uncertainty(
            model, pil, input_size, device,
            temperature=temperature, mc_passes=6, tta_passes=5,
        )
        pred = 1 if u["combined_probability"] >= 0.5 else 0
        err = 1 if pred != int(test_labels[i]) else 0
        u_scores.append(u["uncertainty_score"])
        entropies.append(u["predictive_entropy"])
        stds.append(u["prediction_std"])
        errors.append(err)
        is_uncertain_flags.append(bool(u["is_uncertain"]))

    u_arr = np.array(u_scores)
    e_arr = np.array(errors)
    unc_mask = np.array(is_uncertain_flags)
    error_auroc = roc_auc_score_np(e_arr, u_arr) if len(np.unique(e_arr)) == 2 else 0.5
    acc_all = float(1.0 - e_arr.mean())
    acc_retained = float(1.0 - e_arr[~unc_mask].mean()) if (~unc_mask).any() else acc_all
    acc_flagged = float(1.0 - e_arr[unc_mask].mean()) if unc_mask.any() else 0.0

    return {
        "model_evaluated": payload["model_name"],
        "n_samples": int(len(e_arr)),
        "temperature_T": round(temperature, 4),
        "uncertainty_error_detection_auroc": round(error_auroc, 4),
        "mean_uncertainty_correct": round(float(u_arr[e_arr == 0].mean()), 4) if (e_arr == 0).any() else 0.0,
        "mean_uncertainty_error": round(float(u_arr[e_arr == 1].mean()), 4) if (e_arr == 1).any() else 0.0,
        "flagged_for_review_count": int(unc_mask.sum()),
        "flagged_for_review_rate": round(float(unc_mask.mean()), 4),
        "accuracy_all": round(acc_all, 4),
        "accuracy_confident_subset": round(acc_retained, 4),
        "accuracy_flagged_subset": round(acc_flagged, 4),
        "uncalibrated_brier": payload["test_metrics"].get("brier_score"),
        "note": "Selective triage abstaining on high-uncertainty samples demonstrates risk-coverage tradeoff.",
    }


def run_external_dataset_experiment(
    model_ckpt: Path,
    pathmnist_npz: Path,
    device: torch.device,
    max_samples: int = 800,
    pathmnist_h5: Optional[Path] = None,
) -> Dict:
    """Experiment 8: External cross-organ OOD evaluation on PathMNIST (colorectal)."""
    ext_imgs, ext_lbls, ext_info = None, None, None
    if pathmnist_h5 is not None and pathmnist_h5.exists():
        import h5py
        with h5py.File(pathmnist_h5, "r") as hf:
            ext_imgs = hf["images"][:]
            ext_lbls = hf["labels"][:].astype(np.int64)
        ext_info = {
            "dataset": "PathMNIST (MedMNIST v2 / NCT-CRC-HE-100K, test split)",
            "domain_shift": "Colorectal adenocarcinoma (224x224 downsampled to 96x96) vs PCam lymph node breast metastasis (native 96x96)",
            "positive_mapping": "Class 8: colorectal adenocarcinoma epithelium (TUM)",
            "negative_mapping": "Classes 3 (lymphocytes, LYM) and 6 (normal colon mucosa, NORM)",
            "total_samples": int(len(ext_lbls)),
            "positive_count": int(ext_lbls.sum()),
            "negative_count": int((ext_lbls == 0).sum()),
        }
    elif pathmnist_npz.exists():
        ext_imgs, ext_lbls, ext_info = load_pathmnist_binary_subset(pathmnist_npz, max_samples=max_samples, seed=42)
    else:
        return {"status": "skipped", "reason": f"PathMNIST file not found at {pathmnist_h5 or pathmnist_npz}"}
    model, payload = _load_trained_model(model_ckpt, device)
    input_size = int(payload["input_size"])
    temperature = float(payload.get("temperature", 1.0))

    eval_tf = build_transforms(input_size=input_size, is_train=False)
    ds = PCamIndexedDataset(ext_imgs, ext_lbls, transform=eval_tf)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    logits, y = predict_logits(model, loader, device)
    probs = apply_temperature(logits, temperature)
    metrics = compute_binary_metrics(y, probs, include_curves=True)

    return {
        "status": "completed",
        "model_evaluated": payload["model_name"],
        "dataset_info": ext_info,
        "metrics": metrics,
        "domain_shift_interpretation": (
            "Zero-shot cross-organ evaluation (lymph-node breast metastasis -> colorectal adenocarcinoma "
            "patches resized to 96x96). Performance drops relative to in-distribution PCam quantify "
            "histopathology domain shift across organ type, stain protocol, and resolution."
        ),
    }


def generate_comparison_figures(
    model_results: List[Dict],
    ensemble_cfg: Dict,
    figures_dir: Path,
) -> None:
    """Render publication-grade ROC, calibration, model comparison, and latency charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})

    # 1. Model Comparison Bar Chart (Accuracy, F1, ROC-AUC, PR-AUC)
    entries = [(r["model_name"], r["test_metrics"]) for r in model_results]
    entries.append(("Ensemble", ensemble_cfg["test_metrics"]))

    names = [e[0] for e in entries]
    x = np.arange(len(names))
    w = 0.2
    fig, ax = plt.subplots(figsize=(11.0, 4.6))
    for i, (metric, label, color) in enumerate([
        ("accuracy", "Accuracy", "#334155"),
        ("f1", "F1-Score", "#0F766E"),
        ("roc_auc", "ROC-AUC", "#0369A1"),
        ("pr_auc", "PR-AUC", "#B45309"),
    ]):
        vals = [e[1][metric] for e in entries]
        ax.bar(x + (i - 1.5) * w, vals, w, label=label, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=9)
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("Score")
    ax.set_title("Official PCam Held-Out Test Comparison Across Architectures & Ensemble")
    ax.legend(frameon=False, ncol=4)
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.7)
    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison_metrics.png", dpi=150)
    plt.close(fig)

    # 2. Combined ROC Curves
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    palette = ["#64748B", "#0F766E", "#0369A1", "#B45309", "#BE123C", "#15803D", "#4338CA", "#111827"]
    for i, (name, m) in enumerate(entries):
        pts = m.get("roc_curve", [])
        if not pts:
            continue
        xs = [p["x"] for p in pts]
        ys = [p["y"] for p in pts]
        lw = 2.4 if name == "Ensemble" else 1.5
        ax.plot(xs, ys, label=f"{name} (AUC {m['roc_auc']:.3f})", color=palette[i % len(palette)], linewidth=lw)
    ax.plot([0, 1], [0, 1], "--", color="#94A3B8", linewidth=1.0)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Official PCam Test Split")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(color="#E2E8F0", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(figures_dir / "roc_curves.png", dpi=150)
    plt.close(fig)

    # 3. Calibration Curve (Best single model vs Ensemble)
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    ax.plot([0, 1], [0, 1], "--", color="#94A3B8", linewidth=1.1, label="Perfect Calibration")
    for name, m, color in [
        ("Best Single", max([e for e in entries if e[0] != "Ensemble"], key=lambda t: t[1]["roc_auc"])[1], "#0369A1"),
        ("Weighted Ensemble", ensemble_cfg["test_metrics"], "#0F766E"),
    ]:
        cb = m.get("calibration_curve", [])
        if cb:
            ax.plot([b["mean_confidence"] for b in cb], [b["empirical_positive_rate"] for b in cb],
                    "o-", color=color, linewidth=1.8, markersize=5,
                    label=f"{name} (ECE={m['ece']:.3f}, Brier={m['brier_score']:.3f})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Empirical Positive Fraction")
    ax.set_title("Reliability Diagram (Temperature-Calibrated)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(color="#E2E8F0", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(figures_dir / "calibration_curve.png", dpi=150)
    plt.close(fig)

    # 4. Efficiency / Inference Speed vs ROC-AUC
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for r in model_results:
        ms = r["inference_ms_per_image"]
        auc = r["test_metrics"]["roc_auc"]
        params_m = r["parameters"]["total"] / 1e6
        ax.scatter(ms, auc, s=max(40, params_m * 16), alpha=0.8, color="#0F766E", edgecolors="#0F172A", linewidth=0.7)
        ax.annotate(f"{r['model_name']} ({params_m:.1f}M)", (ms, auc), xytext=(6, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("CPU Inference Latency (ms / image)")
    ax.set_ylabel("Test ROC-AUC")
    ax.set_title("Experiment 10: Accuracy vs Latency Tradeoff (Bubble = Parameter Count)")
    ax.grid(color="#E2E8F0", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(figures_dir / "exp10_efficiency_tradeoff.png", dpi=150)
    plt.close(fig)

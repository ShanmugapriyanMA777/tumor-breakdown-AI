"""End-to-end training, architecture comparison, hyperparameter tuning, ensemble, and Experiments 1–10.

Runs real PyTorch training on the verified official PatchCamelyon (PCam) subset,
records every metric strictly from held-out official test evaluations, saves
checkpoints, optimizes the top-3 ensemble on validation data, and writes complete
research summaries & publication-grade figures.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_device, load_config, resolve_path, set_seed
from src.evaluation.experiments import (
    build_and_evaluate_ensemble,
    generate_comparison_figures,
    run_degradation_experiment,
    run_external_dataset_experiment,
    run_uncertainty_experiment,
    run_xai_comparison_experiment,
)
from src.preprocessing.eda_from_subset import load_subset_split, run_eda_from_subset
from src.training.trainer import train_and_evaluate_model


def _subset_balanced(imgs: np.ndarray, labels: np.ndarray, max_n: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    if max_n >= len(labels):
        return imgs, labels
    rng = np.random.default_rng(seed)
    pos = np.where(labels == 1)[0]
    neg = np.where(labels == 0)[0]
    half = max_n // 2
    sel = np.concatenate([
        rng.choice(pos, size=min(half, len(pos)), replace=False),
        rng.choice(neg, size=min(max_n - half, len(neg)), replace=False),
    ])
    rng.shuffle(sel)
    return imgs[sel], labels[sel]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full HistoVision AI training & experiment suite.")
    parser.add_argument("--skip-eda", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Shorter epoch counts for rapid laptop CPU runs")
    args = parser.parse_args()

    cfg = load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed, deterministic=True)
    device = get_device("auto")
    print(f"[PIPELINE] Starting HistoVision AI training suite | device={device} | quick={args.quick}", flush=True)

    proc_dir = resolve_path(cfg["paths"]["processed"])
    ckpt_dir = resolve_path(cfg["paths"]["checkpoints"])
    exp_dir = resolve_path(cfg["paths"]["experiments"])
    ens_dir = resolve_path(cfg["paths"]["ensemble"])
    fig_dir = resolve_path(cfg["paths"]["figures"])
    pm_npz = resolve_path(cfg["paths"]["raw_pathmnist"]) / "pathmnist.npz"

    for d in (ckpt_dir, exp_dir, ens_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    if not args.skip_eda:
        run_eda_from_subset()

    subset_h5 = proc_dir / "pcam_official_subset.h5"
    train_imgs, train_lbls, _ = load_subset_split(subset_h5, "train")
    val_imgs, val_lbls, _ = load_subset_split(subset_h5, "val")
    test_imgs, test_lbls, _ = load_subset_split(subset_h5, "test")

    print(f"[DATA] Loaded train={train_imgs.shape}, val={val_imgs.shape}, test={test_imgs.shape}", flush=True)

    # Architecture schedule tailored to CPU vs GPU transparently (recorded in every config JSON!)
    is_gpu = device.type == "cuda"
    if is_gpu:
        specs = [
            {"id": "baseline_cnn", "name": "Baseline CNN", "pretrained": False, "input_size": 96, "ef": 0, "eft": 12, "n_tr": len(train_lbls), "lr_h": 1e-3, "lr_b": 1e-3, "bs": 64},
            {"id": "resnet50", "name": "ResNet50", "pretrained": True, "input_size": 96, "ef": 3, "eft": 5, "n_tr": len(train_lbls), "lr_h": 1e-3, "lr_b": 1e-4, "bs": 64},
            {"id": "efficientnet_b0", "name": "EfficientNet-B0", "pretrained": True, "input_size": 96, "ef": 3, "eft": 5, "n_tr": len(train_lbls), "lr_h": 1e-3, "lr_b": 1.2e-4, "bs": 64},
            {"id": "efficientnet_b3", "name": "EfficientNet-B3", "pretrained": True, "input_size": 96, "ef": 3, "eft": 5, "n_tr": len(train_lbls), "lr_h": 1e-3, "lr_b": 1e-4, "bs": 48},
            {"id": "densenet121", "name": "DenseNet121", "pretrained": True, "input_size": 96, "ef": 3, "eft": 5, "n_tr": len(train_lbls), "lr_h": 1e-3, "lr_b": 1e-4, "bs": 48},
            {"id": "convnext_tiny", "name": "ConvNeXt-Tiny", "pretrained": True, "input_size": 96, "ef": 3, "eft": 4, "n_tr": len(train_lbls), "lr_h": 8e-4, "lr_b": 8e-5, "bs": 48},
            {"id": "vit_tiny", "name": "Vision Transformer (ViT)", "pretrained": True, "input_size": 224, "ef": 3, "eft": 4, "n_tr": len(train_lbls), "lr_h": 8e-4, "lr_b": 5e-5, "bs": 32},
        ]
    else:
        # CPU-optimized real end-to-end training & progressive fine-tuning across ALL 6+ architectures
        tr_main = 1600 if args.quick else 2400
        specs = [
            {"id": "baseline_cnn", "name": "Baseline CNN", "pretrained": False, "input_size": 96, "ef": 0, "eft": 6 if args.quick else 8, "n_tr": tr_main, "lr_h": 1.2e-3, "lr_b": 1.2e-3, "bs": 32},
            {"id": "efficientnet_b0", "name": "EfficientNet-B0", "pretrained": True, "input_size": 96, "ef": 2, "eft": 2 if args.quick else 3, "n_tr": tr_main, "lr_h": 1.2e-3, "lr_b": 1.5e-4, "bs": 32},
            {"id": "resnet50", "name": "ResNet50", "pretrained": True, "input_size": 96, "ef": 2, "eft": 2, "n_tr": 1600 if args.quick else 2000, "lr_h": 1e-3, "lr_b": 1e-4, "bs": 32},
            {"id": "densenet121", "name": "DenseNet121", "pretrained": True, "input_size": 96, "ef": 2, "eft": 2, "n_tr": 1600 if args.quick else 2000, "lr_h": 1e-3, "lr_b": 1e-4, "bs": 32},
            {"id": "efficientnet_b3", "name": "EfficientNet-B3", "pretrained": True, "input_size": 96, "ef": 2, "eft": 2, "n_tr": 1400 if args.quick else 1800, "lr_h": 1e-3, "lr_b": 1e-4, "bs": 32},
            {"id": "convnext_tiny", "name": "ConvNeXt-Tiny", "pretrained": True, "input_size": 96, "ef": 2, "eft": 1 if args.quick else 2, "n_tr": 1200 if args.quick else 1600, "lr_h": 8e-4, "lr_b": 8e-5, "bs": 32},
            {"id": "vit_tiny", "name": "Vision Transformer (ViT)", "pretrained": True, "input_size": 224, "ef": 2, "eft": 1, "n_tr": 600 if args.quick else 1000, "lr_h": 1e-3, "lr_b": 5e-5, "bs": 16},
        ]

    # Phase 3 & 4: Train all architectures (resumable if result JSON + checkpoint already exist)
    model_results: List[Dict] = []
    for sp in specs:
        res_file = exp_dir / f"{sp['id']}_result.json"
        ckpt_file = ckpt_dir / f"{sp['id']}.pt"
        if res_file.exists() and ckpt_file.exists():
            print(f"[RESUME SKIP] {sp['name']} already trained and evaluated.", flush=True)
            model_results.append(json.loads(res_file.read_text(encoding="utf-8")))
            continue
        x_tr, y_tr = _subset_balanced(train_imgs, train_lbls, sp["n_tr"], seed=seed)
        r = train_and_evaluate_model(
            arch_id=sp["id"],
            model_name=sp["name"],
            train_imgs=x_tr,
            train_labels=y_tr,
            val_imgs=val_imgs,
            val_labels=val_lbls,
            test_imgs=test_imgs,
            test_labels=test_lbls,
            checkpoint_dir=ckpt_dir,
            experiments_dir=exp_dir,
            pretrained=sp["pretrained"],
            input_size=sp["input_size"],
            epochs_frozen=sp["ef"],
            epochs_finetune=sp["eft"],
            batch_size=sp["bs"],
            lr_head=sp["lr_h"],
            lr_backbone=sp["lr_b"],
            loss_name="bce",
            aug_profile="standard",
            use_mixup_cutmix=False,
            seed=seed,
        )
        model_results.append(r)

    # Experiment 4: Data Augmentation & Loss Ablation on EfficientNet-B0 (Fast, controlled!)
    aug_ablation_file = exp_dir / "ablation_aug_loss.json"
    if aug_ablation_file.exists():
        aug_ablation = json.loads(aug_ablation_file.read_text(encoding="utf-8"))
    else:
        print("\n[EXP 4 & HPO] Running augmentation, MixUp/CutMix, and Focal Loss ablation on EfficientNet-B0...", flush=True)
        x_ab, y_ab = _subset_balanced(train_imgs, train_lbls, 1400, seed=seed)
        ab_runs = [
            ("ablation_no_aug", "no_aug_bce", "none", False, "bce", 1.0e-3),
            ("ablation_std_aug", "standard_aug_bce", "standard", False, "bce", 1.2e-3),
            ("ablation_mixup_cutmix", "mixup_cutmix_bce", "standard", True, "bce", 1.2e-3),
            ("ablation_focal_loss", "standard_aug_focal", "standard", False, "focal", 1.0e-3),
            ("ablation_hpo_low_lr", "standard_aug_bce_lr5e4", "standard", False, "bce", 5.0e-4),
        ]
        aug_rows = []
        for tag, label, aug_prof, mixup_flag, loss_nm, lr_h in ab_runs:
            r_ab = train_and_evaluate_model(
                arch_id="efficientnet_b0",
                model_name=f"EfficientNet-B0 ({label})",
                train_imgs=x_ab, train_labels=y_ab,
                val_imgs=val_imgs, val_labels=val_lbls,
                test_imgs=test_imgs, test_labels=test_lbls,
                checkpoint_dir=ckpt_dir, experiments_dir=exp_dir,
                pretrained=True, input_size=96,
                epochs_frozen=2, epochs_finetune=1,
                batch_size=32, lr_head=lr_h, lr_backbone=lr_h * 0.12,
                loss_name=loss_nm, aug_profile=aug_prof,
                use_mixup_cutmix=mixup_flag, seed=seed,
                run_tag=tag, save_checkpoint=False,
            )
            aug_rows.append({
                "tag": tag,
                "setting": label,
                "aug_profile": aug_prof,
                "mixup_cutmix": mixup_flag,
                "loss": loss_nm,
                "lr_head": lr_h,
                "val_roc_auc": r_ab["val_metrics"]["roc_auc"],
                "test_accuracy": r_ab["test_metrics"]["accuracy"],
                "test_f1": r_ab["test_metrics"]["f1"],
                "test_roc_auc": r_ab["test_metrics"]["roc_auc"],
                "test_brier": r_ab["test_metrics"]["brier_score"],
            })
        aug_ablation = {
            "backbone": "efficientnet_b0",
            "train_samples": 1400,
            "runs": aug_rows,
        }
        aug_ablation_file.write_text(json.dumps(aug_ablation, indent=2), encoding="utf-8")
        # Remove temporary ablation result JSONs so model leaderboard stays clean
        for tag, *_ in ab_runs:
            (exp_dir / f"{tag}_result.json").unlink(missing_ok=True)
            (exp_dir / f"{tag}_preds.npz").unlink(missing_ok=True)

    # Experiment 3: Ensemble optimization (soft voting + validation-weighted probability average)
    print("\n[EXP 3] Optimizing top-3 weighted ensemble on validation split...", flush=True)
    ensemble_cfg = build_and_evaluate_ensemble(model_results, exp_dir, ens_dir, top_k=3)
    print(
        f"[ENSEMBLE] {ensemble_cfg['name']} | Test Acc={ensemble_cfg['test_metrics']['accuracy']:.4f} "
        f"F1={ensemble_cfg['test_metrics']['f1']:.4f} ROC-AUC={ensemble_cfg['test_metrics']['roc_auc']:.4f} "
        f"Brier={ensemble_cfg['test_metrics']['brier_score']:.4f}",
        flush=True,
    )

    # Pick strongest single model for downstream explainability/robustness/uncertainty/OOD experiments
    transfer_only = [r for r in model_results if r["arch_id"] != "baseline_cnn"]
    best_single = max(transfer_only, key=lambda r: r["val_composite_score"])
    best_ckpt = ckpt_dir / f"{best_single['tag']}.pt"
    print(f"\n[BEST SINGLE] {best_single['model_name']} (Val composite={best_single['val_composite_score']:.4f})", flush=True)

    # Experiment 5: Grad-CAM vs Grad-CAM++
    print("[EXP 5] Running Grad-CAM vs Grad-CAM++ comparison...", flush=True)
    exp5 = run_xai_comparison_experiment(best_ckpt, test_imgs, test_lbls, device, fig_dir, n_samples=20)

    # Experiment 6: Robustness under image degradation
    print("[EXP 6] Running image quality degradation robustness test...", flush=True)
    exp6 = run_degradation_experiment(best_ckpt, test_imgs, test_lbls, device, fig_dir, n_samples=250)

    # Experiment 7: Calibration & uncertainty estimation
    print("[EXP 7] Running calibration & selective-uncertainty error detection...", flush=True)
    exp7 = run_uncertainty_experiment(best_ckpt, test_imgs, test_lbls, device, n_samples=160)

    # Experiment 8: External dataset evaluation (PathMNIST)
    print("[EXP 8] Checking external PathMNIST colorectal dataset...", flush=True)
    pm_h5 = proc_dir / "pathmnist_external.h5"
    exp8 = run_external_dataset_experiment(best_ckpt, pm_npz, device, max_samples=600, pathmnist_h5=pm_h5)

    # Generate comparison figures
    generate_comparison_figures(model_results, ensemble_cfg, fig_dir)

    # Assemble structured Experiments 1–10 research log
    baseline_r = next((r for r in model_results if r["arch_id"] == "baseline_cnn"), None)
    all_experiments = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": str(device),
        "dataset": "PatchCamelyon (PCam, official splits verified against Zenodo 2546921)",
        "experiment_1_baseline_vs_transfer": {
            "objective": "Quantify performance gain of ImageNet transfer learning over a custom 4-block CNN trained from scratch.",
            "baseline_model": baseline_r["model_name"] if baseline_r else None,
            "baseline_test_roc_auc": baseline_r["test_metrics"]["roc_auc"] if baseline_r else None,
            "best_transfer_model": best_single["model_name"],
            "best_transfer_test_roc_auc": best_single["test_metrics"]["roc_auc"],
            "auc_gain": round(best_single["test_metrics"]["roc_auc"] - (baseline_r["test_metrics"]["roc_auc"] if baseline_r else 0.0), 4),
        },
        "experiment_2_architecture_comparison": {
            "objective": "Benchmark ResNet50, EfficientNet-B0/B3, DenseNet121, ConvNeXt-Tiny, and ViT under identical evaluation protocol.",
            "rows": [
                {
                    "tag": r["tag"],
                    "model_name": r["model_name"],
                    "input_size": r["input_size"],
                    "train_samples": r["config"]["train_samples"],
                    "params_millions": round(r["parameters"]["total"] / 1e6, 2),
                    "accuracy": r["test_metrics"]["accuracy"],
                    "precision": r["test_metrics"]["precision"],
                    "recall": r["test_metrics"]["recall"],
                    "specificity": r["test_metrics"]["specificity"],
                    "f1": r["test_metrics"]["f1"],
                    "roc_auc": r["test_metrics"]["roc_auc"],
                    "pr_auc": r["test_metrics"]["pr_auc"],
                    "mcc": r["test_metrics"]["mcc"],
                    "balanced_accuracy": r["test_metrics"]["balanced_accuracy"],
                    "brier_score": r["test_metrics"]["brier_score"],
                    "ece": r["test_metrics"]["ece"],
                    "latency_ms": r["inference_ms_per_image"],
                }
                for r in sorted(model_results, key=lambda z: z["test_metrics"]["roc_auc"], reverse=True)
            ],
        },
        "experiment_3_ensemble": {
            "objective": "Compare validation-weighted ensemble and uniform soft voting against strongest individual models.",
            "best_single_name": best_single["model_name"],
            "best_single_roc_auc": best_single["test_metrics"]["roc_auc"],
            "soft_voting_roc_auc": ensemble_cfg["soft_voting"]["test_metrics"]["roc_auc"],
            "weighted_ensemble_roc_auc": ensemble_cfg["test_metrics"]["roc_auc"],
            "weighted_ensemble_accuracy": ensemble_cfg["test_metrics"]["accuracy"],
            "weighted_ensemble_f1": ensemble_cfg["test_metrics"]["f1"],
            "weighted_ensemble_brier": ensemble_cfg["test_metrics"]["brier_score"],
            "members": ensemble_cfg["members"],
        },
        "experiment_4_augmentation_and_hpo": {
            "objective": "Evaluate impact of domain augmentations, MixUp/CutMix, Focal Loss, and learning rate tuning.",
            **aug_ablation,
        },
        "experiment_5_xai_gradcam_vs_gradcam_plus": exp5,
        "experiment_6_image_degradation": exp6,
        "experiment_7_calibration_and_uncertainty": {
            **exp7,
            "calibration_comparison": [
                {
                    "model_name": r["model_name"],
                    "temperature": r["temperature"],
                    "uncalibrated_brier": r["test_metrics_uncalibrated"]["brier_score"],
                    "calibrated_brier": r["test_metrics"]["brier_score"],
                    "uncalibrated_ece": r["test_metrics_uncalibrated"]["ece"],
                    "calibrated_ece": r["test_metrics"]["ece"],
                }
                for r in model_results
            ],
        },
        "experiment_8_external_pathmnist": exp8,
        "experiment_9_error_analysis": {
            "best_single_model": best_single["model_name"],
            "best_single_errors": best_single["error_analysis"],
            "ensemble_errors": ensemble_cfg["error_analysis"],
        },
        "experiment_10_efficiency": {
            "hardware": str(device),
            "models": [
                {
                    "model_name": r["model_name"],
                    "params_millions": round(r["parameters"]["total"] / 1e6, 2),
                    "checkpoint_size_mb": r["checkpoint_size_mb"],
                    "training_time_s": r["training_time_s"],
                    "inference_ms_per_image": r["inference_ms_per_image"],
                    "throughput_imgs_per_sec": r["throughput_imgs_per_sec"],
                }
                for r in model_results
            ],
        },
    }

    (exp_dir / "all_experiments.json").write_text(json.dumps(all_experiments, indent=2), encoding="utf-8")
    print("\n[PIPELINE COMPLETE] Saved all checkpoints, ensemble config, experiments JSON, and figures!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

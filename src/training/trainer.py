"""Unified PyTorch training, progressive unfreezing, calibration, and checkpointing engine."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.architectures.factory import HistoModelWrapper, build_model
from src.config import get_device, set_seed
from src.evaluation.metrics import (
    analyze_errors,
    apply_temperature,
    composite_selection_score,
    compute_binary_metrics,
    fit_temperature_scaling,
    sigmoid_np,
)
from src.preprocessing.dataset import (
    PCamIndexedDataset,
    apply_mixup_cutmix,
    build_transforms,
)
from src.training.losses import build_loss


def predict_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """Run deterministic inference over a DataLoader returning (logits, labels)."""
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            logits = model(xb).detach().cpu().numpy().reshape(-1)
            all_logits.append(logits)
            all_labels.append(yb.numpy().reshape(-1))
    return np.concatenate(all_logits), np.concatenate(all_labels).astype(np.int64)


def train_and_evaluate_model(
    arch_id: str,
    model_name: str,
    train_imgs: np.ndarray,
    train_labels: np.ndarray,
    val_imgs: np.ndarray,
    val_labels: np.ndarray,
    test_imgs: np.ndarray,
    test_labels: np.ndarray,
    checkpoint_dir: Path,
    experiments_dir: Path,
    pretrained: bool = True,
    input_size: int = 96,
    epochs_frozen: int = 3,
    epochs_finetune: int = 3,
    batch_size: int = 32,
    lr_head: float = 1e-3,
    lr_backbone: float = 1e-4,
    weight_decay: float = 1e-4,
    loss_name: str = "bce",
    aug_profile: str = "standard",
    use_mixup_cutmix: bool = False,
    early_stopping_patience: int = 4,
    grad_clip_norm: float = 1.0,
    seed: int = 42,
    run_tag: Optional[str] = None,
    save_checkpoint: bool = True,
) -> Dict:
    """Train a single architecture with progressive unfreezing, calibration, and full metrics."""
    set_seed(seed, deterministic=True)
    device = get_device("auto")
    use_amp = device.type == "cuda"
    tag = run_tag or arch_id

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)

    train_tf = build_transforms(input_size=input_size, is_train=True, aug_profile=aug_profile)
    eval_tf = build_transforms(input_size=input_size, is_train=False)

    train_ds = PCamIndexedDataset(train_imgs, train_labels, transform=train_tf)
    val_ds = PCamIndexedDataset(val_imgs, val_labels, transform=eval_tf)
    test_ds = PCamIndexedDataset(test_imgs, test_labels, transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=max(batch_size, 32), shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=max(batch_size, 32), shuffle=False, num_workers=0)

    model: HistoModelWrapper = build_model(arch_id, pretrained=pretrained).to(device)
    param_counts_all = model.count_parameters()

    # Handle class imbalance cleanly via pos_weight
    n_pos = max(int(np.sum(train_labels == 1)), 1)
    n_neg = max(int(np.sum(train_labels == 0)), 1)
    pos_weight = float(n_neg / n_pos) if abs(n_neg - n_pos) / max(len(train_labels), 1) > 0.05 else None
    criterion = build_loss(loss_name=loss_name, pos_weight=pos_weight, device=device)

    total_epochs = epochs_frozen + epochs_finetune
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    history: List[Dict] = []
    best_score = -1.0
    best_state: Optional[Dict] = None
    best_epoch = 0
    patience_counter = 0

    t_start = time.time()
    print(f"\n[TRAIN] {model_name} ({tag}) | device={device} | train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} | epochs={total_epochs}", flush=True)

    current_phase = None
    optimizer = None
    scheduler = None

    for epoch in range(1, total_epochs + 1):
        # Progressive layer unfreezing schedule
        if arch_id == "baseline_cnn":
            phase = "full_scratch"
            if current_phase != phase:
                model.unfreeze_all()
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr_head, weight_decay=weight_decay)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=lr_head * 0.05)
                current_phase = phase
        else:
            if epoch <= epochs_frozen:
                phase = "frozen_head"
                if current_phase != phase:
                    model.freeze_backbone()
                    optimizer = torch.optim.AdamW(
                        model.get_param_groups(backbone_lr=0.0, head_lr=lr_head, weight_decay=weight_decay)
                    )
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs_frozen, 1), eta_min=lr_head * 0.1)
                    current_phase = phase
            else:
                phase = "finetune_top"
                if current_phase != phase:
                    model.unfreeze_top_layers()
                    optimizer = torch.optim.AdamW(
                        model.get_param_groups(backbone_lr=lr_backbone, head_lr=lr_head * 0.35, weight_decay=weight_decay)
                    )
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs_finetune, 1), eta_min=lr_backbone * 0.05)
                    current_phase = phase

        ep_t0 = time.time()
        model.train()
        running_loss = 0.0
        n_seen = 0

        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            if use_mixup_cutmix:
                xb, yb = apply_mixup_cutmix(xb, yb, mixup_alpha=0.2, cutmix_alpha=0.5, p=0.45)

            optimizer.zero_grad(set_to_none=True)
            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

            running_loss += float(loss.item()) * xb.size(0)
            n_seen += xb.size(0)

        scheduler.step()
        train_loss = running_loss / max(n_seen, 1)

        val_logits, val_y = predict_logits(model, val_loader, device)
        val_probs = sigmoid_np(val_logits)
        val_m = compute_binary_metrics(val_y, val_probs, threshold=0.5, include_curves=False)
        val_loss = val_m["log_loss"]
        sel_score = composite_selection_score(val_m)
        ep_s = time.time() - ep_t0

        history.append({
            "epoch": epoch,
            "phase": phase,
            "lr": round(float(optimizer.param_groups[-1]["lr"]), 6),
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": val_m["accuracy"],
            "val_f1": val_m["f1"],
            "val_roc_auc": val_m["roc_auc"],
            "val_brier": val_m["brier_score"],
            "composite_score": sel_score,
            "epoch_seconds": round(ep_s, 2),
        })

        print(
            f"  ep {epoch:02d}/{total_epochs:02d} [{phase}] loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"acc={val_m['accuracy']:.4f} auc={val_m['roc_auc']:.4f} f1={val_m['f1']:.4f} ({ep_s:.1f}s)",
            flush=True,
        )

        if sel_score > best_score:
            best_score = sel_score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience and epoch > epochs_frozen:
                print(f"  [EARLY STOP] Triggered at epoch {epoch} (best epoch={best_epoch})", flush=True)
                break

    total_train_s = time.time() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)

    # Post-hoc temperature scaling on validation logits
    val_logits, val_y = predict_logits(model, val_loader, device)
    temperature = fit_temperature_scaling(val_logits, val_y)
    val_probs_raw = sigmoid_np(val_logits)
    val_probs_cal = apply_temperature(val_logits, temperature)
    val_metrics_raw = compute_binary_metrics(val_y, val_probs_raw, include_curves=False)
    val_metrics_cal = compute_binary_metrics(val_y, val_probs_cal, include_curves=True)

    # Final held-out official test evaluation + timing (Experiment 10)
    t_inf0 = time.time()
    test_logits, test_y = predict_logits(model, test_loader, device)
    inf_total_s = time.time() - t_inf0
    ms_per_image = (inf_total_s / max(len(test_y), 1)) * 1000.0

    test_probs_raw = sigmoid_np(test_logits)
    test_probs_cal = apply_temperature(test_logits, temperature)
    test_metrics_raw = compute_binary_metrics(test_y, test_probs_raw, include_curves=False)
    test_metrics_cal = compute_binary_metrics(test_y, test_probs_cal, include_curves=True)
    error_stats = analyze_errors(test_y, test_probs_cal, threshold=0.5, top_k=10)

    ckpt_path = checkpoint_dir / f"{tag}.pt"
    if save_checkpoint:
        torch.save(
            {
                "arch_id": arch_id,
                "model_name": model_name,
                "tag": tag,
                "input_size": input_size,
                "pretrained": pretrained,
                "temperature": temperature,
                "best_epoch": best_epoch,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "val_metrics": {k: v for k, v in val_metrics_cal.items() if k not in ("roc_curve", "pr_curve")},
                "test_metrics": {k: v for k, v in test_metrics_cal.items() if k not in ("roc_curve", "pr_curve")},
            },
            ckpt_path,
        )

    # Save raw logits/probs for ensemble optimization and statistical comparison
    preds_path = experiments_dir / f"{tag}_preds.npz"
    np.savez_compressed(
        preds_path,
        val_logits=val_logits,
        val_labels=val_y,
        val_probs_cal=val_probs_cal,
        test_logits=test_logits,
        test_labels=test_y,
        test_probs_cal=test_probs_cal,
    )

    result = {
        "tag": tag,
        "arch_id": arch_id,
        "model_name": model_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": str(device),
        "input_size": input_size,
        "pretrained": pretrained,
        "parameters": param_counts_all,
        "checkpoint_path": str(ckpt_path.name) if save_checkpoint else None,
        "checkpoint_size_mb": round(ckpt_path.stat().st_size / 1e6, 2) if save_checkpoint and ckpt_path.exists() else 0.0,
        "config": {
            "train_samples": int(len(train_labels)),
            "val_samples": int(len(val_labels)),
            "test_samples": int(len(test_labels)),
            "epochs_frozen": epochs_frozen,
            "epochs_finetune": epochs_finetune,
            "best_epoch": best_epoch,
            "batch_size": batch_size,
            "lr_head": lr_head,
            "lr_backbone": lr_backbone,
            "weight_decay": weight_decay,
            "loss_name": loss_name,
            "aug_profile": aug_profile,
            "mixup_cutmix": use_mixup_cutmix,
            "seed": seed,
            "pos_weight": round(pos_weight, 4) if pos_weight else None,
        },
        "training_time_s": round(total_train_s, 2),
        "inference_ms_per_image": round(ms_per_image, 2),
        "throughput_imgs_per_sec": round(1000.0 / max(ms_per_image, 1e-3), 1),
        "temperature": temperature,
        "composite_selection_score": composite_selection_score(test_metrics_cal),
        "val_composite_score": composite_selection_score(val_metrics_cal),
        "val_metrics_uncalibrated": val_metrics_raw,
        "val_metrics": val_metrics_cal,
        "test_metrics_uncalibrated": test_metrics_raw,
        "test_metrics": test_metrics_cal,
        "error_analysis": error_stats,
        "history": history,
    }

    (experiments_dir / f"{tag}_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[DONE] {model_name} | Test Acc={test_metrics_cal['accuracy']:.4f} F1={test_metrics_cal['f1']:.4f} "
        f"ROC-AUC={test_metrics_cal['roc_auc']:.4f} Brier={test_metrics_cal['brier_score']:.4f} "
        f"T={temperature:.3f} | {ms_per_image:.1f} ms/img | {total_train_s:.1f}s",
        flush=True,
    )
    return result

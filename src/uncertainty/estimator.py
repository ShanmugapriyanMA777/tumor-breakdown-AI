"""Uncertainty estimation (MC Dropout + TTA), calibration, and experimental risk score."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image

from models.architectures.factory import enable_mc_dropout
from src.preprocessing.dataset import IMAGENET_MEAN, IMAGENET_STD


def binary_entropy(p: float) -> float:
    p_c = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    h = -(p_c * np.log(p_c) + (1.0 - p_c) * np.log(1.0 - p_c))
    return float(h / np.log(2.0))  # normalized to [0, 1]


def _preprocess_pil(img: Image.Image, input_size: int) -> torch.Tensor:
    if img.size != (input_size, input_size):
        img = img.resize((input_size, input_size), Image.Resampling.BILINEAR)
    t = TF.to_tensor(img)
    t = TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)
    return t


def build_tta_views(img: Image.Image, input_size: int = 96, n_views: int = 5) -> torch.Tensor:
    """Deterministic histopathology-valid TTA views (dihedral symmetries)."""
    views: List[Image.Image] = [
        img,
        TF.hflip(img),
        TF.vflip(img),
        TF.rotate(img, 90),
        TF.rotate(img, 270),
        TF.rotate(img, 180),
        TF.hflip(TF.rotate(img, 90)),
        TF.vflip(TF.rotate(img, 90)),
    ][:n_views]
    return torch.stack([_preprocess_pil(v, input_size) for v in views], dim=0)


@torch.no_grad()
def estimate_uncertainty(
    model: nn.Module,
    img: Image.Image,
    input_size: int,
    device: torch.device,
    temperature: float = 1.0,
    mc_passes: int = 8,
    tta_passes: int = 5,
    uncertain_low: float = 0.35,
    uncertain_high: float = 0.65,
    std_threshold: float = 0.08,
    entropy_threshold: float = 0.55,
    quality_status: str = "pass",
    quality_score: float = 1.0,
    ensemble_probs: Optional[List[float]] = None,
) -> Dict:
    """Run MC Dropout, TTA, calibrated probability, and review triage."""
    temp = max(float(temperature), 0.1)

    # 1. Deterministic single-pass calibrated probability
    model.eval()
    x_single = _preprocess_pil(img, input_size).unsqueeze(0).to(device)
    base_logit = float(model(x_single).squeeze().cpu().item())
    raw_prob = float(1.0 / (1.0 + np.exp(-np.clip(base_logit, -40, 40))))
    cal_prob = float(1.0 / (1.0 + np.exp(-np.clip(base_logit / temp, -40, 40))))

    # 2. Test-Time Augmentation (TTA)
    x_tta = build_tta_views(img, input_size=input_size, n_views=tta_passes).to(device)
    tta_logits = model(x_tta).detach().cpu().numpy().reshape(-1)
    tta_probs = 1.0 / (1.0 + np.exp(-np.clip(tta_logits / temp, -40, 40)))
    tta_mean = float(np.mean(tta_probs))
    tta_std = float(np.std(tta_probs))

    # 3. Monte Carlo Dropout passes (only active when model contains Dropout layers)
    mc_probs_list: List[float] = []
    has_dropout = any(isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)) for m in model.modules())
    if has_dropout and mc_passes > 1:
        enable_mc_dropout(model)
        # Repeat input along batch dimension for fast single vectorized pass
        x_mc = x_single.repeat(mc_passes, 1, 1, 1)
        mc_logits = model(x_mc).detach().cpu().numpy().reshape(-1)
        mc_probs_arr = 1.0 / (1.0 + np.exp(-np.clip(mc_logits / temp, -40, 40)))
        mc_probs_list = [round(float(p), 4) for p in mc_probs_arr]
        model.eval()
    else:
        mc_probs_list = [round(cal_prob, 4)]

    mc_mean = float(np.mean(mc_probs_list))
    mc_std = float(np.std(mc_probs_list))

    # Combined uncertainty estimates
    combined_prob = float(0.5 * cal_prob + 0.3 * tta_mean + 0.2 * mc_mean)
    pred_entropy = binary_entropy(combined_prob)
    pred_variance = float(0.5 * (mc_std ** 2) + 0.5 * (tta_std ** 2))
    pred_std = float(np.sqrt(pred_variance))

    # Cross-model consistency if ensemble probabilities are available
    if ensemble_probs and len(ensemble_probs) > 1:
        ens_std = float(np.std(ensemble_probs))
        consistency = float(np.clip(1.0 - ens_std * 2.5, 0.0, 1.0))
    else:
        consistency = float(np.clip(1.0 - tta_std * 2.5, 0.0, 1.0))

    # Uncertainty score normalized to [0, 1]
    uncertainty_score = float(np.clip(0.55 * pred_entropy + 0.45 * min(pred_std / 0.22, 1.0), 0.0, 1.0))
    calibrated_confidence = float(np.clip(max(combined_prob, 1.0 - combined_prob) * (1.0 - 0.35 * pred_std), 0.0, 1.0))

    reasons: List[str] = []
    if uncertain_low <= combined_prob <= uncertain_high:
        reasons.append(f"Borderline tumour probability ({combined_prob*100:.1f}% within {uncertain_low*100:.0f}–{uncertain_high*100:.0f}% grey zone).")
    if pred_std >= std_threshold:
        reasons.append(f"Elevated prediction variance across MC Dropout / TTA (σ={pred_std:.3f}).")
    if pred_entropy >= entropy_threshold:
        reasons.append(f"High predictive entropy ({pred_entropy:.3f} bits normalized).")
    if quality_status != "pass":
        reasons.append(f"Image quality warning detected (status={quality_status}, score={quality_score:.2f}).")

    if len(reasons) >= 1 and (
        uncertain_low <= combined_prob <= uncertain_high
        or pred_std >= std_threshold
        or pred_entropy >= entropy_threshold
        or quality_score < 0.72
    ):
        review_status = "Human Review Recommended"
        is_uncertain = True
    elif len(reasons) == 1:
        review_status = "Manual Check Suggested"
        is_uncertain = False
    else:
        review_status = "High Model Agreement"
        is_uncertain = False

    # Experimental Tissue Risk Analysis Score (0–100)
    # Explicitly NOT a clinical cancer grading or staging system!
    risk_raw = (
        0.55 * combined_prob
        + 0.20 * uncertainty_score
        + 0.15 * (1.0 - consistency)
        + 0.10 * (1.0 - quality_score)
    )
    risk_score = round(float(np.clip(risk_raw * 100.0, 0.0, 100.0)), 1)
    if risk_score >= 70.0:
        risk_tier = "Elevated Experimental Index"
    elif risk_score >= 40.0:
        risk_tier = "Moderate / Uncertain Index"
    else:
        risk_tier = "Low Experimental Index"

    return {
        "raw_logit": round(base_logit, 4),
        "raw_probability": round(raw_prob, 4),
        "calibrated_probability": round(cal_prob, 4),
        "combined_probability": round(combined_prob, 4),
        "temperature_used": round(temp, 4),
        "tta_mean": round(tta_mean, 4),
        "tta_std": round(tta_std, 4),
        "tta_probs": [round(float(p), 4) for p in tta_probs],
        "mc_mean": round(mc_mean, 4),
        "mc_std": round(mc_std, 4),
        "mc_probs": mc_probs_list,
        "prediction_std": round(pred_std, 4),
        "prediction_variance": round(pred_variance, 6),
        "predictive_entropy": round(pred_entropy, 4),
        "consistency_score": round(consistency, 4),
        "uncertainty_score": round(uncertainty_score, 4),
        "calibrated_confidence": round(calibrated_confidence, 4),
        "is_uncertain": is_uncertain,
        "review_status": review_status,
        "review_reasons": reasons,
        "experimental_risk_index": risk_score,
        "experimental_risk_tier": risk_tier,
        "risk_disclaimer": (
            "Experimental research index combining model probability, uncertainty, consistency, "
            "and image quality. Not a clinical cancer grading, staging, or diagnostic system."
        ),
    }

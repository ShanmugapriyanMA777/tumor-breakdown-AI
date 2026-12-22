"""Core unit tests for HistoVision AI ML, IQA, XAI, metrics, and uncertainty modules."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.architectures.factory import build_model
from src.config import set_seed
from src.evaluation.metrics import (
    analyze_errors,
    apply_temperature,
    composite_selection_score,
    compute_binary_metrics,
    expected_calibration_error,
    fit_temperature_scaling,
)
from src.explainability.xai import (
    _extract_cam_pair,
    _to_tensor,
    compare_attributions,
    compute_integrated_gradients,
    compute_occlusion_sensitivity,
)
from src.preprocessing.dataset import (
    apply_mixup_cutmix,
    build_transforms,
    check_array_integrity,
    detect_exact_duplicates,
)
from src.quality_assessment.image_quality import assess_image_quality, degrade_image
from src.training.losses import build_loss
from src.uncertainty.estimator import binary_entropy, estimate_uncertainty


def _synthetic_tissue_patch(seed: int = 0) -> np.ndarray:
    """Create a deterministic textured RGB test array (non-blank H&E-like palette)."""
    rng = np.random.default_rng(seed)
    base = np.zeros((96, 96, 3), dtype=np.float32)
    base[:, :, 0] = rng.normal(185, 28, (96, 96))
    base[:, :, 1] = rng.normal(125, 30, (96, 96))
    base[:, :, 2] = rng.normal(168, 28, (96, 96))
    # Add high-frequency cellular-like dots
    yy, xx = np.ogrid[:96, :96]
    for _ in range(18):
        cy, cx = int(rng.integers(8, 88)), int(rng.integers(8, 88))
        r = int(rng.integers(3, 7))
        mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
        base[mask] = np.array([92, 48, 125], dtype=np.float32)
    return np.clip(base, 0, 255).astype(np.uint8)


def test_quality_assessment_valid_and_invalid():
    good = _synthetic_tissue_patch(1)
    rep = assess_image_quality(good)
    assert rep.valid is True
    assert rep.width == 96 and rep.height == 96
    assert 0.0 < rep.quality_score <= 1.0

    corrupt = assess_image_quality(b"not-an-image-bytes")
    assert corrupt.valid is False and corrupt.status == "fail"

    empty = assess_image_quality(b"")
    assert empty.valid is False and empty.status == "fail"

    tiny = assess_image_quality(np.full((16, 16, 3), 128, dtype=np.uint8))
    assert tiny.valid is False and tiny.status == "fail"

    blank = assess_image_quality(np.full((96, 96, 3), 252, dtype=np.uint8))
    assert blank.valid is False and blank.status == "fail"

    dark = assess_image_quality(np.clip(_synthetic_tissue_patch(2).astype(int) - 140, 0, 255).astype(np.uint8))
    assert dark.status == "warning"
    assert any("dark" in w.lower() for w in dark.warnings)


def test_degradation_modes_preserve_shape():
    img = _synthetic_tissue_patch(3)
    for mode in ("gaussian_blur", "brightness_shift", "low_contrast", "gaussian_noise", "jpeg_compression"):
        out = degrade_image(img, mode=mode, severity=0.5)
        assert out.shape == img.shape
        assert out.dtype == np.uint8


def test_integrity_and_duplicate_detection():
    p1 = _synthetic_tissue_patch(10)
    p2 = _synthetic_tissue_patch(11)
    arr = np.stack([p1, p2, p1.copy()], axis=0)
    lbls = np.array([0, 1, 0])
    integ = check_array_integrity(arr, lbls)
    assert integ["corrupted_count"] == 0
    assert integ["invalid_label_count"] == 0
    assert integ["positive_count"] == 1
    dups = detect_exact_duplicates(arr)
    assert dups["duplicate_count"] == 1
    assert dups["unique_count"] == 2


def test_transforms_and_mixup_cutmix():
    img = Image.fromarray(_synthetic_tissue_patch(5), mode="RGB")
    tf_train = build_transforms(input_size=96, is_train=True, aug_profile="standard")
    tf_eval = build_transforms(input_size=96, is_train=False)
    t1 = tf_train(img)
    t2 = tf_eval(img)
    assert t1.shape == (3, 96, 96) and torch.isfinite(t1).all()
    assert t2.shape == (3, 96, 96) and torch.isfinite(t2).all()

    xb = torch.stack([t2, t2 * 0.5, t2 * 0.8, t2 * 1.1])
    yb = torch.tensor([0.0, 1.0, 0.0, 1.0])
    mx, my = apply_mixup_cutmix(xb, yb, mixup_alpha=0.2, cutmix_alpha=0.5, p=1.0)
    assert mx.shape == xb.shape
    assert my.shape == yb.shape
    assert float(my.min()) >= 0.0 and float(my.max()) <= 1.0


def test_losses_bce_and_focal():
    logits = torch.tensor([1.2, -0.8, 0.3, -2.1], requires_grad=True)
    targets = torch.tensor([1.0, 0.0, 0.7, 0.0])
    for name in ("bce", "focal"):
        crit = build_loss(loss_name=name, pos_weight=1.5 if name == "bce" else None)
        loss = crit(logits, targets)
        assert torch.isfinite(loss) and loss.item() > 0.0


def test_baseline_model_deterministic_eval_and_params():
    set_seed(42, deterministic=True)
    m = build_model("baseline_cnn", pretrained=False)
    m.eval()
    x = torch.randn(2, 3, 96, 96)
    with torch.no_grad():
        o1 = m(x)
        o2 = m(x)
    assert o1.shape == (2,)
    assert torch.allclose(o1, o2, atol=1e-6)
    counts = m.count_parameters()
    assert counts["total"] > 10000


def test_metrics_calibration_and_error_analysis():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=200)
    logits = (y * 2.0 - 1.0) * 2.2 + rng.normal(0, 0.9, size=200)
    temp = fit_temperature_scaling(logits, y)
    assert 0.25 <= temp <= 6.0
    probs = apply_temperature(logits, temp)
    m = compute_binary_metrics(y, probs, include_curves=True)
    assert 0.5 < m["roc_auc"] <= 1.0
    assert len(m["roc_curve"]) > 5
    assert 0.0 <= m["brier_score"] <= 1.0
    ece, bins = expected_calibration_error(y, probs)
    assert 0.0 <= ece <= 1.0 and len(bins) >= 1
    errs = analyze_errors(y, probs)
    assert errs["total_fp"] + errs["total_fn"] == m["confusion_matrix"]["fp"] + m["confusion_matrix"]["fn"]
    sc = composite_selection_score(m)
    assert 0.0 <= sc <= 1.0


def test_xai_four_methods_and_uncertainty():
    set_seed(42, deterministic=True)
    model = build_model("baseline_cnn", pretrained=False)
    model.eval()
    pil = Image.fromarray(_synthetic_tissue_patch(21), mode="RGB")
    device = torch.device("cpu")
    x = _to_tensor(pil, 96, device)

    gc, pp, prob = _extract_cam_pair(model, x, target_class=1, out_size=(96, 96))
    ig = compute_integrated_gradients(model, x, target_class=1, steps=4, out_size=(96, 96))
    occ = compute_occlusion_sensitivity(model, x, target_class=1, patch_fraction=0.25, stride_fraction=0.25, out_size=(96, 96))

    for amap in (gc, pp, ig, occ):
        assert amap.shape == (96, 96)
        assert np.isfinite(amap).all()
        assert float(amap.min()) >= 0.0 and float(amap.max()) <= 1.0001
    assert 0.0 <= prob <= 1.0

    cmp = compare_attributions(gc, pp)
    assert -1.0 <= cmp["pearson_correlation"] <= 1.0
    assert 0.0 <= cmp["top25_iou"] <= 1.0

    unc = estimate_uncertainty(model, pil, 96, device, temperature=1.0, mc_passes=4, tta_passes=3)
    assert 0.0 <= unc["uncertainty_score"] <= 1.0
    assert 0.0 <= unc["experimental_risk_index"] <= 100.0
    assert binary_entropy(0.5) == pytest.approx(1.0, abs=1e-4)
    assert binary_entropy(0.0) < 0.01


def test_subset_wsi_disjoint_if_present():
    meta_dir = PROJECT_ROOT / "dataset" / "metadata"
    files = [meta_dir / f"subset_{p}_meta.csv" for p in ("train", "val", "test")]
    if not all(f.exists() for f in files):
        pytest.skip("PCam subset metadata not yet generated.")
    import pandas as pd
    tw = set(pd.read_csv(files[0])["wsi"].astype(str))
    vw = set(pd.read_csv(files[1])["wsi"].astype(str))
    ew = set(pd.read_csv(files[2])["wsi"].astype(str))
    assert len(tw.intersection(vw)) == 0, "WSI leakage between train and val!"
    assert len(tw.intersection(ew)) == 0, "WSI leakage between train and test!"
    assert len(vw.intersection(ew)) == 0, "WSI leakage between val and test!"

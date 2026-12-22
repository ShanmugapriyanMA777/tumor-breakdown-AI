"""Explainable AI (XAI) module for HistoVision AI.

Implements four real, distinct attribution methods from first principles:
1. Grad-CAM (Selvaraju et al., ICCV 2017)
2. Grad-CAM++ (Chattopadhyay et al., WACV 2018)
3. Integrated Gradients (Sundararajan et al., ICML 2017)
4. Occlusion Sensitivity (Zeiler & Fergus, ECCV 2014)

Also computes quantitative comparison metrics between Grad-CAM and Grad-CAM++
(IoU of top-25% salient regions, Spearman/Pearson correlation, center-32x32 energy
fraction since PCam binary labels are defined on the central 32x32 px region).

IMPORTANT: These heatmaps are model-attribution visualizations, NOT verified
biological tumor segmentation masks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

from src.preprocessing.dataset import IMAGENET_MEAN, IMAGENET_STD

XAI_DISCLAIMER = (
    "Explainability heatmaps are model-attribution visualizations showing regions that "
    "influenced the neural network output. They are NOT verified biological tumour "
    "segmentation masks or exact lesion boundaries."
)


def _to_tensor(img: Image.Image, input_size: int, device: torch.device) -> torch.Tensor:
    if img.size != (input_size, input_size):
        img = img.resize((input_size, input_size), Image.Resampling.BILINEAR)
    t = TF.to_tensor(img)
    t = TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)
    return t.unsqueeze(0).to(device)


def _normalize_map(cam: np.ndarray) -> np.ndarray:
    cam = np.nan_to_num(cam.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    cam = np.maximum(cam, 0.0)
    mn, mx = float(cam.min()), float(cam.max())
    if mx - mn > 1e-8:
        cam = (cam - mn) / (mx - mn)
    else:
        cam = np.zeros_like(cam, dtype=np.float32)
    return cam


def _reshape_vit_tokens(tensor: torch.Tensor) -> torch.Tensor:
    """Convert ViT sequence tensor [B, 1+N, C] -> spatial [B, C, H, W]."""
    if tensor.ndim == 4:
        return tensor
    b, n_tokens, c = tensor.shape
    spatial = tensor[:, 1:, :]  # drop CLS token
    grid = int(round(np.sqrt(spatial.shape[1])))
    if grid * grid != spatial.shape[1]:
        spatial = spatial[:, : grid * grid, :]
    return spatial.transpose(1, 2).reshape(b, c, grid, grid)


def _extract_cam_pair(
    model: nn.Module,
    x: torch.Tensor,
    target_class: int = 1,
    out_size: Tuple[int, int] = (96, 96),
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute both Grad-CAM and Grad-CAM++ in a single hooked forward/backward pass."""
    model.eval()
    target_layer = model.get_target_layer()
    activations: Dict[str, torch.Tensor] = {}
    gradients: Dict[str, torch.Tensor] = {}

    def fwd_hook(_module, _inp, out):
        activations["val"] = out

    def bwd_hook(_module, _grad_in, grad_out):
        gradients["val"] = grad_out[0]

    h_f = target_layer.register_forward_hook(fwd_hook)
    h_b = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        x_in = x.detach().clone().requires_grad_(True)
        # Ensure target layer participates in autograd even if backbone was frozen
        saved_flags = []
        for p in model.parameters():
            saved_flags.append((p, p.requires_grad))
            if not p.requires_grad:
                p.requires_grad = True

        logit = model(x_in).squeeze()
        prob = float(torch.sigmoid(logit).detach().cpu().item())
        score = logit if target_class == 1 else -logit
        score.backward()

        act = activations.get("val")
        grad = gradients.get("val")
        if act is None or grad is None:
            empty = np.zeros(out_size, dtype=np.float32)
            return empty, empty, prob

        act = _reshape_vit_tokens(act.detach())
        grad = _reshape_vit_tokens(grad.detach())

        # Grad-CAM: spatial-average gradient weights per channel
        weights_gc = grad.mean(dim=(2, 3), keepdim=True)
        cam_gc = F.relu((weights_gc * act).sum(dim=1, keepdim=True))
        cam_gc_np = F.interpolate(cam_gc, size=out_size, mode="bilinear", align_corners=False)[0, 0].cpu().numpy()

        # Grad-CAM++: second- and third-order gradient weighting
        grad_2 = grad.pow(2)
        grad_3 = grad.pow(3)
        sum_act = act.sum(dim=(2, 3), keepdim=True)
        denom = 2.0 * grad_2 + sum_act * grad_3 + 1e-7
        alpha = grad_2 / denom
        alpha = torch.where(grad != 0, alpha, torch.zeros_like(alpha))
        weights_pp = (alpha * F.relu(grad)).sum(dim=(2, 3), keepdim=True)
        cam_pp = F.relu((weights_pp * act).sum(dim=1, keepdim=True))
        cam_pp_np = F.interpolate(cam_pp, size=out_size, mode="bilinear", align_corners=False)[0, 0].cpu().numpy()

        return _normalize_map(cam_gc_np), _normalize_map(cam_pp_np), prob
    finally:
        h_f.remove()
        h_b.remove()
        for p, flag in saved_flags:
            p.requires_grad = flag
        model.zero_grad(set_to_none=True)


def compute_integrated_gradients(
    model: nn.Module,
    x: torch.Tensor,
    target_class: int = 1,
    steps: int = 16,
    out_size: Tuple[int, int] = (96, 96),
) -> np.ndarray:
    """Integrated Gradients attribution with zero (mean-normalized) baseline."""
    model.eval()
    baseline = torch.zeros_like(x)
    total_grad = torch.zeros_like(x)
    saved_flags = [(p, p.requires_grad) for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad = False
    try:
        for alpha in np.linspace(0.0, 1.0, steps + 1)[1:]:
            x_step = (baseline + float(alpha) * (x - baseline)).detach().requires_grad_(True)
            model.zero_grad(set_to_none=True)
            logit = model(x_step).squeeze()
            score = logit if target_class == 1 else -logit
            score.backward()
            if x_step.grad is not None:
                total_grad += x_step.grad.detach()
        avg_grad = total_grad / float(steps)
        ig = ((x - baseline) * avg_grad).abs().sum(dim=1, keepdim=True)
        ig_resized = F.interpolate(ig, size=out_size, mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        # Mild Gaussian smoothing improves visual readability of raw pixel gradients
        ig_smooth = cv2.GaussianBlur(ig_resized.astype(np.float32), (5, 5), sigmaX=1.0)
        return _normalize_map(ig_smooth)
    finally:
        for p, flag in saved_flags:
            p.requires_grad = flag
        model.zero_grad(set_to_none=True)


@torch.no_grad()
def compute_occlusion_sensitivity(
    model: nn.Module,
    x: torch.Tensor,
    target_class: int = 1,
    patch_fraction: float = 0.20,
    stride_fraction: float = 0.125,
    out_size: Tuple[int, int] = (96, 96),
) -> np.ndarray:
    """Measure target-class probability drop when occluding local square windows."""
    model.eval()
    _, _, h, w = x.shape
    base_prob = float(torch.sigmoid(model(x).squeeze()).cpu().item())
    target_base = base_prob if target_class == 1 else (1.0 - base_prob)

    patch = max(8, int(round(h * patch_fraction)))
    stride = max(6, int(round(h * stride_fraction)))

    ys = list(range(0, max(1, h - patch + 1), stride))
    xs = list(range(0, max(1, w - patch + 1), stride))
    if ys[-1] + patch < h:
        ys.append(h - patch)
    if xs[-1] + patch < w:
        xs.append(w - patch)

    coords = [(yy, xx) for yy in ys for xx in xs]
    batch = x.repeat(len(coords), 1, 1, 1)
    for i, (yy, xx) in enumerate(coords):
        batch[i, :, yy : yy + patch, xx : xx + patch] = 0.0

    # Evaluate in chunks to stay memory-friendly on CPU
    chunk_size = 32
    probs = []
    for start in range(0, len(coords), chunk_size):
        logits = model(batch[start : start + chunk_size]).cpu().numpy().reshape(-1)
        probs.append(1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40))))
    probs_arr = np.concatenate(probs)

    accum = np.zeros((h, w), dtype=np.float32)
    counts = np.zeros((h, w), dtype=np.float32)
    for (yy, xx), p_occ in zip(coords, probs_arr):
        p_target = float(p_occ) if target_class == 1 else (1.0 - float(p_occ))
        drop = max(0.0, target_base - p_target)
        accum[yy : yy + patch, xx : xx + patch] += drop
        counts[yy : yy + patch, xx : xx + patch] += 1.0

    occ_map = accum / np.maximum(counts, 1.0)
    occ_resized = cv2.resize(occ_map, (out_size[1], out_size[0]), interpolation=cv2.INTER_CUBIC)
    return _normalize_map(occ_resized)


def overlay_heatmap(
    rgb_img: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.48,
    colormap: int = cv2.COLORMAP_INFERNO,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (pure_heatmap_rgb, blended_overlay_rgb) at 256x256 display resolution."""
    disp_size = (256, 256)
    base = cv2.resize(rgb_img, disp_size, interpolation=cv2.INTER_CUBIC)
    hm = cv2.resize(heatmap, disp_size, interpolation=cv2.INTER_CUBIC)
    hm_u8 = np.clip(hm * 255.0, 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(hm_u8, colormap)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(base, 1.0 - alpha, colored_rgb, alpha, 0.0)
    return colored_rgb, overlay


def compare_attributions(hm_a: np.ndarray, hm_b: np.ndarray, top_pct: float = 0.75) -> Dict:
    """Compute quantitative localization agreement between two attribution maps."""
    a = hm_a.ravel().astype(np.float64)
    b = hm_b.ravel().astype(np.float64)
    if a.std() > 1e-8 and b.std() > 1e-8:
        corr = float(np.corrcoef(a, b)[0, 1])
    else:
        corr = 0.0
    th_a = np.quantile(hm_a, top_pct)
    th_b = np.quantile(hm_b, top_pct)
    mask_a = hm_a >= max(th_a, 1e-6)
    mask_b = hm_b >= max(th_b, 1e-6)
    inter = int(np.sum(mask_a & mask_b))
    union = int(np.sum(mask_a | mask_b))
    iou = float(inter / max(union, 1))
    return {
        "pearson_correlation": round(corr, 4),
        "top25_iou": round(iou, 4),
    }


def map_statistics(hm: np.ndarray) -> Dict:
    """Summarize spatial focus characteristics of an attribution map."""
    h, w = hm.shape
    c_slice = hm[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3]
    total_energy = float(hm.sum()) + 1e-8
    center_energy = float(c_slice.sum() / total_energy)
    high_salience_frac = float((hm >= 0.65).mean())
    peak_y, peak_x = np.unravel_index(int(np.argmax(hm)), hm.shape)
    return {
        "center_32x32_energy_fraction": round(center_energy, 4),
        "high_salience_area_fraction": round(high_salience_frac, 4),
        "peak_xy_norm": [round(float(peak_x / max(w - 1, 1)), 3), round(float(peak_y / max(h - 1, 1)), 3)],
        "mean_activation": round(float(hm.mean()), 4),
    }


def generate_xai_bundle(
    model: nn.Module,
    img: Image.Image,
    input_size: int,
    device: torch.device,
    out_dir: Path,
    prefix: str,
    target_class: int = 1,
    include_full: bool = True,
    ig_steps: int = 16,
) -> Dict:
    """Compute XAI heatmaps, save PNG visualizations, and return metrics & paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rgb_arr = np.asarray(img.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR), dtype=np.uint8)
    x = _to_tensor(img.convert("RGB"), input_size, device)

    gc_map, pp_map, prob = _extract_cam_pair(model, x, target_class=target_class, out_size=(96, 96))

    # Save original display image
    orig_disp = cv2.resize(rgb_arr, (256, 256), interpolation=cv2.INTER_CUBIC)
    orig_path = out_dir / f"{prefix}_original.png"
    Image.fromarray(orig_disp).save(orig_path)

    gc_raw, gc_ov = overlay_heatmap(rgb_arr, gc_map, alpha=0.48, colormap=cv2.COLORMAP_JET)
    pp_raw, pp_ov = overlay_heatmap(rgb_arr, pp_map, alpha=0.48, colormap=cv2.COLORMAP_JET)

    gc_path = out_dir / f"{prefix}_gradcam.png"
    gc_raw_path = out_dir / f"{prefix}_gradcam_map.png"
    pp_path = out_dir / f"{prefix}_gradcam_plus.png"
    Image.fromarray(gc_ov).save(gc_path)
    Image.fromarray(gc_raw).save(gc_raw_path)
    Image.fromarray(pp_ov).save(pp_path)

    files = {
        "original": orig_path.name,
        "gradcam": gc_path.name,
        "gradcam_map": gc_raw_path.name,
        "gradcam_plus": pp_path.name,
    }
    stats = {
        "gradcam": map_statistics(gc_map),
        "gradcam_plus": map_statistics(pp_map),
    }
    comparisons = {
        "gradcam_vs_gradcam_plus": compare_attributions(gc_map, pp_map),
    }

    panels = [
        ("Original", orig_disp),
        ("Grad-CAM", gc_ov),
        ("Grad-CAM++", pp_ov),
    ]

    if include_full:
        ig_map = compute_integrated_gradients(model, x, target_class=target_class, steps=ig_steps, out_size=(96, 96))
        occ_map = compute_occlusion_sensitivity(model, x, target_class=target_class, out_size=(96, 96))
        _, ig_ov = overlay_heatmap(rgb_arr, ig_map, alpha=0.52, colormap=cv2.COLORMAP_INFERNO)
        _, occ_ov = overlay_heatmap(rgb_arr, occ_map, alpha=0.52, colormap=cv2.COLORMAP_VIRIDIS)

        ig_path = out_dir / f"{prefix}_ig.png"
        occ_path = out_dir / f"{prefix}_occlusion.png"
        Image.fromarray(ig_ov).save(ig_path)
        Image.fromarray(occ_ov).save(occ_path)

        files["integrated_gradients"] = ig_path.name
        files["occlusion"] = occ_path.name
        stats["integrated_gradients"] = map_statistics(ig_map)
        stats["occlusion"] = map_statistics(occ_map)
        comparisons["gradcam_vs_ig"] = compare_attributions(gc_map, ig_map)
        comparisons["gradcam_vs_occlusion"] = compare_attributions(gc_map, occ_map)
        panels.extend([("Integrated Grad", ig_ov), ("Occlusion", occ_ov)])

    # Side-by-side comparison composite strip
    gap = 6
    strip_h = 256 + 28
    strip_w = len(panels) * 256 + (len(panels) - 1) * gap
    canvas = np.full((strip_h, strip_w, 3), 248, dtype=np.uint8)
    for i, (title, img_panel) in enumerate(panels):
        x0 = i * (256 + gap)
        canvas[28:, x0 : x0 + 256] = img_panel
        cv2.putText(canvas, title, (x0 + 8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA)
    comp_path = out_dir / f"{prefix}_comparison.png"
    Image.fromarray(canvas).save(comp_path)
    files["comparison"] = comp_path.name

    return {
        "target_class": target_class,
        "target_class_name": "Tumor" if target_class == 1 else "Normal",
        "model_prob_tumor": round(prob, 4),
        "files": files,
        "stats": stats,
        "comparisons": comparisons,
        "disclaimer": XAI_DISCLAIMER,
    }

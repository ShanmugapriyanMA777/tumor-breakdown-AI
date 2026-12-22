"""Image Quality Assessment (IQA) module for histopathological tissue patches.

Detects unreadable/corrupted images, abnormal dimensions, blur (Laplacian
variance), over-brightness/over-darkness, low contrast, excessive background
whitespace, solid/blank artifacts, and weak H&E staining characteristics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


@dataclass
class QualityReport:
    valid: bool
    status: str  # "pass" | "warning" | "fail"
    quality_score: float  # 0.0 - 1.0
    width: int
    height: int
    channels: int
    blur_laplacian_var: float
    mean_brightness: float
    contrast_std: float
    white_fraction: float
    dark_fraction: float
    saturation_mean: float
    edge_density: float
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_rgb_image(source: Union[str, Path, bytes, Image.Image, np.ndarray]) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Safely load an image into an RGB uint8 numpy array (H, W, 3)."""
    try:
        if isinstance(source, np.ndarray):
            arr = source
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            elif arr.ndim == 3 and arr.shape[2] == 4:
                arr = arr[:, :, :3]
            elif arr.ndim != 3 or arr.shape[2] != 3:
                return None, f"Unsupported array shape: {arr.shape}"
            if arr.dtype != np.uint8:
                if arr.max() <= 1.0 and arr.min() >= 0.0:
                    arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
                else:
                    arr = np.clip(arr, 0, 255).astype(np.uint8)
            if not np.isfinite(arr).all():
                return None, "Image contains non-finite pixel values."
            return arr, None

        if isinstance(source, Image.Image):
            img = source.convert("RGB")
            return np.asarray(img, dtype=np.uint8), None

        if isinstance(source, (bytes, bytearray)):
            import io
            if len(source) == 0:
                return None, "Empty image byte payload."
            with Image.open(io.BytesIO(source)) as img:
                img.load()
                return np.asarray(img.convert("RGB"), dtype=np.uint8), None

        path = Path(source)
        if not path.exists() or path.stat().st_size == 0:
            return None, "Image file does not exist or is empty."
        with Image.open(path) as img:
            img.load()
            return np.asarray(img.convert("RGB"), dtype=np.uint8), None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, f"Corrupted or unsupported image: {exc}"


def assess_image_quality(
    source: Union[str, Path, bytes, Image.Image, np.ndarray],
    min_dimension: int = 32,
    blur_laplacian_threshold: float = 45.0,
    dark_mean_threshold: float = 35.0,
    bright_mean_threshold: float = 235.0,
    low_contrast_std_threshold: float = 14.0,
    white_fraction_threshold: float = 0.85,
) -> QualityReport:
    """Assess image quality and return structured metrics, warnings, and score."""
    arr, err = load_rgb_image(source)
    if arr is None:
        return QualityReport(
            valid=False,
            status="fail",
            quality_score=0.0,
            width=0,
            height=0,
            channels=0,
            blur_laplacian_var=0.0,
            mean_brightness=0.0,
            contrast_std=0.0,
            white_fraction=0.0,
            dark_fraction=0.0,
            saturation_mean=0.0,
            edge_density=0.0,
            errors=[err or "Unknown image loading failure."],
        )

    h, w, c = arr.shape
    warnings: List[str] = []
    errors: List[str] = []
    penalties = 0.0

    if w < min_dimension or h < min_dimension:
        errors.append(f"Image dimensions ({w}x{h}) are below minimum supported size ({min_dimension}x{min_dimension}).")
        return QualityReport(
            valid=False,
            status="fail",
            quality_score=0.0,
            width=w,
            height=h,
            channels=c,
            blur_laplacian_var=0.0,
            mean_brightness=0.0,
            contrast_std=0.0,
            white_fraction=0.0,
            dark_fraction=0.0,
            saturation_mean=0.0,
            edge_density=0.0,
            errors=errors,
        )

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)

    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_bright = float(gray.mean())
    contrast = float(gray.std())
    white_frac = float((gray >= 238).mean())
    dark_frac = float((gray <= 20).mean())
    sat_mean = float(hsv[:, :, 1].mean())
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float((edges > 0).mean())

    # Check dimension mismatch relative to native PCam 96x96 patch scale
    if w != h:
        warnings.append(f"Non-square aspect ratio ({w}x{h}); patch will be resized to model input dimensions.")
        penalties += 0.08
    if max(w, h) > 1024:
        warnings.append(f"Large image ({w}x{h}); downscaling whole regions to a single patch may obscure cellular detail.")
        penalties += 0.12
    elif min(w, h) < 64:
        warnings.append(f"Small image ({w}x{h}); upscaling to 96x96+ may introduce interpolation artifacts.")
        penalties += 0.12

    if blur_var < blur_laplacian_threshold:
        warnings.append(f"Image appears blurry (Laplacian variance {blur_var:.1f} < {blur_laplacian_threshold:.1f}).")
        penalties += 0.25 if blur_var < blur_laplacian_threshold * 0.5 else 0.15

    if mean_bright < dark_mean_threshold:
        warnings.append(f"Image is excessively dark (mean intensity {mean_bright:.1f}/255).")
        penalties += 0.25
    elif mean_bright > bright_mean_threshold:
        warnings.append(f"Image is excessively bright / washed out (mean intensity {mean_bright:.1f}/255).")
        penalties += 0.22

    if contrast < low_contrast_std_threshold:
        warnings.append(f"Low contrast detected (std {contrast:.1f} < {low_contrast_std_threshold:.1f}).")
        penalties += 0.22

    if white_frac > white_fraction_threshold:
        warnings.append(f"High blank/background whitespace ({white_frac*100:.1f}% pixels near white).")
        penalties += 0.25

    if dark_frac > 0.65:
        warnings.append(f"Excessive black/dark border artifacts ({dark_frac*100:.1f}% near-black pixels).")
        penalties += 0.20

    # Check color saturation: grayscale / non-H&E stained warning
    if sat_mean < 12.0:
        warnings.append("Very low color saturation; verify patch is RGB H&E-stained histopathology.")
        penalties += 0.15

    # Solid/near-constant patch check
    if contrast < 3.0:
        errors.append("Image is virtually uniform/blank and contains no discernible tissue structure.")
        return QualityReport(
            valid=False,
            status="fail",
            quality_score=0.05,
            width=w,
            height=h,
            channels=c,
            blur_laplacian_var=round(blur_var, 2),
            mean_brightness=round(mean_bright, 2),
            contrast_std=round(contrast, 2),
            white_fraction=round(white_frac, 4),
            dark_fraction=round(dark_frac, 4),
            saturation_mean=round(sat_mean, 2),
            edge_density=round(edge_density, 4),
            warnings=warnings,
            errors=errors,
        )

    score = float(np.clip(1.0 - penalties, 0.05, 1.0))
    status = "pass" if len(warnings) == 0 else "warning"

    return QualityReport(
        valid=True,
        status=status,
        quality_score=round(score, 4),
        width=w,
        height=h,
        channels=c,
        blur_laplacian_var=round(blur_var, 2),
        mean_brightness=round(mean_bright, 2),
        contrast_std=round(contrast, 2),
        white_fraction=round(white_frac, 4),
        dark_fraction=round(dark_frac, 4),
        saturation_mean=round(sat_mean, 2),
        edge_density=round(edge_density, 4),
        warnings=warnings,
        errors=errors,
    )


def degrade_image(arr: np.ndarray, mode: str, severity: float = 0.5) -> np.ndarray:
    """Apply controlled image degradation for robustness Experiment 6."""
    out = arr.astype(np.float32).copy()
    if mode == "gaussian_blur":
        k = max(3, int(round(3 + severity * 6)) | 1)
        out = cv2.GaussianBlur(arr, (k, k), sigmaX=0.6 + severity * 2.4).astype(np.float32)
    elif mode == "brightness_shift":
        delta = severity * 75.0
        out = np.clip(out + delta, 0, 255)
    elif mode == "low_contrast":
        mean = out.mean(axis=(0, 1), keepdims=True)
        alpha = max(0.2, 1.0 - severity * 0.75)
        out = np.clip(mean + alpha * (out - mean), 0, 255)
    elif mode == "gaussian_noise":
        rng = np.random.default_rng(42)
        sigma = severity * 35.0
        out = np.clip(out + rng.normal(0.0, sigma, size=out.shape), 0, 255)
    elif mode == "jpeg_compression":
        quality = max(8, int(round(95 - severity * 82)))
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            out = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)

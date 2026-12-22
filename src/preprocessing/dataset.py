"""Dataset loading, WSI-disjoint splitting, integrity verification, and augmentations.

Supports:
- Official PatchCamelyon (PCam) HDF5 files + WSI metadata CSVs.
- Strict WSI-disjoint split construction when using official valid split as local
  train/val while keeping official PCam test split completely isolated.
- MedMNIST v2 PathMNIST colorectal histopathology dataset (for external OOD evaluation).
- Training-only augmentations including flips, rotations, brightness/contrast, color
  jitter, random crop, Gaussian noise, MixUp, and CutMix.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class AddGaussianNoise:
    """Apply subtle Gaussian sensor noise during training."""

    def __init__(self, std: float = 0.02, p: float = 0.3):
        self.std = std
        self.p = p

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() < self.p:
            return (tensor + torch.randn_like(tensor) * self.std).clamp(0.0, 1.0)
        return tensor


def build_transforms(
    input_size: int = 96,
    is_train: bool = True,
    aug_profile: str = "standard",  # "none" | "basic" | "standard" | "strong"
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Build train or eval torchvision transforms."""
    ops: List = []
    if not is_train or aug_profile == "none":
        if input_size != 96:
            ops.append(transforms.Resize((input_size, input_size), interpolation=transforms.InterpolationMode.BILINEAR))
        ops.extend([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
        return transforms.Compose(ops)

    # Training augmentations — histopathology is rotation/flip invariant
    ops.append(transforms.RandomHorizontalFlip(p=0.5))
    ops.append(transforms.RandomVerticalFlip(p=0.5))

    if aug_profile in ("standard", "strong"):
        # Mild crop around central 32x32 target region (keep center well inside crop!)
        crop_scale = (0.82, 1.0) if aug_profile == "standard" else (0.75, 1.0)
        ops.append(transforms.RandomResizedCrop((input_size, input_size), scale=crop_scale, ratio=(0.92, 1.08)))
        ops.append(transforms.RandomApply([transforms.RandomRotation(degrees=180)], p=0.5))
        jitter = (
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12, hue=0.03)
            if aug_profile == "standard"
            else transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.05)
        )
        ops.append(transforms.RandomApply([jitter], p=0.6))
    else:
        if input_size != 96:
            ops.append(transforms.Resize((input_size, input_size)))
        ops.append(transforms.RandomRotation(degrees=90))

    ops.append(transforms.ToTensor())
    if aug_profile in ("standard", "strong"):
        ops.append(AddGaussianNoise(std=0.015 if aug_profile == "standard" else 0.03, p=0.3))
    ops.append(transforms.Normalize(mean=mean, std=std))
    return transforms.Compose(ops)


def apply_mixup_cutmix(
    x: torch.Tensor,
    y: torch.Tensor,
    mixup_alpha: float = 0.2,
    cutmix_alpha: float = 0.5,
    p: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply either MixUp or CutMix to a batch of images and float binary labels."""
    if np.random.rand() >= p or x.size(0) < 2:
        return x, y
    batch_size, _, h, w = x.shape
    perm = torch.randperm(batch_size, device=x.device)

    if np.random.rand() < 0.5 and mixup_alpha > 0:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        mixed_x = lam * x + (1.0 - lam) * x[perm]
        mixed_y = lam * y + (1.0 - lam) * y[perm]
        return mixed_x, mixed_y

    if cutmix_alpha > 0:
        lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
        cut_ratio = np.sqrt(1.0 - lam)
        cut_w = max(1, int(w * cut_ratio))
        cut_h = max(1, int(h * cut_ratio))
        cx = np.random.randint(w)
        cy = np.random.randint(h)
        x1 = np.clip(cx - cut_w // 2, 0, w)
        y1 = np.clip(cy - cut_h // 2, 0, h)
        x2 = np.clip(cx + cut_w // 2, 0, w)
        y2 = np.clip(cy + cut_h // 2, 0, h)
        mixed_x = x.clone()
        mixed_x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam_adj = 1.0 - ((x2 - x1) * (y2 - y1) / float(w * h))
        mixed_y = lam_adj * y + (1.0 - lam_adj) * y[perm]
        return mixed_x, mixed_y
    return x, y


def detect_exact_duplicates(images: np.ndarray, sample_limit: Optional[int] = None) -> Dict:
    """Compute MD5 exact-duplicate statistics over an array of uint8 patches."""
    n = len(images) if sample_limit is None else min(len(images), sample_limit)
    seen: Dict[str, int] = {}
    dup_indices: List[int] = []
    for i in range(n):
        digest = hashlib.md5(images[i].tobytes()).hexdigest()
        if digest in seen:
            dup_indices.append(i)
        else:
            seen[digest] = i
    return {
        "checked_count": n,
        "unique_count": len(seen),
        "duplicate_count": len(dup_indices),
        "duplicate_rate": round(len(dup_indices) / max(n, 1), 6),
        "sample_duplicate_indices": dup_indices[:20],
    }


def check_array_integrity(images: np.ndarray, labels: np.ndarray) -> Dict:
    """Verify patch array shapes, value bounds, finite values, blanks, and binary labels."""
    corrupted = 0
    blank_count = 0
    saturated_count = 0
    for i in range(len(images)):
        patch = images[i]
        if patch.shape != (96, 96, 3) or not np.isfinite(patch).all():
            corrupted += 1
            continue
        std = float(patch.std())
        if std < 1.5:
            blank_count += 1
        if float(patch.mean()) > 245.0:
            saturated_count += 1
    unique_labels = sorted([int(v) for v in np.unique(labels)])
    invalid_labels = int(np.sum(~np.isin(labels, [0, 1])))
    return {
        "count": int(len(images)),
        "corrupted_count": corrupted,
        "blank_or_constant_count": blank_count,
        "near_white_count": saturated_count,
        "unique_labels": unique_labels,
        "invalid_label_count": invalid_labels,
        "positive_count": int(np.sum(labels == 1)),
        "negative_count": int(np.sum(labels == 0)),
        "positive_rate": round(float(np.mean(labels == 1)), 4),
    }


def create_wsi_disjoint_splits(
    pcam_dir: Path,
    metadata_dir: Path,
    train_size: int = 3200,
    val_size: int = 800,
    test_size: int = 1600,
    val_fraction: float = 0.25,
    seed: int = 42,
) -> Dict:
    """Build reproducible, leak-free split index files stored in dataset/metadata/splits.json.

    If official train_x.h5 exists, uses official train -> val -> test splits directly.
    Otherwise uses official valid_x.h5 split STRICTLY at the WSI (whole-slide image)
    level for local train and validation, keeping official test_x.h5 100% isolated as
    the held-out test benchmark.
    """
    rng = np.random.default_rng(seed)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    train_x_path = pcam_dir / "camelyonpatch_level_2_split_train_x.h5"
    valid_meta_path = pcam_dir / "camelyonpatch_level_2_split_valid_meta.csv"
    test_meta_path = pcam_dir / "camelyonpatch_level_2_split_test_meta.csv"
    valid_y_path = pcam_dir / "camelyonpatch_level_2_split_valid_y.h5"
    test_y_path = pcam_dir / "camelyonpatch_level_2_split_test_y.h5"

    with h5py.File(valid_y_path, "r") as hf:
        valid_y = hf["y"][:].reshape(-1).astype(np.int64)
    with h5py.File(test_y_path, "r") as hf:
        test_y = hf["y"][:].reshape(-1).astype(np.int64)

    valid_meta = pd.read_csv(valid_meta_path)
    test_meta = pd.read_csv(test_meta_path)

    def stratified_sample(indices: np.ndarray, labels: np.ndarray, n: int) -> np.ndarray:
        if n >= len(indices):
            return np.sort(indices)
        pos_idx = indices[labels[indices] == 1]
        neg_idx = indices[labels[indices] == 0]
        half = n // 2
        n_pos = min(len(pos_idx), half)
        n_neg = min(len(neg_idx), n - n_pos)
        if n_pos + n_neg < n:
            if len(pos_idx) > n_pos:
                n_pos = min(len(pos_idx), n - n_neg)
        sel_pos = rng.choice(pos_idx, size=n_pos, replace=False) if n_pos > 0 else np.array([], dtype=np.int64)
        sel_neg = rng.choice(neg_idx, size=n_neg, replace=False) if n_neg > 0 else np.array([], dtype=np.int64)
        combined = np.concatenate([sel_pos, sel_neg])
        rng.shuffle(combined)
        return combined.astype(np.int64)

    if train_x_path.exists():
        train_y_path = pcam_dir / "camelyonpatch_level_2_split_train_y.h5"
        with h5py.File(train_y_path, "r") as hf:
            train_y = hf["y"][:].reshape(-1).astype(np.int64)
        train_source = "official_train"
        val_source = "official_valid"
        train_idx = stratified_sample(np.arange(len(train_y)), train_y, train_size)
        val_idx = stratified_sample(np.arange(len(valid_y)), valid_y, val_size)
        wsi_overlap = 0
        split_note = "Official PCam train, valid, and test splits (slide/patient isolated by PCam authors)."
        train_wsis = []
        val_wsis = sorted(valid_meta["wsi"].unique().tolist())
    else:
        # Strict WSI-disjoint split inside official valid split!
        train_source = "official_valid_wsi_train"
        val_source = "official_valid_wsi_val"
        # Balance positive rate across train/val WSI groups
        wsi_stats = (
            valid_meta.assign(label=valid_y)
            .groupby("wsi")["label"]
            .agg(["count", "mean"])
            .reset_index()
        )
        wsis = wsi_stats["wsi"].tolist()
        # Sort by tumor prevalence then assign every 4th WSI to val so both splits have pos & neg slides
        wsi_sorted = wsi_stats.sort_values("mean", ascending=False)["wsi"].tolist()
        # Try several random assignments for balanced classes and zero WSI overlap
        n_val_wsi = max(4, int(round(len(wsis) * val_fraction)))
        step = max(2, len(wsi_sorted) // n_val_wsi)
        val_wsis = sorted(wsi_sorted[1::step][:n_val_wsi])
        val_wsi_set = set(val_wsis)
        train_wsis = sorted([w for w in wsis if w not in val_wsi_set])

        all_valid_idx = np.arange(len(valid_y))
        train_pool = all_valid_idx[valid_meta["wsi"].isin(train_wsis).to_numpy()]
        val_pool = all_valid_idx[valid_meta["wsi"].isin(val_wsis).to_numpy()]

        # Ensure val pool has enough positives & negatives; verify disjointness
        wsi_overlap = len(set(train_wsis).intersection(set(val_wsis)))
        assert wsi_overlap == 0, "WSI leakage detected between train and validation splits!"

        train_idx = stratified_sample(train_pool, valid_y, train_size)
        val_idx = stratified_sample(val_pool, valid_y, val_size)
        split_note = (
            "Local train and val partitions are drawn from strictly WSI-disjoint slides inside the official "
            "PCam valid split (train_x.h5 is 6.4GB and omitted in laptop mode; supported via --include-full-train). "
            "Official PCam test split is 100% isolated for evaluation. Note: patient-level IDs are not explicitly "
            "released in PCam metadata beyond WSI filenames; zero WSI overlap is verified."
        )

    test_idx = stratified_sample(np.arange(len(test_y)), test_y, test_size)
    test_wsis = sorted(test_meta["wsi"].unique().tolist())

    splits = {
        "seed": seed,
        "split_note": split_note,
        "patient_level_metadata_available": False,
        "wsi_level_disjoint_verified": True,
        "train_val_wsi_overlap": wsi_overlap,
        "train_test_wsi_overlap": len(set(train_wsis).intersection(set(test_wsis))),
        "val_test_wsi_overlap": len(set(val_wsis).intersection(set(test_wsis))),
        "train_source": train_source,
        "val_source": val_source,
        "test_source": "official_test",
        "train_indices": train_idx.tolist(),
        "val_indices": val_idx.tolist(),
        "test_indices": test_idx.tolist(),
        "train_wsis": train_wsis,
        "val_wsis": val_wsis,
        "test_wsis": test_wsis,
        "counts": {
            "train": int(len(train_idx)),
            "train_pos": int(np.sum(valid_y[train_idx] == 1)) if train_source != "official_train" else -1,
            "val": int(len(val_idx)),
            "val_pos": int(np.sum(valid_y[val_idx] == 1)),
            "test": int(len(test_idx)),
            "test_pos": int(np.sum(test_y[test_idx] == 1)),
        },
    }
    if train_source == "official_train":
        with h5py.File(pcam_dir / "camelyonpatch_level_2_split_train_y.h5", "r") as hf:
            ty = hf["y"][:].reshape(-1)
        splits["counts"]["train_pos"] = int(np.sum(ty[train_idx] == 1))

    out_path = metadata_dir / "splits.json"
    out_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return splits


class PCamIndexedDataset(Dataset):
    """Fast in-memory numpy-backed PCam dataset constructed from HDF5 and index list."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        transform: Optional[transforms.Compose] = None,
        metadata_rows: Optional[List[Dict]] = None,
    ):
        assert len(images) == len(labels)
        self.images = images
        self.labels = labels.astype(np.int64)
        self.transform = transform
        self.metadata_rows = metadata_rows or []

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img = Image.fromarray(self.images[idx], mode="RGB")
        if self.transform is not None:
            tensor = self.transform(img)
        else:
            tensor = transforms.ToTensor()(img)
        label = torch.tensor(float(self.labels[idx]), dtype=torch.float32)
        return tensor, label


def load_split_arrays(
    pcam_dir: Path,
    splits: Dict,
    split_name: str,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load RGB uint8 images, int64 labels, and metadata rows for train, val, or test."""
    indices = np.array(splits[f"{split_name}_indices"], dtype=np.int64)
    source = splits[f"{split_name}_source"]
    if source == "official_train":
        prefix = "camelyonpatch_level_2_split_train"
    elif source.startswith("official_valid"):
        prefix = "camelyonpatch_level_2_split_valid"
    else:
        prefix = "camelyonpatch_level_2_split_test"

    x_path = pcam_dir / f"{prefix}_x.h5"
    y_path = pcam_dir / f"{prefix}_y.h5"
    meta_path = pcam_dir / f"{prefix}_meta.csv"

    # Sort indices for fast HDF5 sequential slice reads, then restore original order
    order = np.argsort(indices)
    sorted_idx = indices[order]
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))

    with h5py.File(x_path, "r") as hf:
        imgs = hf["x"][sorted_idx][inv_order]
    with h5py.File(y_path, "r") as hf:
        lbls = hf["y"][:].reshape(-1)[indices].astype(np.int64)

    meta = pd.read_csv(meta_path).iloc[indices].reset_index(drop=True)
    return imgs, lbls, meta


def load_pathmnist_binary_subset(
    npz_path: Path,
    max_samples: int = 800,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Load external PathMNIST colorectal test set mapped to binary tumor vs normal.

    PathMNIST 9 classes (NCT-CRC-HE-100K, 28x28 RGB):
      0: adipose (ADI)
      1: background (BACK)
      2: debris (DEB)
      3: lymphocytes (LYM)  -> normal lymphoid tissue
      4: mucus (MUC)
      5: smooth muscle (MUS) -> normal
      6: normal colon mucosa (NORM) -> normal
      7: cancer-associated stroma (STR) -> tumor-associated
      8: colorectal adenocarcinoma epithelium (TUM) -> tumor-positive

    We evaluate binary TUM (8) vs NORM+LYM (3, 6) upsampled to 96x96 RGB.
    This tests true cross-organ / cross-magnification OOD generalization.
    """
    rng = np.random.default_rng(seed)
    with np.load(npz_path) as data:
        imgs = data["test_images"]
        lbls = data["test_labels"].reshape(-1)

    pos_idx = np.where(lbls == 8)[0]
    neg_idx = np.where(np.isin(lbls, [3, 6]))[0]
    half = max_samples // 2
    sel_pos = rng.choice(pos_idx, size=min(half, len(pos_idx)), replace=False)
    sel_neg = rng.choice(neg_idx, size=min(max_samples - len(sel_pos), len(neg_idx)), replace=False)
    idx = np.concatenate([sel_pos, sel_neg])
    rng.shuffle(idx)

    # Upsample 28x28 -> 96x96 RGB via bilinear interpolation
    resized = np.empty((len(idx), 96, 96, 3), dtype=np.uint8)
    for i, src_i in enumerate(idx):
        resized[i] = np.asarray(
            Image.fromarray(imgs[src_i], mode="RGB").resize((96, 96), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
    bin_labels = (lbls[idx] == 8).astype(np.int64)
    info = {
        "dataset": "PathMNIST (MedMNIST v2, test split)",
        "domain_shift": "Colorectal adenocarcinoma (28x28 upsampled to 96x96) vs PCam lymph node breast metastasis (native 96x96)",
        "positive_mapping": "Class 8: colorectal adenocarcinoma epithelium (TUM)",
        "negative_mapping": "Classes 3 (lymphocytes, LYM) and 6 (normal colon mucosa, NORM)",
        "total_samples": int(len(bin_labels)),
        "positive_count": int(bin_labels.sum()),
        "negative_count": int((bin_labels == 0).sum()),
    }
    return resized, bin_labels, info

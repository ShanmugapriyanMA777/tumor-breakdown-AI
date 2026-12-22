"""Exploratory Data Analysis (EDA), WSI-leakage audit, sample export, and charts.

Outputs:
- dataset/metadata/eda_summary.json
- dataset/metadata/splits.json
- dataset/processed/samples/*.png (real patches for the Dataset Explorer UI)
- reports/figures/eda_*.png (publication-grade matplotlib figures)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.preprocessing.dataset import (
    check_array_integrity,
    create_wsi_disjoint_splits,
    detect_exact_duplicates,
    load_split_arrays,
)
from src.quality_assessment.image_quality import assess_image_quality


def run_eda(config_path: Path = PROJECT_ROOT / "config.yaml") -> Dict:
    cfg = load_config(config_path)
    pcam_dir = resolve_path(cfg["paths"]["raw_pcam"])
    meta_dir = resolve_path(cfg["paths"]["metadata"])
    samples_dir = resolve_path(cfg["paths"]["samples"])
    figures_dir = resolve_path(cfg["paths"]["figures"])
    samples_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Full official PCam metadata & label audit (all 327,680 patches!)
    official_stats: Dict[str, Dict] = {}
    wsi_sets: Dict[str, set] = {}
    for split in ("train", "valid", "test"):
        y_file = pcam_dir / f"camelyonpatch_level_2_split_{split}_y.h5"
        m_file = pcam_dir / f"camelyonpatch_level_2_split_{split}_meta.csv"
        if not y_file.exists() or not m_file.exists():
            continue
        with h5py.File(y_file, "r") as hf:
            y_all = hf["y"][:].reshape(-1)
        meta_df = pd.read_csv(m_file)
        wsi_col = meta_df["wsi"].astype(str)
        wsi_sets[split] = set(wsi_col.unique().tolist())
        official_stats[split] = {
            "total_patches": int(len(y_all)),
            "positive_tumor": int(np.sum(y_all == 1)),
            "negative_normal": int(np.sum(y_all == 0)),
            "positive_rate": round(float(np.mean(y_all == 1)), 4),
            "unique_wsis": int(wsi_col.nunique()),
            "missing_metadata_rows": int(meta_df.isna().sum().sum()),
            "columns": list(meta_df.columns),
        }

    # Check official cross-split WSI overlap
    official_wsi_overlap = {}
    for a, b in [("train", "valid"), ("train", "test"), ("valid", "test")]:
        if a in wsi_sets and b in wsi_sets:
            overlap = sorted(list(wsi_sets[a].intersection(wsi_sets[b])))
            official_wsi_overlap[f"{a}_{b}"] = {"count": len(overlap), "wsis": overlap[:10]}

    # 2. Build reproducible WSI-disjoint splits for local training/evaluation
    sub = cfg["dataset"]["cpu_subset"]
    splits = create_wsi_disjoint_splits(
        pcam_dir=pcam_dir,
        metadata_dir=meta_dir,
        train_size=int(sub["train_size"]),
        val_size=int(sub["val_size"]),
        test_size=int(sub["test_size"]),
        val_fraction=float(sub["fallback_val_fraction"]),
        seed=int(cfg["project"]["seed"]),
    )

    # 3. Inspect actual pixel arrays for train/val/test partitions
    partition_checks = {}
    channel_means = {}
    channel_stds = {}
    quality_summary = {}
    sample_catalog: List[Dict] = []

    train_imgs_ref = None
    for part in ("train", "val", "test"):
        imgs, lbls, meta = load_split_arrays(pcam_dir, splits, part)
        integrity = check_array_integrity(imgs, lbls)
        dups = detect_exact_duplicates(imgs)
        partition_checks[part] = {**integrity, "duplicates": dups}

        norm = imgs.astype(np.float32) / 255.0
        channel_means[part] = [round(float(norm[:, :, :, c].mean()), 4) for c in range(3)]
        channel_stds[part] = [round(float(norm[:, :, :, c].std()), 4) for c in range(3)]

        # Quality audit on a deterministic sample (up to 400 patches per split)
        q_n = min(len(imgs), 400)
        q_statuses = {"pass": 0, "warning": 0, "fail": 0}
        blur_vals, bright_vals, contrast_vals = [], [], []
        for i in range(q_n):
            qr = assess_image_quality(imgs[i])
            q_statuses[qr.status] += 1
            blur_vals.append(qr.blur_laplacian_var)
            bright_vals.append(qr.mean_brightness)
            contrast_vals.append(qr.contrast_std)
        quality_summary[part] = {
            "checked": q_n,
            "status_counts": q_statuses,
            "blur_median": round(float(np.median(blur_vals)), 2),
            "brightness_mean": round(float(np.mean(bright_vals)), 2),
            "contrast_mean": round(float(np.mean(contrast_vals)), 2),
        }

        if part == "train":
            train_imgs_ref = (imgs, lbls)

        # Export 8 real tumor + 8 real normal patches from test split (plus 4 from train) for UI Dataset Explorer
        if part == "test":
            pos_pos = np.where(lbls == 1)[0][:12]
            neg_pos = np.where(lbls == 0)[0][:12]
            for k, idx_i in enumerate(np.concatenate([pos_pos, neg_pos])):
                label_int = int(lbls[idx_i])
                cls_name = "tumor" if label_int == 1 else "normal"
                fname = f"pcam_test_{cls_name}_{k:02d}.png"
                Image.fromarray(imgs[idx_i], mode="RGB").save(samples_dir / fname)
                wsi_val = str(meta.iloc[idx_i]["wsi"]) if "wsi" in meta.columns else "unknown"
                sample_catalog.append({
                    "id": fname.replace(".png", ""),
                    "filename": fname,
                    "split": "official_test",
                    "label": label_int,
                    "class_name": "Tumor" if label_int == 1 else "Normal",
                    "wsi": wsi_val,
                    "coord_x": int(meta.iloc[idx_i]["coord_x"]) if "coord_x" in meta.columns else None,
                    "coord_y": int(meta.iloc[idx_i]["coord_y"]) if "coord_y" in meta.columns else None,
                    "width": 96,
                    "height": 96,
                })

    # 4. Generate publication-grade matplotlib EDA charts
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})

    # Chart 1: Official vs Active Split Class Distribution
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    sp_names = [s for s in ("train", "valid", "test") if s in official_stats]
    pos_counts = [official_stats[s]["positive_tumor"] for s in sp_names]
    neg_counts = [official_stats[s]["negative_normal"] for s in sp_names]
    x = np.arange(len(sp_names))
    w = 0.36
    axes[0].bar(x - w/2, neg_counts, w, label="Normal (0)", color="#475569")
    axes[0].bar(x + w/2, pos_counts, w, label="Tumor (1)", color="#0F766E")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s.capitalize() for s in sp_names])
    axes[0].set_ylabel("Patch Count")
    axes[0].set_title("Official PCam Corpus (327,680 Patches)")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", color="#E2E8F0", linewidth=0.7)

    p_names = ["train", "val", "test"]
    p_pos = [partition_checks[p]["positive_count"] for p in p_names]
    p_neg = [partition_checks[p]["negative_count"] for p in p_names]
    xp = np.arange(len(p_names))
    axes[1].bar(xp - w/2, p_neg, w, label="Normal (0)", color="#475569")
    axes[1].bar(xp + w/2, p_pos, w, label="Tumor (1)", color="#0F766E")
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(["Train (WSI-disjoint)", "Val (WSI-disjoint)", "Official Test"])
    axes[1].set_ylabel("Patch Count")
    axes[1].set_title("Active Experiment Partition (Zero WSI Overlap)")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", color="#E2E8F0", linewidth=0.7)
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_class_distribution.png", dpi=150)
    plt.close(fig)

    # Chart 2: RGB Channel Intensity Distribution (Train)
    if train_imgs_ref is not None:
        t_imgs, t_lbls = train_imgs_ref
        fig, ax = plt.subplots(figsize=(7.5, 4.0))
        colors = ["#DC2626", "#16A34A", "#2563EB"]
        names = ["Red", "Green", "Blue"]
        for c in range(3):
            vals = t_imgs[:800, :, :, c].ravel()
            hist, edges = np.histogram(vals, bins=64, range=(0, 255), density=True)
            ax.plot(edges[:-1], hist, color=colors[c], linewidth=1.8, label=f"{names[c]} (mean={channel_means['train'][c]:.3f})")
        ax.set_xlabel("Pixel Intensity (0–255)")
        ax.set_ylabel("Density")
        ax.set_title("PCam RGB Channel Distributions (H&E Tissue Patches)")
        ax.legend(frameon=False)
        ax.grid(axis="y", color="#E2E8F0", linewidth=0.7)
        fig.tight_layout()
        fig.savefig(figures_dir / "eda_rgb_histograms.png", dpi=150)
        plt.close(fig)

        # Chart 3: Sample Patches Grid (Tumor vs Normal)
        fig, axes = plt.subplots(2, 6, figsize=(10.5, 3.8))
        pos_i = np.where(t_lbls == 1)[0][:6]
        neg_i = np.where(t_lbls == 0)[0][:6]
        for j in range(6):
            axes[0, j].imshow(t_imgs[neg_i[j]])
            axes[0, j].axis("off")
            if j == 0:
                axes[0, j].set_title("Normal (0)", loc="left", fontsize=10, fontweight="bold")
            axes[1, j].imshow(t_imgs[pos_i[j]])
            axes[1, j].axis("off")
            if j == 0:
                axes[1, j].set_title("Tumor (1)", loc="left", fontsize=10, fontweight="bold", color="#991B1B")
        fig.suptitle("Representative PCam Histopathology Patches (96×96 RGB, Level 2 / 10×)", fontsize=11)
        fig.tight_layout()
        fig.savefig(figures_dir / "eda_sample_patches.png", dpi=150)
        plt.close(fig)

    # Save RGB distribution bins for interactive Recharts in Dataset Explorer
    rgb_bins = []
    if train_imgs_ref is not None:
        t_imgs, _ = train_imgs_ref
        edges = np.linspace(0, 256, 33)
        h_r, _ = np.histogram(t_imgs[:600, :, :, 0], bins=edges, density=True)
        h_g, _ = np.histogram(t_imgs[:600, :, :, 1], bins=edges, density=True)
        h_b, _ = np.histogram(t_imgs[:600, :, :, 2], bins=edges, density=True)
        for i in range(len(h_r)):
            rgb_bins.append({
                "bin": int(edges[i]),
                "r": round(float(h_r[i]) * 1000, 3),
                "g": round(float(h_g[i]) * 1000, 3),
                "b": round(float(h_b[i]) * 1000, 3),
            })

    summary = {
        "dataset_name": "PatchCamelyon (PCam)",
        "source_zenodo": "https://zenodo.org/records/2546921",
        "image_dimensions": [96, 96, 3],
        "official_splits": official_stats,
        "official_wsi_overlap": official_wsi_overlap,
        "active_splits": {
            "split_note": splits["split_note"],
            "patient_level_metadata_available": splits["patient_level_metadata_available"],
            "wsi_level_disjoint_verified": splits["wsi_level_disjoint_verified"],
            "train_val_wsi_overlap": splits["train_val_wsi_overlap"],
            "train_test_wsi_overlap": splits["train_test_wsi_overlap"],
            "val_test_wsi_overlap": splits["val_test_wsi_overlap"],
            "train_wsi_count": len(splits["train_wsis"]),
            "val_wsi_count": len(splits["val_wsis"]),
            "test_wsi_count": len(splits["test_wsis"]),
        },
        "partition_integrity": partition_checks,
        "channel_means_rgb": channel_means,
        "channel_stds_rgb": channel_stds,
        "quality_summary": quality_summary,
        "rgb_histogram_bins": rgb_bins,
        "sample_catalog": sample_catalog,
    }

    (meta_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (meta_dir / "sample_catalog.json").write_text(json.dumps(sample_catalog, indent=2), encoding="utf-8")
    print("[EDA DONE] Saved eda_summary.json, splits.json, sample PNGs, and EDA figures.", flush=True)
    return summary


if __name__ == "__main__":
    run_eda()

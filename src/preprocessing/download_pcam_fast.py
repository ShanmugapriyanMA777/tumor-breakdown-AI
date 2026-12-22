"""Fast PatchCamelyon (PCam) & PathMNIST downloader using Hugging Face Parquet mirror.

Downloads the compact Parquet versions of official PCam validation (140 MB) and
test (136 MB) splits (5.8x smaller than raw Zenodo .h5.gz), verifies exact label
match against the official Zenodo y.h5 & meta.csv files, converts them into
standard PCam HDF5 format (uint8 [N, 96, 96, 3]), and downloads PathMNIST (206 MB)
for external cross-organ OOD evaluation.
"""

from __future__ import annotations

import io
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import h5py
import numpy as np
import pyarrow.parquet as pq
import requests
from PIL import Image

HF_BASE = "https://huggingface.co/datasets/zacharielegault/PatchCamelyon/resolve/main/data"
ZENODO_META_BASE = "https://zenodo.org/api/records/2546921/files"
PATHMNIST_URL = "https://zenodo.org/records/10519652/files/pathmnist.npz?download=1"


def download_file(url: str, dest: Path, expected_size: Optional[int] = None) -> Dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        print(f"[SKIP] {dest.name} already exists ({dest.stat().st_size/1e6:.2f} MB)", flush=True)
        return {"file": dest.name, "size_bytes": dest.stat().st_size, "skipped": True}
    part = dest.with_suffix(dest.suffix + ".part")
    resume = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "HistoVision-AI/1.0"}
    if resume > 0:
        headers["Range"] = f"bytes={resume}-"
    t0 = time.time()
    mode = "ab" if resume > 0 else "wb"
    with requests.get(url, stream=True, headers=headers, timeout=60, allow_redirects=True) as r:
        r.raise_for_status()
        if r.status_code == 200 and resume > 0:
            resume = 0
            mode = "wb"
        total = int(r.headers.get("content-length", 0)) + resume
        dl = resume
        last = time.time()
        with part.open(mode) as f:
            for chunk in r.iter_content(chunk_size=512 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                dl += len(chunk)
                now = time.time()
                if now - last >= 10.0:
                    spd = (dl - resume) / max(now - t0, 1e-3) / 1e6
                    pct = dl / total * 100.0 if total else 0.0
                    print(f"  {dest.name}: {dl/1e6:.1f}/{total/1e6:.1f} MB ({pct:.1f}%) @ {spd:.2f} MB/s", flush=True)
                    last = now
    shutil.move(str(part), str(dest))
    elapsed = time.time() - t0
    sz = dest.stat().st_size
    print(f"[DONE] {dest.name}: {sz/1e6:.2f} MB in {elapsed:.1f}s ({(sz-resume)/max(elapsed,1e-3)/1e6:.2f} MB/s)", flush=True)
    return {"file": dest.name, "size_bytes": sz, "elapsed_s": round(elapsed, 2), "skipped": False}


def ensure_zenodo_metadata(pcam_dir: Path) -> None:
    """Download tiny official Zenodo y.h5.gz and meta.csv files if missing."""
    import gzip
    for split in ("train", "valid", "test"):
        y_h5 = pcam_dir / f"camelyonpatch_level_2_split_{split}_y.h5"
        if not y_h5.exists():
            gz = pcam_dir / f"camelyonpatch_level_2_split_{split}_y.h5.gz"
            download_file(f"{ZENODO_META_BASE}/camelyonpatch_level_2_split_{split}_y.h5.gz/content", gz)
            with gzip.open(gz, "rb") as src, y_h5.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            gz.unlink(missing_ok=True)
        meta_csv = pcam_dir / f"camelyonpatch_level_2_split_{split}_meta.csv"
        if not meta_csv.exists():
            download_file(f"{ZENODO_META_BASE}/camelyonpatch_level_2_split_{split}_meta.csv/content", meta_csv)


def parquet_to_h5(parquet_path: Path, out_h5_path: Path, official_y_path: Path) -> Dict:
    """Decode HF parquet images into standard PCam uint8 [N, 96, 96, 3] HDF5 and check label parity."""
    print(f"[CONVERT] {parquet_path.name} -> {out_h5_path.name} ...", flush=True)
    table = pq.read_table(parquet_path)
    cols = table.column_names
    n = table.num_rows
    print(f"  rows={n}, columns={cols}", flush=True)

    img_col = table["image"].to_pylist()
    lbl_col = np.array(table["label"].to_pylist(), dtype=np.int64)

    with h5py.File(official_y_path, "r") as hf:
        official_y = hf["y"][:].reshape(-1).astype(np.int64)

    exact_match = bool(len(lbl_col) == len(official_y) and np.array_equal(lbl_col, official_y))
    match_rate = float(np.mean(lbl_col == official_y)) if len(lbl_col) == len(official_y) else 0.0
    print(f"  label match vs official Zenodo y.h5: exact={exact_match} ({match_rate*100:.2f}%)", flush=True)

    imgs = np.empty((n, 96, 96, 3), dtype=np.uint8)
    for i, item in enumerate(img_col):
        raw_bytes = item["bytes"] if isinstance(item, dict) else item
        with Image.open(io.BytesIO(raw_bytes)) as im:
            rgb = im.convert("RGB")
            if rgb.size != (96, 96):
                rgb = rgb.resize((96, 96), Image.Resampling.BILINEAR)
            imgs[i] = np.asarray(rgb, dtype=np.uint8)

    tmp = out_h5_path.with_suffix(".h5.tmp")
    with h5py.File(tmp, "w") as hf:
        hf.create_dataset("x", data=imgs, chunks=(256, 96, 96, 3))
    shutil.move(str(tmp), str(out_h5_path))
    print(f"[H5 READY] {out_h5_path.name}: shape={imgs.shape} dtype={imgs.dtype} ({out_h5_path.stat().st_size/1e6:.1f} MB)", flush=True)

    return {
        "h5_file": out_h5_path.name,
        "rows": int(n),
        "shape": list(imgs.shape),
        "label_exact_match_zenodo": exact_match,
        "label_match_rate": round(match_rate, 6),
        "positive_count": int(lbl_col.sum()),
        "negative_count": int((lbl_col == 0).sum()),
    }


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    pcam_dir = root / "dataset" / "raw" / "pcam"
    pm_dir = root / "dataset" / "raw" / "pathmnist"
    meta_dir = root / "dataset" / "metadata"
    pcam_dir.mkdir(parents=True, exist_ok=True)
    pm_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    # Clean up partial Zenodo .gz.part files
    for p in pcam_dir.glob("*.part"):
        p.unlink(missing_ok=True)

    ensure_zenodo_metadata(pcam_dir)

    manifest = {
        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_mirror": "https://huggingface.co/datasets/zacharielegault/PatchCamelyon (derived from official Zenodo 2546921)",
        "official_metadata_source": "https://zenodo.org/records/2546921",
        "camelyon16_note": (
            "PCam patches are extracted from CAMELYON16 WSIs at 10x magnification (level 2). "
            "Original multi-hundred-GB CAMELYON16 WSI TIFFs require Grand Challenge / GigaDB registration."
        ),
        "downloads": [],
        "conversions": [],
    }

    for hf_name, split in [
        ("validation-00000-of-00001.parquet", "valid"),
        ("test-00000-of-00001.parquet", "test"),
    ]:
        h5_out = pcam_dir / f"camelyonpatch_level_2_split_{split}_x.h5"
        if h5_out.exists() and h5_out.stat().st_size > 500_000_000:
            print(f"[SKIP] {h5_out.name} already ready", flush=True)
            continue
        pq_path = pcam_dir / hf_name
        dl = download_file(f"{HF_BASE}/{hf_name}", pq_path)
        manifest["downloads"].append(dl)
        conv = parquet_to_h5(
            pq_path, h5_out, pcam_dir / f"camelyonpatch_level_2_split_{split}_y.h5"
        )
        manifest["conversions"].append(conv)
        # Remove parquet after HDF5 conversion to save disk
        pq_path.unlink(missing_ok=True)

    # External PathMNIST colorectal dataset (205.6 MB)
    pm_dest = pm_dir / "pathmnist.npz"
    pm_dl = download_file(PATHMNIST_URL, pm_dest, expected_size=205615438)
    with np.load(pm_dest) as d:
        pm_dl["keys"] = list(d.files)
        pm_dl["shapes"] = {k: list(d[k].shape) for k in d.files}
    manifest["external_pathmnist"] = {
        "source": PATHMNIST_URL,
        "license": "CC BY 4.0",
        "info": pm_dl,
    }
    print(f"[PATHMNIST OK] shapes={pm_dl['shapes']}", flush=True)

    (meta_dir / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[ALL DATA READY] Manifest written to dataset/metadata/download_manifest.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

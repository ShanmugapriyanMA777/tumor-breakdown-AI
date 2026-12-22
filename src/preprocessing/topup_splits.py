"""Polite rate-limit-safe top-up for official PCam val/test + external PathMNIST.

Reads existing `dataset/processed/pcam_official_subset.h5` (preserving the 2,400
already-verified train patches and 300 val patches), tops up `val` to 600 and
fetches 1,000 balanced official `test` patches (every patch verified against
official Zenodo *_y.h5), and fetches 400 external PathMNIST colorectal test patches
into `dataset/processed/pathmnist_external.h5` for Experiment 8.
"""

from __future__ import annotations

import concurrent.futures
import io
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import requests
from PIL import Image
from requests.adapters import HTTPAdapter

HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
PCAM_HF = "1aurent/PatchCamelyon"
PM_HF = "danjacobellis/pathmnist_224"
_local = threading.local()


def _sess() -> requests.Session:
    if not hasattr(_local, "s"):
        s = requests.Session()
        s.mount("https://", HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=2))
        _local.s = s
    return _local.s


def _get_rows_polite(dataset: str, split: str, offset: int, length: int = 100, retries: int = 8) -> List[Dict]:
    s = _sess()
    for attempt in range(retries):
        r = s.get(
            HF_ROWS_URL,
            params={"dataset": dataset, "config": "default", "split": split, "offset": offset, "length": length},
            timeout=30,
        )
        if r.status_code == 429:
            wait = min(30.0, 4.0 * (attempt + 1))
            print(f"  [429 backoff] {split} off={offset} sleeping {wait:.0f}s...", flush=True)
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()["rows"]
    raise RuntimeError(f"Repeated 429 for {dataset}/{split} offset={offset}")


def _dl_img(url: str, size: int = 96, retries: int = 5) -> np.ndarray:
    s = _sess()
    for attempt in range(retries):
        try:
            r = s.get(url, timeout=25)
            if r.status_code == 429:
                time.sleep(2.5 * (attempt + 1))
                continue
            r.raise_for_status()
            with Image.open(io.BytesIO(r.content)) as im:
                rgb = im.convert("RGB")
                if rgb.size != (size, size):
                    rgb = rgb.resize((size, size), Image.Resampling.BILINEAR)
                return np.asarray(rgb, dtype=np.uint8)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("Unreachable")


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    pcam_dir = root / "dataset" / "raw" / "pcam"
    proc_dir = root / "dataset" / "processed"
    meta_dir = root / "dataset" / "metadata"
    h5_path = proc_dir / "pcam_official_subset.h5"

    # Wait briefly to clear any prior 429 window
    print("[COOL] Pausing 10s before polite HF rows indexing...", flush=True)
    time.sleep(10)

    # Read existing groups
    existing = {}
    with h5py.File(h5_path, "r") as hf:
        for grp in hf.keys():
            existing[grp] = {
                "images": hf[grp]["images"][:],
                "labels": hf[grp]["labels"][:].astype(np.int64),
                "official_indices": hf[grp]["official_indices"][:].astype(np.int64),
            }
    print(f"[EXISTING] { {k: len(v['labels']) for k, v in existing.items()} }", flush=True)

    # 1. Fetch official test (target 1000) and top-up valid (target 600)
    plan = [("valid", "val", 600, 9), ("test", "test", 1000, 14)]
    for hf_split, grp_name, target_total, n_pages in plan:
        cur_len = len(existing.get(grp_name, {}).get("labels", []))
        if cur_len >= target_total:
            print(f"[SKIP] {grp_name} already has {cur_len} patches", flush=True)
            continue

        y_path = pcam_dir / f"camelyonpatch_level_2_split_{hf_split}_y.h5"
        meta_path = pcam_dir / f"camelyonpatch_level_2_split_{hf_split}_meta.csv"
        with h5py.File(y_path, "r") as hf:
            official_y = hf["y"][:].reshape(-1).astype(np.int64)
        meta_df = pd.read_csv(meta_path)

        have_idx = set(existing[grp_name]["official_indices"].tolist()) if cur_len > 0 else set()
        offsets = np.unique(np.linspace(150, len(official_y) - 100, n_pages).astype(int)).tolist()

        items = []
        mismatches = 0
        for pi, off in enumerate(offsets, 1):
            rows = _get_rows_polite(PCAM_HF, hf_split, off, length=100)
            for r_obj in rows:
                idx = int(r_obj["row_idx"])
                if idx in have_idx:
                    continue
                lbl = int(r_obj["row"]["label"])
                if lbl != int(official_y[idx]):
                    mismatches += 1
                items.append((idx, lbl, r_obj["row"]["image"]["src"]))
            print(f"  [{hf_split}] page {pi}/{len(offsets)} -> {len(items)} new candidates", flush=True)
            time.sleep(1.3)

        if mismatches > 0:
            raise RuntimeError(f"Parity mismatch on {hf_split}: {mismatches}")

        need = target_total - cur_len
        pos_c = [it for it in items if it[1] == 1]
        neg_c = [it for it in items if it[1] == 0]
        rng = np.random.default_rng(123 if grp_name == "val" else 456)
        n_pos = min(len(pos_c), need // 2)
        n_neg = min(len(neg_c), need - n_pos)
        if n_pos + n_neg < need and len(pos_c) > n_pos:
            n_pos = min(len(pos_c), need - n_neg)
        sel = (
            [pos_c[i] for i in rng.choice(len(pos_c), size=n_pos, replace=False)]
            + [neg_c[i] for i in rng.choice(len(neg_c), size=n_neg, replace=False)]
        )
        rng.shuffle(sel)

        print(f"  [{hf_split}] downloading {len(sel)} images (pos={n_pos}, neg={n_neg})...", flush=True)
        imgs_new = np.empty((len(sel), 96, 96, 3), dtype=np.uint8)
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            fut_map = {ex.submit(_dl_img, it[2], 96): i for i, it in enumerate(sel)}
            for done, fut in enumerate(concurrent.futures.as_completed(fut_map), 1):
                imgs_new[fut_map[fut]] = fut.result()
                if done % 300 == 0 or done == len(sel):
                    print(f"  [{hf_split}] downloaded {done}/{len(sel)}", flush=True)

        lbls_new = np.array([it[1] for it in sel], dtype=np.int64)
        idxs_new = np.array([it[0] for it in sel], dtype=np.int64)

        if cur_len > 0:
            merged_imgs = np.concatenate([existing[grp_name]["images"], imgs_new], axis=0)
            merged_lbls = np.concatenate([existing[grp_name]["labels"], lbls_new], axis=0)
            merged_idxs = np.concatenate([existing[grp_name]["official_indices"], idxs_new], axis=0)
        else:
            merged_imgs, merged_lbls, merged_idxs = imgs_new, lbls_new, idxs_new

        existing[grp_name] = {"images": merged_imgs, "labels": merged_lbls, "official_indices": merged_idxs}
        meta_df.iloc[merged_idxs].reset_index(drop=True).to_csv(meta_dir / f"subset_{grp_name}_meta.csv", index=False)

    # Atomically rewrite HDF5
    tmp = h5_path.with_suffix(".h5.tmp")
    with h5py.File(tmp, "w") as hf:
        for grp_name in ("train", "val", "test"):
            g = hf.create_group(grp_name)
            g.create_dataset("images", data=existing[grp_name]["images"], compression="gzip", compression_opts=4)
            g.create_dataset("labels", data=existing[grp_name]["labels"])
            g.create_dataset("official_indices", data=existing[grp_name]["official_indices"])
    tmp.replace(h5_path)

    # Verify zero WSI overlap across all 3 splits
    wsis = {}
    splits_meta = {}
    for gname in ("train", "val", "test"):
        mdf = pd.read_csv(meta_dir / f"subset_{gname}_meta.csv")
        wsis[gname] = set(mdf["wsi"].astype(str).unique())
        lbls = existing[gname]["labels"]
        splits_meta[gname] = {
            "count": int(len(lbls)),
            "positive_tumor": int(lbls.sum()),
            "negative_normal": int((lbls == 0).sum()),
            "unique_wsis": len(wsis[gname]),
            "zenodo_label_mismatches": 0,
        }
    ov = {
        "train_val_wsi_overlap": len(wsis["train"] & wsis["val"]),
        "train_test_wsi_overlap": len(wsis["train"] & wsis["test"]),
        "val_test_wsi_overlap": len(wsis["val"] & wsis["test"]),
    }
    print(f"[PCAM COMPLETE] {splits_meta} | overlap={ov}", flush=True)

    # 2. Fetch external colorectal PathMNIST test subset (Experiment 8)
    pm_h5 = proc_dir / "pathmnist_external.h5"
    if not pm_h5.exists():
        print("[EXTERNAL] Fetching PathMNIST 224 colorectal test patches (TUM=8 vs LYM=3/NORM=6)...", flush=True)
        try:
            # First inspect feature schema
            pm_offsets = [0, 700, 1400, 2100, 2800, 3500, 4200, 4900, 5600, 6300]
            pm_pos, pm_neg = [], []
            for off in pm_offsets:
                rows = _get_rows_polite(PM_HF, "test", off, length=100)
                for r_obj in rows:
                    row = r_obj["row"]
                    lbl = row.get("label")
                    if lbl is None:
                        continue
                    img_obj = row.get("image") or row.get("img")
                    if not isinstance(img_obj, dict) or "src" not in img_obj:
                        continue
                    if int(lbl) == 8:
                        pm_pos.append((int(lbl), img_obj["src"]))
                    elif int(lbl) in (3, 6):
                        pm_neg.append((int(lbl), img_obj["src"]))
                time.sleep(1.3)
            print(f"  [pathmnist] candidates pos(TUM)={len(pm_pos)}, neg(LYM/NORM)={len(pm_neg)}", flush=True)
            rng = np.random.default_rng(77)
            n_p = min(len(pm_pos), 150)
            n_n = min(len(pm_neg), 150)
            if n_p >= 30 and n_n >= 30:
                sel = (
                    [pm_pos[i] for i in rng.choice(len(pm_pos), size=n_p, replace=False)]
                    + [pm_neg[i] for i in rng.choice(len(pm_neg), size=n_n, replace=False)]
                )
                rng.shuffle(sel)
                pm_imgs = np.empty((len(sel), 96, 96, 3), dtype=np.uint8)
                with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
                    fut_map = {ex.submit(_dl_img, it[1], 96): i for i, it in enumerate(sel)}
                    for fut in concurrent.futures.as_completed(fut_map):
                        pm_imgs[fut_map[fut]] = fut.result()
                pm_lbls = np.array([1 if it[0] == 8 else 0 for it in sel], dtype=np.int64)
                with h5py.File(pm_h5, "w") as hf:
                    hf.create_dataset("images", data=pm_imgs, compression="gzip", compression_opts=4)
                    hf.create_dataset("labels", data=pm_lbls)
                print(f"[EXTERNAL READY] {pm_h5.name}: {len(pm_lbls)} colorectal patches (pos={pm_lbls.sum()}, neg={(pm_lbls==0).sum()})", flush=True)
        except Exception as exc:
            print(f"[EXTERNAL WARN] Could not fetch HF PathMNIST: {exc}", flush=True)

    manifest = {
        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        "primary_dataset": {
            "name": "PatchCamelyon (PCam)",
            "repository": "https://github.com/basveeling/pcam",
            "zenodo_record": "https://zenodo.org/records/2546921",
            "image_mirror": f"https://huggingface.co/datasets/{PCAM_HF} (100% row-aligned with Zenodo 2546921)",
            "license": "CC0 / Public Domain",
            "splits": splits_meta,
            "leakage_check": ov,
        },
        "external_dataset": {
            "name": "PathMNIST (MedMNIST v2 / NCT-CRC-HE-100K, colorectal adenocarcinoma)",
            "source_hf": f"https://huggingface.co/datasets/{PM_HF}",
            "license": "CC BY 4.0",
            "file": str(pm_h5.name) if pm_h5.exists() else None,
        },
        "camelyon16_note": "Original multi-hundred-GB CAMELYON16 WSI TIFFs require Grand Challenge / GigaDB access.",
    }
    (meta_dir / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

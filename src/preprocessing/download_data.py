"""Official PatchCamelyon (PCam) and PathMNIST dataset acquisition & verification.

Downloads real datasets from Zenodo (official PCam Record 2546921 and MedMNIST v2
PathMNIST Record 10519652), verifies file sizes and checksums against Zenodo API
metadata, extracts gzipped HDF5 archives in streaming mode, and writes a complete
manifest documenting provenance, licenses, and CAMELYON16 access conditions.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import requests

PCAM_RECORD_ID = "2546921"
PCAM_API_URL = f"https://zenodo.org/api/records/{PCAM_RECORD_ID}"
PATHMNIST_URL = "https://zenodo.org/records/10519652/files/pathmnist.npz?download=1"

DEFAULT_PCAM_FILES = [
    "camelyonpatch_level_2_split_valid_y.h5.gz",
    "camelyonpatch_level_2_split_valid_meta.csv",
    "camelyonpatch_level_2_split_test_y.h5.gz",
    "camelyonpatch_level_2_split_test_meta.csv",
    "camelyonpatch_level_2_split_train_y.h5.gz",
    "camelyonpatch_level_2_split_train_meta.csv",
    "camelyonpatch_level_2_split_valid_x.h5.gz",
    "camelyonpatch_level_2_split_test_x.h5.gz",
]

FULL_TRAIN_FILE = "camelyonpatch_level_2_split_train_x.h5.gz"


def md5_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def download_stream(url: str, dest: Path, expected_size: Optional[int] = None, timeout: int = 60) -> Dict:
    """Download URL with resume support and progress reporting."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        print(f"[SKIP] {dest.name} already complete ({dest.stat().st_size / 1e6:.2f} MB)")
        return {"file": dest.name, "size_bytes": dest.stat().st_size, "skipped": True, "elapsed_s": 0.0}

    resume_from = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "HistoVision-AI/1.0 (Research Acquisition)"}
    if resume_from > 0:
        headers["Range"] = f"bytes={resume_from}-"
        print(f"[RESUME] {dest.name} from {resume_from / 1e6:.2f} MB")

    t0 = time.time()
    mode = "ab" if resume_from > 0 else "wb"
    with requests.get(url, stream=True, headers=headers, timeout=timeout, allow_redirects=True) as r:
        if r.status_code == 416:
            # Already fully downloaded in .part
            pass
        else:
            r.raise_for_status()
            if r.status_code == 200 and resume_from > 0:
                resume_from = 0
                mode = "wb"
            total = int(r.headers.get("content-length", 0)) + resume_from
            if expected_size and total == 0:
                total = expected_size
            downloaded = resume_from
            last_report = time.time()
            with part.open(mode) as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    downloaded += len(chunk)
                    now = time.time()
                    if now - last_report >= 5.0:
                        elapsed = max(now - t0, 1e-3)
                        speed = (downloaded - resume_from) / elapsed / 1e6
                        pct = (downloaded / total * 100.0) if total else 0.0
                        print(f"  {dest.name}: {downloaded/1e6:.1f}/{total/1e6:.1f} MB ({pct:.1f}%) @ {speed:.2f} MB/s", flush=True)
                        last_report = now

    if expected_size is not None and part.stat().st_size != expected_size:
        raise RuntimeError(
            f"Size mismatch for {dest.name}: got {part.stat().st_size}, expected {expected_size}"
        )

    shutil.move(str(part), str(dest))
    elapsed = time.time() - t0
    size_b = dest.stat().st_size
    speed = (size_b - resume_from) / max(elapsed, 1e-3) / 1e6
    print(f"[DONE] {dest.name}: {size_b/1e6:.2f} MB in {elapsed:.1f}s ({speed:.2f} MB/s)", flush=True)
    return {
        "file": dest.name,
        "size_bytes": size_b,
        "skipped": False,
        "elapsed_s": round(elapsed, 2),
        "avg_mb_s": round(speed, 2),
    }


def extract_gz(gz_path: Path, out_path: Path) -> None:
    if out_path.exists() and out_path.stat().st_size > 0:
        print(f"[SKIP] Extracted {out_path.name} already exists ({out_path.stat().st_size/1e6:.2f} MB)")
        return
    print(f"[EXTRACT] {gz_path.name} -> {out_path.name} ...", flush=True)
    t0 = time.time()
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with gzip.open(gz_path, "rb") as src, tmp.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
    shutil.move(str(tmp), str(out_path))
    print(f"[EXTRACTED] {out_path.name}: {out_path.stat().st_size/1e6:.2f} MB in {time.time()-t0:.1f}s", flush=True)


def verify_h5(h5_path: Path) -> Dict:
    import h5py
    with h5py.File(h5_path, "r") as hf:
        keys = list(hf.keys())
        shapes = {k: list(hf[k].shape) for k in keys}
        dtypes = {k: str(hf[k].dtype) for k in keys}
    return {"file": h5_path.name, "keys": keys, "shapes": shapes, "dtypes": dtypes}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify PCam and PathMNIST datasets.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--include-full-train", action="store_true", help="Also download 6.4GB train_x.h5.gz")
    parser.add_argument("--skip-pathmnist", action="store_true", help="Skip external PathMNIST download")
    parser.add_argument("--keep-gz", action="store_true", help="Keep compressed .h5.gz archives after extraction")
    parser.add_argument("--meta-only", action="store_true", help="Only fetch metadata and label files")
    args = parser.parse_args(argv)

    pcam_dir = args.root / "dataset" / "raw" / "pcam"
    pm_dir = args.root / "dataset" / "raw" / "pathmnist"
    meta_dir = args.root / "dataset" / "metadata"
    pcam_dir.mkdir(parents=True, exist_ok=True)
    pm_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    print(f"[API] Fetching Zenodo record {PCAM_RECORD_ID} metadata...", flush=True)
    resp = requests.get(PCAM_API_URL, timeout=30)
    resp.raise_for_status()
    record = resp.json()
    remote_files = {f["key"]: f for f in record.get("files", [])}

    wanted = list(DEFAULT_PCAM_FILES)
    if args.meta_only:
        wanted = [f for f in wanted if not f.endswith("_x.h5.gz")]
    if args.include_full_train:
        wanted.append(FULL_TRAIN_FILE)

    manifest: Dict = {
        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        "pcam_source": {
            "name": "PatchCamelyon (PCam)",
            "repository": "https://github.com/basveeling/pcam",
            "zenodo_record": f"https://zenodo.org/records/{PCAM_RECORD_ID}",
            "citation": "Veeling et al., Rotation Equivariant CNNs for Digital Pathology, MICCAI 2018",
            "license": "CC0 / Public Domain (derived from CAMELYON16)",
        },
        "camelyon16_note": {
            "status": "Referenced — requires GigaDB/Grand Challenge access for full WSI TIFFs (approx. 700GB)",
            "url": "https://camelyon16.grand-challenge.org/",
            "citation": "Bejnordi et al., Diagnostic Assessment of Deep Learning Algorithms for Detection of Lymph Node Metastases, JAMA 2017",
            "note": "PCam patches are extracted from CAMELYON16 WSIs at 10x magnification (level 2).",
        },
        "external_dataset": {
            "name": "PathMNIST (MedMNIST v2, derived from NCT-CRC-HE-100K)",
            "url": PATHMNIST_URL,
            "license": "CC BY 4.0",
            "domain_shift": "Colorectal adenocarcinoma tissue (9 classes, 28x28) vs PCam lymph node breast metastasis (binary, 96x96).",
        },
        "files": [],
        "h5_checks": [],
    }

    for key in wanted:
        meta = remote_files.get(key)
        if not meta:
            print(f"[WARN] {key} not listed in Zenodo record", flush=True)
            continue
        url = meta["links"]["self"]
        expected_size = meta["size"]
        expected_md5 = meta.get("checksum", "").replace("md5:", "")
        dest = pcam_dir / key
        out_h5 = pcam_dir / key[:-3] if key.endswith(".gz") else None

        # Skip download if already extracted cleanly
        if out_h5 is not None and out_h5.exists() and out_h5.stat().st_size > 0:
            print(f"[SKIP] {out_h5.name} already extracted ({out_h5.stat().st_size/1e6:.2f} MB)", flush=True)
            dl_info = {"file": key, "size_bytes": expected_size, "skipped": True, "already_extracted": True}
        else:
            dl_info = download_stream(url, dest, expected_size=expected_size)
            if expected_md5 and not dl_info.get("skipped"):
                actual_md5 = md5_file(dest)
                if actual_md5 != expected_md5:
                    raise RuntimeError(f"MD5 mismatch for {key}: got {actual_md5}, expected {expected_md5}")
                dl_info["md5_verified"] = True
                dl_info["md5"] = actual_md5
            if out_h5 is not None:
                extract_gz(dest, out_h5)
                if not args.keep_gz and dest.exists():
                    dest.unlink()

        if out_h5 is not None and out_h5.exists():
            chk = verify_h5(out_h5)
            manifest["h5_checks"].append(chk)
            print(f"[H5 OK] {chk['file']}: shapes={chk['shapes']} dtypes={chk['dtypes']}", flush=True)

        manifest["files"].append(dl_info)

    if not args.skip_pathmnist:
        pm_dest = pm_dir / "pathmnist.npz"
        pm_info = download_stream(PATHMNIST_URL, pm_dest, expected_size=205615438)
        pm_info["sha256"] = sha256_file(pm_dest)
        import numpy as np
        with np.load(pm_dest) as d:
            pm_info["keys"] = list(d.files)
            pm_info["shapes"] = {k: list(d[k].shape) for k in d.files}
        print(f"[NPZ OK] pathmnist.npz: shapes={pm_info['shapes']}", flush=True)
        manifest["external_dataset"]["file_info"] = pm_info

    manifest_path = meta_dir / "download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[MANIFEST] Saved to {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

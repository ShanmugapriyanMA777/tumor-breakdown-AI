# HistoVision AI

**Intelligent Histopathological Cancer Detection, Localization, and Explainable Analysis System**

> **Research & Decision-Support Prototype Disclaimer:** HistoVision AI is intended solely for research and clinical decision-support prototyping. It is **not** an autonomous medical diagnosis system, cancer grading tool, or staging instrument. Explainability heatmaps represent model-attribution visualizations, not verified biological tumour boundaries.

---

## System Highlights

- **Real, Leak-Free Datasets:** Verified against official **PatchCamelyon (PCam)** metadata and labels (Zenodo Record `2546921`, `327,680` patches across `399` WSIs; zero WSI overlap across active `train`/`val`/`test` splits; `0` label mismatches). External cross-organ OOD evaluation uses **PathMNIST** (`NCT-CRC-HE-100K` colorectal adenocarcinoma, `300` test patches).
- **7 Trained Deep Learning Architectures + Ensemble:** `Baseline CNN`, `ResNet50`, `EfficientNet-B0`, `EfficientNet-B3`, `DenseNet121`, `ConvNeXt-Tiny`, `Vision Transformer (ViT-Tiny)`, and a validation-weighted **Top-3 Ensemble**.
- **Full Training & Calibration Pipeline:** Progressive layer unfreezing, differential AdamW learning rates, cosine annealing, early stopping, gradient clipping, MixUp/CutMix, optional Focal Loss, CUDA AMP with automatic CPU fallback, and post-hoc **temperature scaling**.
- **4-Method Explainable AI Suite:** Grad-CAM, Grad-CAM++, Integrated Gradients, and Occlusion Sensitivity with quantitative spatial agreement metrics (Pearson correlation, top-25% IoU, central 32×32 target energy fraction).
- **Uncertainty Estimation & Triage:** Monte Carlo Dropout, dihedral Test-Time Augmentation (TTA), predictive entropy, variance, calibrated confidence, Image Quality Assessment (IQA), and an experimental risk index (explicitly distinct from clinical grading/staging).
- **Full-Stack Web Platform:** React + Tailwind CSS + Recharts + Lucide frontend served with a FastAPI + PyTorch + SQLAlchemy (PostgreSQL/Supabase & local SQLite fallback) backend, JWT/bcrypt auth, batch CSV export, ReportLab PDF generation, and Docker packaging.

---

## Measured Results (Official PCam Held-Out Test Split)

All metrics below are computed directly from saved PyTorch checkpoints evaluated on `1,000` held-out official PCam test patches (`500` Tumor / `500` Normal across `129` disjoint WSIs). Temperature scaling (`T`) is fit strictly on the validation split (`600` patches, `54` disjoint WSIs).

| Architecture | Train N | Accuracy | Precision | Recall | Spec. | F1 | ROC-AUC | PR-AUC | MCC | Brier | ECE | CPU Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Weighted Ensemble (Top-3)** | — | **0.8410** | **0.8235** | **0.8680** | **0.8140** | **0.8452** | **0.9193** | **0.9210** | **0.6830** | **0.1207** | **0.0750** | — |
| ConvNeXt-Tiny | 1,200 | 0.8010 | 0.7702 | 0.8580 | 0.7440 | 0.8117 | 0.9009 | 0.9050 | 0.6060 | 0.1321 | 0.0527 | 34.6 ms/img |
| DenseNet121 | 1,600 | 0.8000 | 0.8205 | 0.7680 | 0.8320 | 0.7934 | 0.8860 | 0.8899 | 0.6012 | 0.1376 | 0.0390 | 57.9 ms/img |
| EfficientNet-B0 | 1,600 | 0.7710 | 0.8297 | 0.6820 | 0.8600 | 0.7486 | 0.8757 | 0.8680 | 0.5508 | 0.1494 | 0.0667 | 8.6 ms/img |
| Baseline CNN (scratch) | 1,600 | 0.7510 | 0.8638 | 0.5960 | 0.9060 | 0.7053 | 0.8710 | 0.8661 | 0.5280 | 0.1686 | 0.1327 | 17.7 ms/img |
| ResNet50 | 1,600 | 0.7720 | 0.8105 | 0.7100 | 0.8340 | 0.7569 | 0.8645 | 0.8473 | 0.5482 | 0.1547 | 0.0671 | 25.7 ms/img |
| Vision Transformer (ViT-Tiny) | 600 | 0.7710 | 0.7390 | 0.8380 | 0.7040 | 0.7854 | 0.8629 | 0.8496 | 0.5469 | 0.1546 | 0.0577 | 64.9 ms/img |
| EfficientNet-B3 | 1,400 | 0.7350 | 0.7701 | 0.6700 | 0.8000 | 0.7166 | 0.8289 | 0.8300 | 0.4740 | 0.1727 | 0.0626 | 34.3 ms/img |

**Top-3 Ensemble Weights (fit on validation split):** ConvNeXt-Tiny (`0.5280`), DenseNet121 (`0.2953`), EfficientNet-B0 (`0.1767`). Uniform soft voting reached ROC-AUC `0.9190`; validation-weighted averaging reached `0.9193` and reduced total test errors from `199` (best single) to `159` (**-20.1%**; FP `128 → 93`, FN `71 → 66`).

Full experiment details (Experiments 1–10) are documented in [reports/EVALUATION_REPORT.md](reports/EVALUATION_REPORT.md) and stored in `experiments/all_experiments.json`.

---

## Project Structure

```text
HistoVision-AI/
├── dataset/
│   ├── raw/                 # Official Zenodo y.h5 & meta.csv (gitignored)
│   ├── processed/           # Verified HDF5 subsets & UI sample PNGs
│   └── metadata/            # eda_summary.json, download_manifest.json, WSI CSVs
├── notebooks/               # dataset_analysis, preprocessing, model_training, model_evaluation
├── models/
│   ├── architectures/       # Unified PyTorch model factory (CNN + ConvNeXt + ViT)
│   ├── checkpoints/         # Saved .pt checkpoints + temperature scalars
│   └── ensemble/            # ensemble_config.json
├── src/
│   ├── preprocessing/       # Acquisition, integrity/duplicate checks, augmentations, EDA
│   ├── training/            # Progressive unfreezing trainer, BCE/Focal losses, pipeline CLI
│   ├── evaluation/          # Vectorized NumPy metrics, calibration, Experiments 1–10
│   ├── inference/           # Production single/ensemble engine + grounded summary
│   ├── explainability/      # Grad-CAM, Grad-CAM++, Integrated Gradients, Occlusion
│   ├── uncertainty/         # MC Dropout, dihedral TTA, triage & experimental risk score
│   └── quality_assessment/  # Blur/exposure/contrast/whitespace IQA + degradations
├── backend/
│   ├── main.py              # FastAPI app + CORS + static media mounts
│   ├── routes/              # auth, analysis, models/reports/dataset endpoints
│   ├── services/            # JWT/bcrypt auth, ReportLab PDF generator
│   └── database/            # SQLAlchemy ORM + Supabase PostgreSQL RLS schema
├── frontend/                # React + Tailwind + Recharts + Lucide workbench (7 views)
├── experiments/             # Per-model JSON results, predictions NPZ, all_experiments.json
├── reports/figures/         # Publication-grade evaluation & EDA figures
├── tests/                   # Unit & FastAPI integration pytest suite
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
├── config.yaml
├── requirements.txt
└── run_dev.ps1
```

---

## Quick Start (Local Development)

### 1. Python Dependencies
```bash
pip install -r requirements.txt
```
*(Optional for live Supabase PostgreSQL: `pip install psycopg2-binary` and set `DATABASE_URL` in `.env`.)*

### 2. Acquire Dataset & Run Full Pipeline (Optional — pretrained artifacts already saved locally)
```bash
# Official full Zenodo HDF5 downloader (recommended for GPU workstations):
python src/preprocessing/download_data.py

# Fast row-aligned PCam official subset via HF API + Zenodo parity verification:
python src/preprocessing/fetch_pcam_hf.py
python src/preprocessing/eda_from_subset.py

# Train all architectures, ablation, ensemble, and Experiments 1–10:
python src/training/run_pipeline.py --skip-eda --quick
```

### 3. Start Backend & Frontend
**Windows PowerShell helper:**
```powershell
.\run_dev.ps1
```
**Manual:**
```bash
# Terminal 1 — FastAPI backend (http://127.0.0.1:8000/docs)
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — React frontend (http://127.0.0.1:5173)
cd frontend
npm install
npm run dev
```

### 4. Supabase PostgreSQL Setup (Production)
1. Create a Supabase project and run [`backend/database/supabase_schema.sql`](backend/database/supabase_schema.sql) in the SQL Editor (creates `users`, `tissue_images`, `predictions`, `explainability_results`, `model_experiments`, indexes, and RLS policies).
2. Copy `.env.example` to `.env` and set `DATABASE_URL` and a strong `JWT_SECRET`.
3. Restart FastAPI — SQLAlchemy automatically connects to PostgreSQL and syncs all experiment metadata.

### 5. Docker Deployment
```bash
cp .env.example .env
docker compose up --build
```
- Frontend UI: `http://localhost:3000`
- Backend API & OpenAPI Docs: `http://localhost:8000/docs`

### 6. Run Automated Tests
```bash
pytest tests/ -v
```

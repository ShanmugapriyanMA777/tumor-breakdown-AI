"""Dashboard overview, Model Laboratory, Dataset Explorer, Experiments & PDF Report routes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, joinedload

from backend.database.models import ModelExperiment, Prediction
from backend.database.session import get_db, get_db_status
from backend.services.pdf_report import generate_benchmark_pdf, generate_prediction_pdf
from src.config import load_config, resolve_path

router = APIRouter(prefix="/api", tags=["Research & Models"])


def _load_json_safe(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _get_comparison_payload() -> dict:
    cfg = load_config()
    exp_dir = resolve_path(cfg["paths"]["experiments"])
    ens_file = resolve_path(cfg["paths"]["ensemble"]) / "ensemble_config.json"

    models_list: List[dict] = []
    for res_file in sorted(exp_dir.glob("*_result.json")):
        d = _load_json_safe(res_file)
        if not d:
            continue
        models_list.append(d)

    models_list.sort(key=lambda r: r.get("test_metrics", {}).get("roc_auc", 0.0), reverse=True)
    ensemble = _load_json_safe(ens_file)
    all_exp = _load_json_safe(exp_dir / "all_experiments.json")
    return {
        "models": models_list,
        "ensemble": ensemble,
        "experiments": all_exp or {},
    }


@router.get("/dashboard/overview")
def dashboard_overview(db: Session = Depends(get_db)):
    total = db.execute(select(func.count(Prediction.id))).scalar() or 0
    tumor_n = db.execute(select(func.count(Prediction.id)).where(Prediction.predicted_class == "Tumor")).scalar() or 0
    normal_n = db.execute(select(func.count(Prediction.id)).where(Prediction.predicted_class == "Normal")).scalar() or 0
    uncertain_n = db.execute(select(func.count(Prediction.id)).where(Prediction.is_uncertain == 1)).scalar() or 0

    recent_rows = db.execute(
        select(Prediction)
        .options(joinedload(Prediction.image))
        .order_by(desc(Prediction.created_at))
        .limit(8)
    ).scalars().all()

    recent = [
        {
            "id": p.id,
            "filename": p.image.original_filename if p.image else "patch.png",
            "image_url": f"/media/uploads/{Path(p.image.image_path).name}" if p.image else None,
            "model_name": p.model_name,
            "predicted_class": p.predicted_class,
            "tumour_probability": p.tumour_probability,
            "calibrated_confidence": p.calibrated_confidence,
            "uncertainty_score": p.uncertainty_score,
            "review_status": p.review_status,
            "is_uncertain": bool(p.is_uncertain),
            "quality_status": p.image.image_quality_status if p.image else "unknown",
            "created_at": p.created_at.isoformat(),
        }
        for p in recent_rows
    ]

    comp = _get_comparison_payload()
    best_model = None
    if comp["ensemble"]:
        best_model = {
            "name": comp["ensemble"]["name"],
            "id": "ensemble",
            "metrics": comp["ensemble"]["test_metrics"],
            "is_ensemble": True,
        }
    elif comp["models"]:
        m0 = comp["models"][0]
        best_model = {
            "name": m0["model_name"],
            "id": m0["tag"],
            "metrics": m0["test_metrics"],
            "is_ensemble": False,
        }

    # Leaderboard summary for dashboard overview
    leaderboard = []
    for m in comp["models"]:
        tm = m.get("test_metrics", {})
        leaderboard.append({
            "id": m["tag"],
            "name": m["model_name"],
            "accuracy": tm.get("accuracy", 0.0),
            "f1": tm.get("f1", 0.0),
            "roc_auc": tm.get("roc_auc", 0.0),
            "brier_score": tm.get("brier_score", 0.0),
            "latency_ms": m.get("inference_ms_per_image", 0.0),
            "is_ensemble": False,
        })
    if comp["ensemble"]:
        tm = comp["ensemble"].get("test_metrics", {})
        leaderboard.append({
            "id": "ensemble",
            "name": comp["ensemble"].get("name", "Weighted Ensemble"),
            "accuracy": tm.get("accuracy", 0.0),
            "f1": tm.get("f1", 0.0),
            "roc_auc": tm.get("roc_auc", 0.0),
            "brier_score": tm.get("brier_score", 0.0),
            "latency_ms": None,
            "is_ensemble": True,
        })
    leaderboard.sort(key=lambda r: r["roc_auc"], reverse=True)

    return {
        "counts": {
            "total_analyzed": int(total),
            "tumor_positive": int(tumor_n),
            "normal_negative": int(normal_n),
            "uncertain_review": int(uncertain_n),
        },
        "best_model": best_model,
        "leaderboard": leaderboard,
        "recent_analyses": recent,
        "database": get_db_status(),
    }


@router.get("/models")
def list_available_models():
    from backend.main import get_inference_engine
    eng = get_inference_engine()
    return {
        "default_model_id": eng.get_default_model_id() if eng.available_models() else None,
        "device": str(eng.device),
        "models": eng.available_models(),
    }


@router.get("/models/laboratory")
def model_laboratory():
    comp = _get_comparison_payload()
    cfg = load_config()
    fig_dir = resolve_path(cfg["paths"]["figures"])
    figs = sorted([f"/media/figures/{p.name}" for p in fig_dir.glob("*.png")]) if fig_dir.exists() else []
    return {
        **comp,
        "figures": figs,
    }


@router.get("/dataset/overview")
def dataset_overview():
    cfg = load_config()
    meta_dir = resolve_path(cfg["paths"]["metadata"])
    eda = _load_json_safe(meta_dir / "eda_summary.json")
    manifest = _load_json_safe(meta_dir / "download_manifest.json")
    if not eda:
        raise HTTPException(status_code=404, detail="EDA summary not generated yet.")
    # Attach public URLs for sample patches
    samples = []
    for s in eda.get("sample_catalog", []):
        samples.append({**s, "url": f"/media/samples/{s['filename']}"})
    return {
        **eda,
        "sample_catalog": samples,
        "manifest": manifest,
    }


@router.get("/reports/prediction/{prediction_id}/pdf")
def download_prediction_pdf(prediction_id: str, db: Session = Depends(get_db)):
    row = db.execute(
        select(Prediction)
        .options(joinedload(Prediction.image), joinedload(Prediction.explainability))
        .where(Prediction.id == prediction_id)
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Prediction not found.")
    cfg = load_config()
    uploads_dir = resolve_path(cfg["paths"]["uploads"])
    heatmaps_dir = resolve_path(cfg["paths"]["heatmaps"])
    pdf_dir = resolve_path(cfg["paths"]["pdf_reports"])

    image_path = (uploads_dir / Path(row.image.image_path).name) if row.image else None
    xai_paths = {}
    if row.explainability:
        xr = row.explainability
        if xr.gradcam_path:
            xai_paths["gradcam"] = heatmaps_dir / xr.gradcam_path
        if xr.gradcam_plus_path:
            xai_paths["gradcam_plus"] = heatmaps_dir / xr.gradcam_plus_path
        if xr.integrated_gradients_path:
            xai_paths["integrated_gradients"] = heatmaps_dir / xr.integrated_gradients_path
        if xr.occlusion_path:
            xai_paths["occlusion"] = heatmaps_dir / xr.occlusion_path

    comp = _get_comparison_payload()
    bench_rows = comp["models"][:]
    if comp["ensemble"]:
        bench_rows.append({
            "model_name": comp["ensemble"]["name"],
            "test_metrics": comp["ensemble"]["test_metrics"],
        })

    out_pdf = pdf_dir / f"histovision_case_{prediction_id}.pdf"
    generate_prediction_pdf(
        out_path=out_pdf,
        prediction_record={
            "id": row.id,
            "model_name": row.model_name,
            "predicted_class": row.predicted_class,
            "tumour_probability": row.tumour_probability,
            "normal_probability": row.normal_probability,
            "calibrated_confidence": row.calibrated_confidence,
            "uncertainty_score": row.uncertainty_score,
            "experimental_risk_index": row.experimental_risk_index,
            "review_status": row.review_status,
            "quality_status": row.image.image_quality_status if row.image else "unknown",
            "inference_time_ms": row.inference_time_ms,
            "research_summary": row.research_summary or {},
        },
        image_path=image_path,
        xai_paths=xai_paths,
        model_comparison_rows=bench_rows,
    )
    return FileResponse(out_pdf, media_type="application/pdf", filename=out_pdf.name)


@router.get("/reports/benchmark/pdf")
def download_benchmark_pdf():
    cfg = load_config()
    comp = _get_comparison_payload()
    rows = comp["models"][:]
    if comp["ensemble"]:
        rows.append({
            "model_name": comp["ensemble"]["name"],
            "test_metrics": comp["ensemble"]["test_metrics"],
        })
    if not rows:
        raise HTTPException(status_code=404, detail="No trained models available for benchmark report.")
    out_pdf = resolve_path(cfg["paths"]["pdf_reports"]) / "histovision_research_benchmark.pdf"
    generate_benchmark_pdf(
        out_path=out_pdf,
        model_comparison_rows=rows,
        experiments_summary=comp["experiments"],
        figures_dir=resolve_path(cfg["paths"]["figures"]),
    )
    return FileResponse(out_pdf, media_type="application/pdf", filename=out_pdf.name)


@router.get("/reports/list")
def list_generated_reports(db: Session = Depends(get_db)):
    preds = db.execute(
        select(Prediction).options(joinedload(Prediction.image)).order_by(desc(Prediction.created_at)).limit(40)
    ).scalars().all()
    comp = _get_comparison_payload()
    return {
        "benchmark_available": bool(comp["models"]),
        "benchmark_pdf_url": "/api/reports/benchmark/pdf",
        "cases": [
            {
                "id": p.id,
                "filename": p.image.original_filename if p.image else "patch.png",
                "predicted_class": p.predicted_class,
                "tumour_probability": p.tumour_probability,
                "review_status": p.review_status,
                "model_name": p.model_name,
                "created_at": p.created_at.isoformat(),
                "pdf_url": f"/api/reports/prediction/{p.id}/pdf",
            }
            for p in preds
        ],
    }

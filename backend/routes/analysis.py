"""Tissue image analysis, batch prediction, history, explainability, and CSV export routes."""

from __future__ import annotations

import csv
import io
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from PIL import Image
from sqlalchemy import desc, select
from sqlalchemy.orm import Session, joinedload

from backend.database.models import ExplainabilityResult, Prediction, TissueImage, User
from backend.database.session import get_db
from backend.services.auth import get_optional_user
from src.config import load_config, resolve_path
from src.inference.engine import HistoInferenceEngine

router = APIRouter(prefix="/api", tags=["Analysis"])

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def _get_engine() -> HistoInferenceEngine:
    # Shared singleton lazily attached in main.py
    from backend.main import get_inference_engine
    return get_inference_engine()


def _serialize_xai(xai_row: Optional[ExplainabilityResult], pred_id: str) -> Optional[dict]:
    if not xai_row:
        return None
    base = "/media/heatmaps"
    files = {}
    if xai_row.gradcam_path:
        files["gradcam"] = f"{base}/{xai_row.gradcam_path}"
        files["original"] = f"{base}/{pred_id}_original.png"
        files["gradcam_map"] = f"{base}/{pred_id}_gradcam_map.png"
    if xai_row.gradcam_plus_path:
        files["gradcam_plus"] = f"{base}/{xai_row.gradcam_plus_path}"
    if xai_row.integrated_gradients_path:
        files["integrated_gradients"] = f"{base}/{xai_row.integrated_gradients_path}"
    if xai_row.occlusion_path:
        files["occlusion"] = f"{base}/{xai_row.occlusion_path}"
    if xai_row.comparison_path:
        files["comparison"] = f"{base}/{xai_row.comparison_path}"
    return {
        "files": files,
        "metrics": xai_row.metrics_json or {},
    }


def _serialize_prediction(p: Prediction) -> dict:
    img = p.image
    return {
        "id": p.id,
        "image_id": p.image_id,
        "batch_id": p.batch_id,
        "filename": img.original_filename if img else "patch.png",
        "image_url": f"/media/uploads/{Path(img.image_path).name}" if img else None,
        "image_quality_status": img.image_quality_status if img else "unknown",
        "quality_score": img.quality_score if img else 0.0,
        "quality_details": img.quality_details if img else None,
        "model_id": p.model_version,
        "model_name": p.model_name,
        "predicted_class": p.predicted_class,
        "tumour_probability": p.tumour_probability,
        "normal_probability": p.normal_probability,
        "calibrated_confidence": p.calibrated_confidence,
        "uncertainty_score": p.uncertainty_score,
        "experimental_risk_index": p.experimental_risk_index,
        "review_status": p.review_status,
        "is_uncertain": bool(p.is_uncertain),
        "inference_time_ms": p.inference_time_ms,
        "research_summary": p.research_summary,
        "metadata": p.metadata_json,
        "xai": _serialize_xai(p.explainability, p.id),
        "created_at": p.created_at.isoformat(),
    }


def _persist_prediction(
    db: Session,
    raw_bytes: bytes,
    original_filename: str,
    result: dict,
    user: Optional[User] = None,
    batch_id: Optional[str] = None,
) -> Prediction:
    cfg = load_config()
    uploads_dir = resolve_path(cfg["paths"]["uploads"])
    uploads_dir.mkdir(parents=True, exist_ok=True)

    image_id = uuid.uuid4().hex[:16]
    # Save normalized PNG copy for consistent browser display & PDF embedding
    save_name = f"{image_id}.png"
    save_path = uploads_dir / save_name
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im.convert("RGB").save(save_path, format="PNG")

    q = result["quality"]
    ti = TissueImage(
        id=image_id,
        user_id=user.id if user else None,
        original_filename=Path(original_filename).name[:240],
        image_path=str(save_name),
        image_quality_status=q["status"],
        quality_score=q["quality_score"],
        width=q["width"],
        height=q["height"],
        quality_details=q,
    )
    db.add(ti)
    db.flush()

    unc = result["uncertainty"]
    pred = Prediction(
        id=result["prediction_id"],
        image_id=ti.id,
        batch_id=batch_id,
        model_version=result["model_id"],
        model_name=result["model_name"],
        predicted_class=result["predicted_class"],
        tumour_probability=result["tumor_probability"],
        normal_probability=result["normal_probability"],
        calibrated_confidence=unc["calibrated_confidence"],
        uncertainty_score=unc["uncertainty_score"],
        experimental_risk_index=unc["experimental_risk_index"],
        review_status=unc["review_status"],
        is_uncertain=1 if unc["is_uncertain"] else 0,
        inference_time_ms=result["inference_time_ms"],
        research_summary=result["research_summary"],
        metadata_json={
            "uncertainty": unc,
            "ensemble_members": result.get("ensemble_members"),
            "device": result.get("device"),
            "disclaimer": result.get("disclaimer"),
        },
    )
    db.add(pred)
    db.flush()

    xai = result.get("xai")
    if xai and "files" in xai:
        files = xai["files"]
        xr = ExplainabilityResult(
            prediction_id=pred.id,
            gradcam_path=files.get("gradcam"),
            gradcam_plus_path=files.get("gradcam_plus"),
            integrated_gradients_path=files.get("integrated_gradients"),
            occlusion_path=files.get("occlusion"),
            comparison_path=files.get("comparison"),
            metrics_json={
                "stats": xai.get("stats", {}),
                "comparisons": xai.get("comparisons", {}),
                "xai_backbone": xai.get("xai_backbone"),
                "disclaimer": xai.get("disclaimer"),
            },
        )
        db.add(xr)

    db.commit()
    db.refresh(pred)
    return db.execute(
        select(Prediction)
        .options(joinedload(Prediction.image), joinedload(Prediction.explainability))
        .where(Prediction.id == pred.id)
    ).scalar_one()


@router.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    model_id: Optional[str] = Form(default=None),
    full_xai: bool = Form(default=True),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    cfg = load_config()
    max_bytes = int(cfg["api"].get("max_upload_mb", 20)) * 1024 * 1024
    ext = Path(file.filename or "upload.png").suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}")

    raw = await file.read()
    if len(raw) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File exceeds {cfg['api']['max_upload_mb']} MB limit.")

    engine = _get_engine()
    try:
        res = engine.predict(raw, model_id=model_id or None, generate_xai=True, full_xai=full_xai)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    if not res.get("valid"):
        raise HTTPException(status_code=422, detail=res.get("error", "Invalid image"))

    saved = _persist_prediction(db, raw, file.filename or "patch.png", res, user=user)
    return _serialize_prediction(saved)


@router.post("/analyze/sample/{sample_id}")
def analyze_sample_patch(
    sample_id: str,
    model_id: Optional[str] = Form(default=None),
    full_xai: bool = Form(default=True),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    cfg = load_config()
    samples_dir = resolve_path(cfg["paths"]["samples"])
    safe_name = Path(sample_id).name
    if not safe_name.endswith(".png"):
        safe_name = f"{safe_name}.png"
    sample_path = samples_dir / safe_name
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail=f"Sample patch '{sample_id}' not found.")

    raw = sample_path.read_bytes()
    engine = _get_engine()
    res = engine.predict(raw, model_id=model_id or None, generate_xai=True, full_xai=full_xai)
    if not res.get("valid"):
        raise HTTPException(status_code=422, detail=res.get("error", "Invalid sample image"))

    saved = _persist_prediction(db, raw, safe_name, res, user=user)
    return _serialize_prediction(saved)


@router.post("/batch-analyze")
async def batch_analyze(
    files: List[UploadFile] = File(...),
    model_id: Optional[str] = Form(default=None),
    generate_xai: bool = Form(default=False),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    cfg = load_config()
    max_batch = int(cfg["api"].get("max_batch_size", 50))
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")
    if len(files) > max_batch:
        raise HTTPException(status_code=400, detail=f"Batch size exceeds limit ({max_batch}).")

    batch_id = uuid.uuid4().hex[:12]
    engine = _get_engine()
    results = []
    errors = []

    for f in files:
        raw = await f.read()
        try:
            res = engine.predict(raw, model_id=model_id or None, generate_xai=generate_xai, full_xai=False)
            if not res.get("valid"):
                errors.append({"filename": f.filename, "error": res.get("error")})
                continue
            saved = _persist_prediction(db, raw, f.filename or "patch.png", res, user=user, batch_id=batch_id)
            results.append(_serialize_prediction(saved))
        except Exception as exc:
            errors.append({"filename": f.filename, "error": str(exc)})

    tumor_count = sum(1 for r in results if r["predicted_class"] == "Tumor")
    normal_count = sum(1 for r in results if r["predicted_class"] == "Normal")
    uncertain_count = sum(1 for r in results if r["is_uncertain"])
    avg_prob = round(sum(r["tumour_probability"] for r in results) / max(len(results), 1), 4) if results else 0.0

    return {
        "batch_id": batch_id,
        "summary": {
            "total_submitted": len(files),
            "processed": len(results),
            "failed": len(errors),
            "tumor_positive": tumor_count,
            "normal_negative": normal_count,
            "uncertain_review": uncertain_count,
            "mean_tumour_probability": avg_prob,
        },
        "results": results,
        "errors": errors,
    }


@router.get("/predictions")
def list_predictions(
    limit: int = Query(default=50, ge=1, le=200),
    predicted_class: Optional[str] = Query(default=None),
    uncertain_only: bool = Query(default=False),
    batch_id: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    stmt = (
        select(Prediction)
        .options(joinedload(Prediction.image), joinedload(Prediction.explainability))
        .order_by(desc(Prediction.created_at))
    )
    if predicted_class in ("Tumor", "Normal"):
        stmt = stmt.where(Prediction.predicted_class == predicted_class)
    if uncertain_only:
        stmt = stmt.where(Prediction.is_uncertain == 1)
    if batch_id:
        stmt = stmt.where(Prediction.batch_id == batch_id)
    rows = db.execute(stmt.limit(limit)).scalars().unique().all()
    return {"total": len(rows), "items": [_serialize_prediction(r) for r in rows]}


@router.get("/predictions/export-csv")
def export_all_predictions_csv(db: Session = Depends(get_db)):
    rows = db.execute(
        select(Prediction).options(joinedload(Prediction.image)).order_by(desc(Prediction.created_at)).limit(500)
    ).scalars().all()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "prediction_id", "filename", "model_name", "predicted_class",
        "tumour_probability", "normal_probability", "calibrated_confidence",
        "uncertainty_score", "experimental_risk_index", "review_status",
        "image_quality_status", "created_at",
    ])
    for r in rows:
        writer.writerow([
            r.id,
            r.image.original_filename if r.image else "",
            r.model_name,
            r.predicted_class,
            round(r.tumour_probability, 4),
            round(r.normal_probability, 4),
            round(r.calibrated_confidence, 4),
            round(r.uncertainty_score, 4),
            round(r.experimental_risk_index, 1),
            r.review_status,
            r.image.image_quality_status if r.image else "",
            r.created_at.isoformat(),
        ])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="histovision_predictions.csv"'},
    )


@router.get("/predictions/{prediction_id}")
def get_prediction(prediction_id: str, db: Session = Depends(get_db)):
    row = db.execute(
        select(Prediction)
        .options(joinedload(Prediction.image), joinedload(Prediction.explainability))
        .where(Prediction.id == prediction_id)
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="Prediction not found.")
    return _serialize_prediction(row)


@router.post("/predictions/{prediction_id}/explain")
def regenerate_full_xai(prediction_id: str, db: Session = Depends(get_db)):
    """Compute full 4-method XAI (Grad-CAM, Grad-CAM++, IG, Occlusion) for an existing case."""
    row = db.execute(
        select(Prediction)
        .options(joinedload(Prediction.image), joinedload(Prediction.explainability))
        .where(Prediction.id == prediction_id)
    ).scalar_one_or_none()
    if row is None or row.image is None:
        raise HTTPException(status_code=404, detail="Prediction or associated image not found.")
    cfg = load_config()
    img_path = resolve_path(cfg["paths"]["uploads"]) / Path(row.image.image_path).name
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Stored image file is missing.")

    engine = _get_engine()
    res = engine.predict(
        img_path,
        model_id=row.model_version if row.model_version else None,
        generate_xai=True,
        full_xai=True,
        prediction_id=row.id,
    )
    xai = res.get("xai") or {}
    files = xai.get("files", {})
    if row.explainability is None:
        xr = ExplainabilityResult(prediction_id=row.id)
        db.add(xr)
        row.explainability = xr
    row.explainability.gradcam_path = files.get("gradcam")
    row.explainability.gradcam_plus_path = files.get("gradcam_plus")
    row.explainability.integrated_gradients_path = files.get("integrated_gradients")
    row.explainability.occlusion_path = files.get("occlusion")
    row.explainability.comparison_path = files.get("comparison")
    row.explainability.metrics_json = {
        "stats": xai.get("stats", {}),
        "comparisons": xai.get("comparisons", {}),
        "xai_backbone": xai.get("xai_backbone"),
        "disclaimer": xai.get("disclaimer"),
    }
    row.research_summary = res.get("research_summary")
    db.commit()
    db.refresh(row)
    return _serialize_prediction(row)


@router.get("/batch/{batch_id}/export-csv")
def export_batch_csv(batch_id: str, db: Session = Depends(get_db)):
    stmt = (
        select(Prediction)
        .options(joinedload(Prediction.image))
        .where(Prediction.batch_id == batch_id)
        .order_by(Prediction.created_at)
    )
    rows = db.execute(stmt).scalars().all()
    if not rows:
        raise HTTPException(status_code=404, detail="Batch not found.")
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "prediction_id", "filename", "model_name", "predicted_class",
        "tumour_probability", "normal_probability", "calibrated_confidence",
        "uncertainty_score", "experimental_risk_index", "review_status",
        "image_quality_status", "quality_score", "inference_time_ms", "created_at",
    ])
    for r in rows:
        writer.writerow([
            r.id,
            r.image.original_filename if r.image else "",
            r.model_name,
            r.predicted_class,
            round(r.tumour_probability, 4),
            round(r.normal_probability, 4),
            round(r.calibrated_confidence, 4),
            round(r.uncertainty_score, 4),
            round(r.experimental_risk_index, 1),
            r.review_status,
            r.image.image_quality_status if r.image else "",
            round(r.image.quality_score, 4) if r.image else "",
            round(r.inference_time_ms, 1),
            r.created_at.isoformat(),
        ])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="histovision_batch_{batch_id}.csv"'},
    )

"""FastAPI application entrypoint for HistoVision AI."""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database.session import get_db_status, init_db
from backend.routes.analysis import router as analysis_router
from backend.routes.auth import router as auth_router
from backend.routes.models import router as models_router
from src.config import load_config, resolve_path
from src.inference.engine import HistoInferenceEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("histovision")

_engine: Optional[HistoInferenceEngine] = None


def get_inference_engine() -> HistoInferenceEngine:
    global _engine
    if _engine is None:
        _engine = HistoInferenceEngine()
    return _engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    cfg = load_config()
    for k in ("uploads", "heatmaps", "pdf_reports", "samples", "figures"):
        resolve_path(cfg["paths"][k]).mkdir(parents=True, exist_ok=True)
    init_db()
    eng = get_inference_engine()
    logger.info("HistoVision AI started | device=%s | models=%d", eng.device, len(eng.available_models()))
    yield


cfg = load_config()
app = FastAPI(
    title="HistoVision AI API",
    version=cfg["project"]["version"],
    description="Intelligent Histopathological Cancer Detection, Localization and Explainable Analysis System (Research Prototype).",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg["api"].get("allowed_origins", ["*"]),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount media directories cleanly
for mount_name, key in [
    ("uploads", "uploads"),
    ("heatmaps", "heatmaps"),
    ("samples", "samples"),
    ("figures", "figures"),
]:
    p = resolve_path(cfg["paths"][key])
    p.mkdir(parents=True, exist_ok=True)
    app.mount(f"/media/{mount_name}", StaticFiles(directory=str(p)), name=f"media_{mount_name}")

app.include_router(auth_router)
app.include_router(analysis_router)
app.include_router(models_router)


@app.get("/api/health")
def health():
    eng = get_inference_engine()
    return {
        "status": "ok",
        "project": cfg["project"]["name"],
        "version": cfg["project"]["version"],
        "device": str(eng.device),
        "available_models": len(eng.available_models()),
        "database": get_db_status(),
        "disclaimer": cfg["project"]["disclaimer"],
    }


@app.exception_handler(Exception)
async def global_exception_handler(_request, exc: Exception):
    logger.exception("Unhandled API error: %s", exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error. Check server logs for details."})

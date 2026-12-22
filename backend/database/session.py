"""Database connection & session manager supporting Supabase PostgreSQL and local SQLite."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from backend.database.models import Base, ModelExperiment, User
from src.config import PROJECT_ROOT, load_config, resolve_path


def get_database_url() -> str:
    env_url = os.getenv("DATABASE_URL") or os.getenv("SUPABASE_DATABASE_URL")
    if env_url:
        # Normalize legacy postgres:// scheme for SQLAlchemy 2.x
        if env_url.startswith("postgres://"):
            env_url = env_url.replace("postgres://", "postgresql://", 1)
        return env_url
    db_path = PROJECT_ROOT / "storage" / "histovision.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db_path.as_posix()}"


DATABASE_URL = get_database_url()
IS_SQLITE = DATABASE_URL.startswith("sqlite")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if IS_SQLITE else {},
    pool_pre_ping=True,
    future=True,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create tables if needed and sync real experiment JSON metadata into model_experiments."""
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        # Create default research user account only if no users exist
        if db.execute(select(User).limit(1)).first() is None:
            from backend.services.auth import hash_password
            demo_email = os.getenv("DEFAULT_RESEARCH_EMAIL", "researcher@histovision.local")
            demo_pass = os.getenv("DEFAULT_RESEARCH_PASSWORD", "HistoVision2026!")
            db.add(User(
                name="Dr. Research Reviewer",
                email=demo_email,
                password_hash=hash_password(demo_pass),
                role="pathologist",
            ))
            db.commit()

        sync_experiments_to_db(db)
    finally:
        db.close()


def sync_experiments_to_db(db: Session) -> int:
    """Upsert real trained experiment records from experiments/*_result.json into DB."""
    cfg = load_config()
    exp_dir = resolve_path(cfg["paths"]["experiments"])
    if not exp_dir.exists():
        return 0
    synced = 0
    for res_file in sorted(exp_dir.glob("*_result.json")):
        try:
            d = json.loads(res_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        arch_key = d.get("tag") or d.get("arch_id")
        if not arch_key:
            continue
        existing = db.execute(
            select(ModelExperiment).where(ModelExperiment.architecture == arch_key)
        ).scalar_one_or_none()
        val_m = {k: v for k, v in d.get("val_metrics", {}).items() if k not in ("roc_curve", "pr_curve")}
        test_m = {k: v for k, v in d.get("test_metrics", {}).items() if k not in ("roc_curve", "pr_curve")}
        if existing is None:
            db.add(ModelExperiment(
                model_name=d.get("model_name", arch_key),
                architecture=arch_key,
                dataset_version="PCam-Zenodo-2546921-WSI-Disjoint",
                training_configuration=d.get("config", {}),
                validation_metrics=val_m,
                test_metrics=test_m,
                checkpoint_path=d.get("checkpoint_path"),
            ))
        else:
            existing.model_name = d.get("model_name", arch_key)
            existing.training_configuration = d.get("config", {})
            existing.validation_metrics = val_m
            existing.test_metrics = test_m
            existing.checkpoint_path = d.get("checkpoint_path")
        synced += 1

    # Sync ensemble record if available
    ens_file = resolve_path(cfg["paths"]["ensemble"]) / "ensemble_config.json"
    if ens_file.exists():
        try:
            ens = json.loads(ens_file.read_text(encoding="utf-8"))
            existing = db.execute(
                select(ModelExperiment).where(ModelExperiment.architecture == "ensemble")
            ).scalar_one_or_none()
            val_m = {k: v for k, v in ens.get("val_metrics", {}).items() if k not in ("roc_curve", "pr_curve")}
            test_m = {k: v for k, v in ens.get("test_metrics", {}).items() if k not in ("roc_curve", "pr_curve")}
            cfg_obj = {"method": ens.get("method"), "members": ens.get("members", [])}
            if existing is None:
                db.add(ModelExperiment(
                    model_name=ens.get("name", "Weighted Ensemble"),
                    architecture="ensemble",
                    dataset_version="PCam-Zenodo-2546921-WSI-Disjoint",
                    training_configuration=cfg_obj,
                    validation_metrics=val_m,
                    test_metrics=test_m,
                    checkpoint_path="models/ensemble/ensemble_config.json",
                ))
            else:
                existing.training_configuration = cfg_obj
                existing.validation_metrics = val_m
                existing.test_metrics = test_m
            synced += 1
        except Exception:
            pass
    db.commit()
    return synced


def get_db_status() -> dict:
    return {
        "backend": "sqlite_local" if IS_SQLITE else "postgresql_supabase",
        "connected": True,
        "schema_file": "backend/database/supabase_schema.sql",
    }

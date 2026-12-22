"""SQLAlchemy ORM schema for HistoVision AI (PostgreSQL / Supabase & SQLite compatible)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _uuid() -> str:
    return uuid.uuid4().hex


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(40), default="researcher", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, nullable=False)

    images: Mapped[list["TissueImage"]] = relationship(back_populates="user")


class TissueImage(Base):
    __tablename__ = "tissue_images"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[Optional[str]] = mapped_column(String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    image_path: Mapped[str] = mapped_column(String(512), nullable=False)
    image_quality_status: Mapped[str] = mapped_column(String(32), default="pass", nullable=False)
    quality_score: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    width: Mapped[int] = mapped_column(Integer, default=96, nullable=False)
    height: Mapped[int] = mapped_column(Integer, default=96, nullable=False)
    quality_details: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, nullable=False)

    user: Mapped[Optional["User"]] = relationship(back_populates="images")
    predictions: Mapped[list["Prediction"]] = relationship(back_populates="image", cascade="all, delete-orphan")


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    image_id: Mapped[str] = mapped_column(String(36), ForeignKey("tissue_images.id", ondelete="CASCADE"), nullable=False, index=True)
    batch_id: Mapped[Optional[str]] = mapped_column(String(36), index=True, nullable=True)
    model_version: Mapped[str] = mapped_column(String(80), nullable=False)
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    predicted_class: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    tumour_probability: Mapped[float] = mapped_column(Float, nullable=False)
    normal_probability: Mapped[float] = mapped_column(Float, nullable=False)
    calibrated_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    uncertainty_score: Mapped[float] = mapped_column(Float, nullable=False)
    experimental_risk_index: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    review_status: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    is_uncertain: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    inference_time_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    research_summary: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    metadata_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, nullable=False)

    image: Mapped["TissueImage"] = relationship(back_populates="predictions")
    explainability: Mapped[Optional["ExplainabilityResult"]] = relationship(
        back_populates="prediction", uselist=False, cascade="all, delete-orphan"
    )


class ExplainabilityResult(Base):
    __tablename__ = "explainability_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    prediction_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("predictions.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    gradcam_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    gradcam_plus_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    integrated_gradients_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    occlusion_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    comparison_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    metrics_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, nullable=False)

    prediction: Mapped["Prediction"] = relationship(back_populates="explainability")


class ModelExperiment(Base):
    __tablename__ = "model_experiments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    architecture: Mapped[str] = mapped_column(String(80), unique=True, nullable=False)
    dataset_version: Mapped[str] = mapped_column(String(80), nullable=False)
    training_configuration: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    validation_metrics: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    test_metrics: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    checkpoint_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, nullable=False)

"""Production cancer detection inference engine, ensemble runner, and grounded summary generator."""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from models.architectures.factory import HistoModelWrapper, build_model
from src.config import get_device, load_config, resolve_path
from src.explainability.xai import XAI_DISCLAIMER, generate_xai_bundle
from src.quality_assessment.image_quality import assess_image_quality, load_rgb_image
from src.uncertainty.estimator import estimate_uncertainty


def build_grounded_research_summary(
    prediction: str,
    model_name: str,
    tumor_prob: float,
    uncertainty: Dict,
    quality: Dict,
    xai: Optional[Dict] = None,
    ensemble_members: Optional[List[Dict]] = None,
) -> Dict:
    """Convert actual model outputs into a deterministic, non-hallucinating research summary.

    Strictly grounded in measured numeric outputs — never invents biological diagnoses,
    nuclear grade, mitotic count, or receptor status that the patch model cannot observe.
    """
    pct_tumor = tumor_prob * 100.0
    pct_normal = (1.0 - tumor_prob) * 100.0
    conf_pct = uncertainty["calibrated_confidence"] * 100.0

    what_predicted = (
        f"{model_name} classified this patch as '{prediction}' with a calibrated tumour-class "
        f"probability of {pct_tumor:.1f}% (normal-class: {pct_normal:.1f}%). "
        f"These values represent post-hoc temperature-calibrated model scores (T={uncertainty['temperature_used']:.2f}), "
        f"not a guaranteed probability of clinical correctness."
    )

    visual_basis = "No spatial attribution map was generated for this prediction."
    if xai and "stats" in xai:
        gc_s = xai["stats"].get("gradcam", {})
        c_frac = gc_s.get("center_32x32_energy_fraction", 0.0) * 100.0
        hi_area = gc_s.get("high_salience_area_fraction", 0.0) * 100.0
        px, py = gc_s.get("peak_xy_norm", [0.5, 0.5])
        loc_note = "near the central 32×32 target region" if 0.25 <= px <= 0.75 and 0.25 <= py <= 0.75 else "toward the patch periphery"
        visual_basis = (
            f"Grad-CAM concentrates peak attribution {loc_note} (normalized coords x={px:.2f}, y={py:.2f}), "
            f"with {c_frac:.1f}% of activation energy inside the central third and {hi_area:.1f}% of the patch "
            f"above the 0.65 high-salience threshold. Note: attribution highlights pixel regions influencing the "
            f"score, not confirmed cellular morphology or biological tumour boundaries."
        )
        comp = xai.get("comparisons", {}).get("gradcam_vs_gradcam_plus")
        if comp:
            visual_basis += (
                f" Grad-CAM and Grad-CAM++ show r={comp['pearson_correlation']:.2f} spatial correlation "
                f"(top-25% IoU={comp['top25_iou']:.2f})."
            )

    confidence_text = (
        f"Calibrated confidence index is {conf_pct:.1f}% (predictive entropy {uncertainty['predictive_entropy']:.2f}, "
        f"MC Dropout σ={uncertainty['mc_std']:.3f}, TTA σ={uncertainty['tta_std']:.3f}). "
    )
    if ensemble_members:
        probs_str = ", ".join(f"{m['model_name']}: {m['tumor_probability']*100:.1f}%" for m in ensemble_members)
        confidence_text += f"Individual ensemble member outputs: {probs_str}."

    review_text = f"Review triage: {uncertainty['review_status']}."
    if uncertainty["review_reasons"]:
        review_text += " Triggers: " + " ".join(uncertainty["review_reasons"])
    else:
        review_text += " Predictions remained consistent across augmentation views and dropout passes with acceptable image quality."

    if quality["status"] != "pass" and quality.get("warnings"):
        review_text += " Image quality notices: " + " ".join(quality["warnings"])

    limitations = (
        "This patch-level model analyzes single isolated H&E regions (~96×96 px at 10× equivalent scale) "
        "without whole-slide context, patient history, immunohistochemistry, or pathologist verification. "
        "It cannot determine tumour staging, histological grade, lymphovascular invasion, or clinical diagnosis. "
        "Intended solely for research and decision-support prototyping."
    )

    return {
        "headline": f"{prediction} ({pct_tumor:.1f}% tumour score) — {uncertainty['review_status']}",
        "prediction_explanation": what_predicted,
        "visual_features_summary": visual_basis,
        "confidence_explanation": confidence_text,
        "review_guidance": review_text,
        "limitations": limitations,
        "grounded_only": True,
    }


class HistoInferenceEngine:
    """Thread-safe model loader, single/ensemble predictor, and XAI coordinator."""

    def __init__(self, config_path: Optional[Path] = None):
        self.cfg = load_config(config_path) if config_path else load_config()
        self.device = get_device(self.cfg["training"].get("device", "auto"))
        self.checkpoint_dir = resolve_path(self.cfg["paths"]["checkpoints"])
        self.ensemble_dir = resolve_path(self.cfg["paths"]["ensemble"])
        self.heatmaps_dir = resolve_path(self.cfg["paths"]["heatmaps"])
        self.heatmaps_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache: Dict[str, Tuple[HistoModelWrapper, Dict]] = {}
        self.ensemble_config: Optional[Dict] = None
        self._load_ensemble_config()

    def _load_ensemble_config(self) -> None:
        cfg_file = self.ensemble_dir / "ensemble_config.json"
        if cfg_file.exists():
            try:
                self.ensemble_config = json.loads(cfg_file.read_text(encoding="utf-8"))
            except Exception:
                self.ensemble_config = None

    def available_models(self) -> List[Dict]:
        """List all trained checkpoint models plus configured ensemble."""
        self._load_ensemble_config()
        items: List[Dict] = []
        if self.ensemble_config:
            items.append({
                "id": "ensemble",
                "name": self.ensemble_config.get("name", "Weighted Ensemble"),
                "arch_id": "ensemble",
                "input_size": 96,
                "is_ensemble": True,
                "members": self.ensemble_config.get("members", []),
                "test_metrics": self.ensemble_config.get("test_metrics", {}),
            })
        for pt in sorted(self.checkpoint_dir.glob("*.pt")):
            tag = pt.stem
            res_file = resolve_path(self.cfg["paths"]["experiments"]) / f"{tag}_result.json"
            meta = {"id": tag, "name": tag, "arch_id": tag, "is_ensemble": False, "test_metrics": {}}
            if res_file.exists():
                try:
                    d = json.loads(res_file.read_text(encoding="utf-8"))
                    meta.update({
                        "name": d.get("model_name", tag),
                        "arch_id": d.get("arch_id", tag),
                        "input_size": d.get("input_size", 96),
                        "temperature": d.get("temperature", 1.0),
                        "test_metrics": d.get("test_metrics", {}),
                        "checkpoint_size_mb": d.get("checkpoint_size_mb", 0.0),
                    })
                except Exception:
                    pass
            items.append(meta)
        return items

    def get_default_model_id(self) -> str:
        avail = self.available_models()
        if not avail:
            raise RuntimeError("No trained model checkpoints found.")
        self._load_ensemble_config()
        if self.ensemble_config and any(m["id"] == "ensemble" for m in avail):
            return "ensemble"
        best = max(avail, key=lambda m: m.get("test_metrics", {}).get("roc_auc", 0.0))
        return best["id"]

    def _load_single(self, model_id: str) -> Tuple[HistoModelWrapper, Dict]:
        with self._lock:
            if model_id in self._cache:
                return self._cache[model_id]
            ckpt_path = self.checkpoint_dir / f"{model_id}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Checkpoint not found for model '{model_id}': {ckpt_path}")
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            arch_id = payload["arch_id"]
            model = build_model(arch_id, pretrained=False)
            model.load_state_dict(payload["state_dict"], strict=True)
            model.to(self.device)
            model.eval()
            meta = {
                "id": model_id,
                "arch_id": arch_id,
                "model_name": payload.get("model_name", model_id),
                "input_size": int(payload.get("input_size", model.input_size)),
                "temperature": float(payload.get("temperature", 1.0)),
                "val_metrics": payload.get("val_metrics", {}),
                "test_metrics": payload.get("test_metrics", {}),
            }
            self._cache[model_id] = (model, meta)
            return model, meta

    def predict(
        self,
        source: Union[str, Path, bytes, Image.Image, np.ndarray],
        model_id: Optional[str] = None,
        generate_xai: bool = True,
        full_xai: bool = False,
        prediction_id: Optional[str] = None,
    ) -> Dict:
        t0 = time.time()
        qcfg = self.cfg["quality"]
        quality = assess_image_quality(
            source,
            min_dimension=qcfg["min_dimension"],
            blur_laplacian_threshold=qcfg["blur_laplacian_threshold"],
            dark_mean_threshold=qcfg["dark_mean_threshold"],
            bright_mean_threshold=qcfg["bright_mean_threshold"],
            low_contrast_std_threshold=qcfg["low_contrast_std_threshold"],
            white_fraction_threshold=qcfg["white_fraction_threshold"],
        )
        if not quality.valid:
            return {
                "valid": False,
                "error": "; ".join(quality.errors),
                "quality": quality.to_dict(),
            }

        rgb_arr, _ = load_rgb_image(source)
        pil_img = Image.fromarray(rgb_arr, mode="RGB")

        chosen_id = model_id or self.get_default_model_id()
        pred_id = prediction_id or uuid.uuid4().hex[:12]
        ucfg = self.cfg["uncertainty"]

        ensemble_members_out: Optional[List[Dict]] = None
        if chosen_id == "ensemble":
            self._load_ensemble_config()
            if not self.ensemble_config:
                raise RuntimeError("Ensemble configuration not found.")
            members = self.ensemble_config["members"]
            member_probs: List[float] = []
            weighted_sum = 0.0
            total_w = 0.0
            ensemble_members_out = []
            primary_model_id = members[0]["id"]
            primary_model, primary_meta = self._load_single(primary_model_id)

            for m in members:
                mdl, meta = self._load_single(m["id"])
                u_m = estimate_uncertainty(
                    mdl, pil_img, meta["input_size"], self.device,
                    temperature=meta["temperature"],
                    mc_passes=max(4, ucfg["mc_dropout_passes"] // 2),
                    tta_passes=ucfg["tta_passes"],
                    uncertain_low=ucfg["uncertain_prob_low"],
                    uncertain_high=ucfg["uncertain_prob_high"],
                    std_threshold=ucfg["uncertain_std_threshold"],
                    entropy_threshold=ucfg["entropy_threshold"],
                    quality_status=quality.status,
                    quality_score=quality.quality_score,
                )
                w = float(m["weight"])
                p = float(u_m["calibrated_probability"])
                weighted_sum += w * p
                total_w += w
                member_probs.append(p)
                ensemble_members_out.append({
                    "id": m["id"],
                    "model_name": meta["model_name"],
                    "weight": round(w, 4),
                    "tumor_probability": round(p, 4),
                })

            ens_prob = weighted_sum / max(total_w, 1e-8)
            uncertainty = estimate_uncertainty(
                primary_model, pil_img, primary_meta["input_size"], self.device,
                temperature=primary_meta["temperature"],
                mc_passes=ucfg["mc_dropout_passes"],
                tta_passes=ucfg["tta_passes"],
                uncertain_low=ucfg["uncertain_prob_low"],
                uncertain_high=ucfg["uncertain_prob_high"],
                std_threshold=ucfg["uncertain_std_threshold"],
                entropy_threshold=ucfg["entropy_threshold"],
                quality_status=quality.status,
                quality_score=quality.quality_score,
                ensemble_probs=member_probs,
            )
            # Anchor probability to weighted ensemble probability
            tumor_prob = float(np.clip(ens_prob, 0.0, 1.0))
            uncertainty["calibrated_probability"] = round(tumor_prob, 4)
            uncertainty["combined_probability"] = round(tumor_prob, 4)
            model_name_disp = self.ensemble_config.get("name", "Weighted Ensemble")
            xai_model, xai_meta = primary_model, primary_meta
        else:
            mdl, meta = self._load_single(chosen_id)
            uncertainty = estimate_uncertainty(
                mdl, pil_img, meta["input_size"], self.device,
                temperature=meta["temperature"],
                mc_passes=ucfg["mc_dropout_passes"],
                tta_passes=ucfg["tta_passes"],
                uncertain_low=ucfg["uncertain_prob_low"],
                uncertain_high=ucfg["uncertain_prob_high"],
                std_threshold=ucfg["uncertain_std_threshold"],
                entropy_threshold=ucfg["entropy_threshold"],
                quality_status=quality.status,
                quality_score=quality.quality_score,
            )
            tumor_prob = float(uncertainty["combined_probability"])
            model_name_disp = meta["model_name"]
            xai_model, xai_meta = mdl, meta

        predicted_label = "Tumor" if tumor_prob >= 0.5 else "Normal"
        normal_prob = float(np.clip(1.0 - tumor_prob, 0.0, 1.0))

        xai_result = None
        if generate_xai:
            target_cls = 1 if tumor_prob >= 0.5 else 0
            xai_result = generate_xai_bundle(
                model=xai_model,
                img=pil_img,
                input_size=xai_meta["input_size"],
                device=self.device,
                out_dir=self.heatmaps_dir,
                prefix=pred_id,
                target_class=target_cls,
                include_full=full_xai,
                ig_steps=12 if self.device.type == "cpu" else 20,
            )
            xai_result["xai_backbone"] = xai_meta["model_name"]

        summary = build_grounded_research_summary(
            prediction=predicted_label,
            model_name=model_name_disp,
            tumor_prob=tumor_prob,
            uncertainty=uncertainty,
            quality=quality.to_dict(),
            xai=xai_result,
            ensemble_members=ensemble_members_out,
        )

        elapsed_ms = round((time.time() - t0) * 1000.0, 1)

        return {
            "valid": True,
            "prediction_id": pred_id,
            "model_id": chosen_id,
            "model_name": model_name_disp,
            "predicted_class": predicted_label,
            "tumor_probability": round(tumor_prob, 4),
            "normal_probability": round(normal_prob, 4),
            "uncertainty": uncertainty,
            "quality": quality.to_dict(),
            "ensemble_members": ensemble_members_out,
            "xai": xai_result,
            "research_summary": summary,
            "inference_time_ms": elapsed_ms,
            "device": str(self.device),
            "disclaimer": (
                "Research and clinical decision-support prototype only. Softmax/calibrated "
                "probabilities are not guaranteed probabilities of clinical correctness."
            ),
        }

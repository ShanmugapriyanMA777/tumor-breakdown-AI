"""FastAPI integration tests for HistoVision AI backend."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _png_bytes(seed: int = 99) -> bytes:
    rng = np.random.default_rng(seed)
    arr = np.clip(rng.normal(160, 35, (96, 96, 3)), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_dashboard(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["project"] == "HistoVision AI"

    d = client.get("/api/dashboard/overview")
    assert d.status_code == 200
    assert "counts" in d.json()
    assert "database" in d.json()


def test_auth_register_login_me(client):
    import uuid
    email = f"pytest_{uuid.uuid4().hex[:8]}@histovision.test"
    reg = client.post("/api/auth/register", json={
        "name": "Test Researcher",
        "email": email,
        "password": "StrongTestPassword123!",
        "role": "researcher",
    })
    assert reg.status_code == 201
    token = reg.json()["access_token"]

    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == email

    bad = client.post("/api/auth/login", json={"email": email, "password": "wrongpassword"})
    assert bad.status_code == 401

    ok = client.post("/api/auth/login", json={"email": email, "password": "StrongTestPassword123!"})
    assert ok.status_code == 200


def test_analyze_invalid_files_rejected(client):
    r_ext = client.post("/api/analyze", files={"file": ("malware.exe", b"abc", "application/octet-stream")})
    assert r_ext.status_code == 400

    r_empty = client.post("/api/analyze", files={"file": ("empty.png", b"", "image/png")})
    assert r_empty.status_code == 400

    r_corrupt = client.post("/api/analyze", files={"file": ("bad.png", b"not-a-valid-png", "image/png")})
    assert r_corrupt.status_code == 422


def test_analyze_and_pdf_when_models_exist(client):
    models_res = client.get("/api/models")
    assert models_res.status_code == 200
    if not models_res.json().get("models"):
        pytest.skip("No trained checkpoints available yet.")

    png = _png_bytes(12)
    r = client.post(
        "/api/analyze",
        files={"file": ("pytest_patch.png", png, "image/png")},
        data={"full_xai": "true"},
    )
    assert r.status_code == 200
    pred = r.json()
    assert pred["predicted_class"] in ("Tumor", "Normal")
    assert 0.0 <= pred["tumour_probability"] <= 1.0
    assert pred["xai"] is not None
    assert "gradcam" in pred["xai"]["files"]
    assert "gradcam_plus" in pred["xai"]["files"]
    assert "integrated_gradients" in pred["xai"]["files"]
    assert "occlusion" in pred["xai"]["files"]

    # Retrieve persisted case & PDF report
    pid = pred["id"]
    det = client.get(f"/api/predictions/{pid}")
    assert det.status_code == 200
    pdf = client.get(f"/api/reports/prediction/{pid}/pdf")
    assert pdf.status_code == 200
    assert pdf.headers["content-type"] == "application/pdf"
    assert len(pdf.content) > 5000

    # Batch analyze + CSV export
    br = client.post(
        "/api/batch-analyze",
        files=[
            ("files", ("p1.png", _png_bytes(1), "image/png")),
            ("files", ("p2.png", _png_bytes(2), "image/png")),
        ],
        data={"generate_xai": "false"},
    )
    assert br.status_code == 200
    bid = br.json()["batch_id"]
    assert br.json()["summary"]["processed"] == 2
    csv_r = client.get(f"/api/batch/{bid}/export-csv")
    assert csv_r.status_code == 200
    assert "prediction_id" in csv_r.text

    all_csv = client.get("/api/predictions/export-csv")
    assert all_csv.status_code == 200
    assert "prediction_id" in all_csv.text

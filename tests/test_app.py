"""Automated unit and integration tests for VeriCheck."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as flask_app_module
from src.preprocessing import extract_text_signals, preprocess_with_details


def test_preprocessing_cleans_social_media_noise():
    raw = "BREAKING!! @user123 check https://t.co/xyz123 #FakeNews — this is NOT true!! 😊"
    res = preprocess_with_details(raw)

    assert "https" not in res.cleaned_text
    assert "user123" not in res.cleaned_text
    assert "fakenews" in res.cleaned_text
    # Negation word "not" should be preserved for semantic meaning
    assert "not" in res.tokens
    assert res.urls_removed == 1
    assert res.mentions_removed == 1
    assert res.hashtags_normalized == 1
    assert res.stop_words_removed >= 1


def test_extract_text_signals():
    raw = "SHOCKING BREAKING NEWS!! Share before deleted! https://example.com #Alert @news"
    signals = extract_text_signals(raw)

    assert signals["exclamation_count"] == 3
    assert signals["url_count"] == 1
    assert signals["mention_count"] == 1
    assert signals["hashtag_count"] == 1
    assert signals["caps_ratio"] > 0.25
    assert "breaking" in signals["sensational_phrases"]
    assert "shocking" in signals["sensational_phrases"]


@pytest.fixture
def client():
    flask_app_module.app.config["TESTING"] = True
    with flask_app_module.app.test_client() as c:
        yield c


def _get_guest_headers(client) -> dict[str, str]:
    resp = client.post("/api/auth/token", json={"mode": "guest"})
    assert resp.status_code == 200
    token = resp.get_json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_health_endpoint(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["model_loaded"] is True
    assert data["dataset_total_rows"] > 100


def test_index_page_renders(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"VeriCheck" in resp.data


def test_protected_endpoints_require_jwt(client):
    assert client.post("/api/verify", json={"text": "Some valid news text for testing."}).status_code == 401
    assert client.get("/api/metrics").status_code == 401
    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/models").status_code == 401
    assert client.post(
        "/api/verify",
        headers={"Authorization": "Bearer invalid.jwt.token"},
        json={"text": "Some valid news text for testing."},
    ).status_code == 401


def test_demo_user_login_and_auth_me(client):
    bad = client.post("/api/auth/token", json={"mode": "login", "username": "reviewer", "password": "wrong"})
    assert bad.status_code == 401

    good = client.post("/api/auth/token", json={"mode": "login", "username": "reviewer", "password": "Verify@2026"})
    assert good.status_code == 200
    token = good.get_json()["access_token"]

    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.get_json()["username"] == "reviewer"


def test_register_new_user(client):
    resp = client.post("/api/auth/register", json={
        "display_name": "Test Student",
        "username": "test_student_01",
        "password": "StrongPassword123",
    })
    assert resp.status_code == 201
    data = resp.get_json()
    assert "access_token" in data
    assert data["user"]["username"] == "test_student_01"

    dup = client.post("/api/auth/register", json={
        "display_name": "Dup",
        "username": "test_student_01",
        "password": "StrongPassword123",
    })
    assert dup.status_code == 409


def test_verify_input_validation(client):
    headers = _get_guest_headers(client)

    assert client.post("/api/verify", headers=headers, json={"text": ""}).status_code == 400
    assert client.post("/api/verify", headers=headers, json={"text": "short"}).status_code == 400
    assert client.post("/api/verify", headers=headers, json={"text": "https://t.co/abc @user1 @user2"}).status_code == 400
    assert client.post("/api/verify", headers=headers, json={"text": "Valid news headline goes here", "model": "unknown_model"}).status_code == 400


def test_verify_and_compare_end_to_end(client):
    headers = _get_guest_headers(client)
    sample_text = (
        "World Health Organization confirms updated guidelines for seasonal vaccination "
        "following peer-reviewed clinical studies published across multiple countries."
    )
    resp = client.post("/api/verify", headers=headers, json={"text": sample_text})
    assert resp.status_code == 200
    data = resp.get_json()

    assert data["label"] in {"Genuine", "Fake"}
    assert 0 <= data["confidence"] <= 100
    assert abs((data["probabilities"]["genuine"] + data["probabilities"]["fake"]) - 100.0) < 0.2
    assert isinstance(data["low_confidence"], bool)
    assert "preprocessing" in data
    assert "top_signals" in data
    assert "disclaimer" in data

    # Test 4-model comparison endpoint
    cmp_resp = client.post("/api/verify/compare", headers=headers, json={"text": sample_text})
    assert cmp_resp.status_code == 200
    cmp_data = cmp_resp.get_json()
    assert len(cmp_data["comparisons"]) == 4
    assert cmp_data["summary"]["consensus"] in {"Unanimous", "Majority", "Split"}


def test_metrics_endpoint_contains_all_four_models(client):
    headers = _get_guest_headers(client)
    resp = client.get("/api/metrics", headers=headers)
    assert resp.status_code == 200
    data = resp.get_json()

    for key in ("logistic_regression", "naive_bayes", "svm", "random_forest"):
        assert key in data["models"]
        m = data["models"][key]
        for field in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "confusion_matrix"):
            assert field in m


def test_sparse_vocab_triggers_low_confidence(client):
    headers = _get_guest_headers(client)
    resp = client.post(
        "/api/verify",
        headers=headers,
        json={"text": "Zylophoric blorptangle widgets shimmered quietly across nebula."},
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["low_confidence"] is True
    assert "Uncertain" in data["risk_level"]


def test_pwa_manifest_service_worker_and_app_info(client):
    manifest = client.get("/manifest.json")
    assert manifest.status_code == 200
    assert "application/manifest+json" in manifest.content_type
    m_data = manifest.get_json()
    assert m_data["short_name"] == "VeriCheck"
    assert m_data["display"] == "standalone"
    assert len(m_data["icons"]) >= 2

    sw = client.get("/sw.js")
    assert sw.status_code == 200
    assert sw.headers.get("Service-Worker-Allowed") == "/"

    ico = client.get("/favicon.ico")
    assert ico.status_code == 200

    info = client.get("/api/app-info")
    assert info.status_code == 200
    assert info.get_json()["pwa_ready"] is True



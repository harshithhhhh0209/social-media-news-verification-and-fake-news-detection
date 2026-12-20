"""Flask backend API with JWT authentication for Social Media News Verification.

Architecture (matches Capstone Phase-I Report Section 3.2):
  Web Interface (HTML/CSS/JS)
        |  (HTTPS / HTTP + Authorization: Bearer <JWT>)
  Flask Backend API
        |
  NLP Preprocessing -> TF-IDF Feature Extraction -> Trained ML Classifier
        |
  Verification Result (Genuine / Fake + Confidence Score + Advisory + Signals)

Privacy: User-submitted news text is processed purely in memory and never stored.
"""

from __future__ import annotations

import logging
import os
import re
import socket
from datetime import datetime, timedelta, timezone
from functools import wraps
from pathlib import Path
from typing import Callable

import jwt
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.security import check_password_hash, generate_password_hash

from src.config import (
    JWT_ALGORITHM,
    JWT_EXPIRY_MINUTES,
    JWT_SECRET_KEY,
    MAX_INPUT_LENGTH,
    MIN_INPUT_LENGTH,
)
from src.predictor import NewsVerifier

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024  # 256 KB request body cap

# Server startup timestamp for health checks
STARTED_AT = datetime.now(timezone.utc).isoformat()

# In-memory user store for demonstration (hashed passwords via Werkzeug).
# Production deployments should back this with a persistent database.
USERS_DB: dict[str, dict] = {
    "reviewer": {
        "username": "reviewer",
        "display_name": "Capstone Reviewer",
        "role": "reviewer",
        "password_hash": generate_password_hash(os.environ.get("DEMO_USER_PASSWORD", "Verify@2026")),
    }
}

USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")

# Load ML inference engine
verifier = NewsVerifier()


def _create_access_token(username: str, role: str, display_name: str) -> tuple[str, str]:
    """Generate a signed HS256 JWT access token and its ISO expiry timestamp."""
    now = datetime.now(timezone.utc)
    expires = now + timedelta(minutes=JWT_EXPIRY_MINUTES)
    payload = {
        "sub": username,
        "name": display_name,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int(expires.timestamp()),
    }
    token = jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)
    return token, expires.isoformat()


def jwt_required(fn: Callable) -> Callable:
    """Decorator enforcing a valid Bearer JWT on protected API endpoints."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return jsonify({
                "error": "Missing or invalid Authorization header. Expected 'Bearer <JWT>'."
            }), 401

        token = auth_header.split(" ", 1)[1].strip()
        if not token:
            return jsonify({"error": "Empty authentication token."}), 401

        try:
            claims = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        except jwt.ExpiredSignatureError:
            return jsonify({"error": "Session token has expired. Please request a new token."}), 401
        except jwt.InvalidTokenError:
            return jsonify({"error": "Invalid authentication token."}), 401

        request.jwt_claims = claims  # type: ignore[attr-defined]
        return fn(*args, **kwargs)

    return wrapper


@app.after_request
def add_security_headers(response):
    """Attach baseline defensive HTTP security headers."""
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


STATIC_DIR = Path(__file__).resolve().parent / "static"


def _get_local_lan_ip() -> str | None:
    """Best-effort detection of the host machine's local Wi-Fi IPv4 address."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except Exception:
        return None


@app.route("/", methods=["GET"])
def index():
    """Serve the web application interface."""
    return render_template("index.html")


@app.route("/manifest.json", methods=["GET"])
def pwa_manifest():
    """Serve the Progressive Web App manifest with proper MIME type."""
    return send_from_directory(
        STATIC_DIR,
        "manifest.json",
        mimetype="application/manifest+json",
    )


@app.route("/sw.js", methods=["GET"])
def service_worker():
    """Serve the service worker at root scope so it caches the full app shell."""
    resp = send_from_directory(STATIC_DIR, "sw.js", mimetype="application/javascript")
    resp.headers["Service-Worker-Allowed"] = "/"
    resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.route("/favicon.ico", methods=["GET"])
def favicon():
    """Serve the multi-size VeriCheck app icon."""
    return send_from_directory(STATIC_DIR / "icons", "vericheck.ico", mimetype="image/x-icon")


@app.route("/api/app-info", methods=["GET"])
def app_info():
    """Return local app metadata and LAN URL hint for mobile installation."""
    port = int(os.environ.get("FLASK_PORT", "5000"))
    host = request.host.split(":")[0]
    lan_ip = _get_local_lan_ip()
    return jsonify({
        "name": "VeriCheck",
        "version": "2.0.0",
        "pwa_ready": (STATIC_DIR / "manifest.json").exists() and (STATIC_DIR / "sw.js").exists(),
        "local_url": f"http://127.0.0.1:{port}",
        "lan_url": f"http://{lan_ip}:{port}" if lan_ip else None,
        "listening_host": host,
    })


@app.route("/api/health", methods=["GET"])
def health():
    """Public health and readiness check."""
    dataset_info = verifier.metrics.get("dataset", {}) if verifier.loaded else {}
    return jsonify({
        "status": "ok" if verifier.loaded else "model_not_trained",
        "model_loaded": verifier.loaded,
        "best_model": verifier.metrics.get("best_model_name") if verifier.loaded else None,
        "dataset_total_rows": dataset_info.get("total_rows", 0),
        "jwt_algorithm": JWT_ALGORITHM,
        "jwt_expiry_minutes": JWT_EXPIRY_MINUTES,
        "started_at": STARTED_AT,
    })


@app.route("/api/auth/register", methods=["POST"])
def register():
    """Register a new local session account and return a JWT token."""
    data = request.get_json(silent=True) or {}
    username = str(data.get("username", "")).strip().lower()
    password = str(data.get("password", ""))
    display_name = str(data.get("display_name", "")).strip() or username

    if not USERNAME_PATTERN.match(username):
        return jsonify({
            "error": "Username must be 3–32 characters (letters, numbers, '.', '_', '-')."
        }), 400
    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters long."}), 400
    if username in USERS_DB:
        return jsonify({"error": "That username is already registered."}), 409

    USERS_DB[username] = {
        "username": username,
        "display_name": display_name[:48],
        "role": "user",
        "password_hash": generate_password_hash(password),
    }

    token, expires_at = _create_access_token(username, "user", USERS_DB[username]["display_name"])
    return jsonify({
        "access_token": token,
        "token_type": "Bearer",
        "expires_at": expires_at,
        "user": {
            "username": username,
            "display_name": USERS_DB[username]["display_name"],
            "role": "user",
        },
    }), 201


@app.route("/api/auth/token", methods=["POST"])
def issue_token():
    """Authenticate a user or create a short-lived guest JWT session."""
    data = request.get_json(silent=True) or {}
    mode = str(data.get("mode", "login")).strip().lower()

    if mode == "guest":
        username = "guest_session"
        display_name = "Guest User"
        role = "guest"
        token, expires_at = _create_access_token(username, role, display_name)
        return jsonify({
            "access_token": token,
            "token_type": "Bearer",
            "expires_at": expires_at,
            "user": {
                "username": username,
                "display_name": display_name,
                "role": role,
            },
        })

    username = str(data.get("username", "")).strip().lower()
    password = str(data.get("password", ""))

    user = USERS_DB.get(username)
    if not user or not check_password_hash(user["password_hash"], password):
        return jsonify({"error": "Invalid username or password."}), 401

    token, expires_at = _create_access_token(user["username"], user["role"], user["display_name"])
    return jsonify({
        "access_token": token,
        "token_type": "Bearer",
        "expires_at": expires_at,
        "user": {
            "username": user["username"],
            "display_name": user["display_name"],
            "role": user["role"],
        },
    })


@app.route("/api/auth/me", methods=["GET"])
@jwt_required
def auth_me():
    """Verify the active JWT token and return session identity."""
    claims = request.jwt_claims  # type: ignore[attr-defined]
    return jsonify({
        "username": claims.get("sub"),
        "display_name": claims.get("name"),
        "role": claims.get("role"),
        "exp": claims.get("exp"),
        "iat": claims.get("iat"),
    })


@app.route("/api/samples", methods=["GET"])
def get_samples():
    """Return representative held-out unseen test samples for quick verification demos."""
    if not verifier.loaded:
        return jsonify({"samples": []})
    return jsonify({"samples": verifier.metrics.get("sample_test_items", [])})


@app.route("/api/models", methods=["GET"])
@jwt_required
def list_models():
    """Return available trained classifiers."""
    if not verifier.loaded:
        return jsonify({"error": "Models are not trained yet."}), 503
    return jsonify({
        "best_model_key": verifier.metrics.get("best_model_key"),
        "models": verifier.get_available_models(),
    })


@app.route("/api/metrics", methods=["GET"])
@jwt_required
def get_metrics():
    """Return evaluation metrics, confusion matrices, and dataset composition."""
    if not verifier.loaded:
        return jsonify({"error": "Model evaluation metrics are unavailable. Run training first."}), 503
    # Omit sample_test_items to keep payload crisp
    payload = {k: v for k, v in verifier.metrics.items() if k != "sample_test_items"}
    return jsonify(payload)


def _validate_news_text(raw_value) -> tuple[str | None, str | None]:
    """Validate user-submitted text input strictly."""
    if not isinstance(raw_value, str):
        return None, "Please submit news content as text."
    cleaned = raw_value.strip()
    if not cleaned:
        return None, "Input text is empty. Please paste a news headline, social media post, or article."
    if len(cleaned) < MIN_INPUT_LENGTH:
        return None, f"Input is too short (minimum {MIN_INPUT_LENGTH} characters). Please enter a complete headline or post."
    if len(cleaned) > MAX_INPUT_LENGTH:
        return None, f"Input exceeds the maximum length of {MAX_INPUT_LENGTH:,} characters."
    return cleaned, None


@app.route("/api/verify", methods=["POST"])
@jwt_required
def verify_news():
    """Verify a submitted news headline, post, or article using the trained ML pipeline."""
    if not verifier.loaded:
        return jsonify({"error": "Trained model artifacts are missing. Please run training first."}), 503

    data = request.get_json(silent=True) or {}
    text, err = _validate_news_text(data.get("text"))
    if err:
        return jsonify({"error": err}), 400

    model_key = data.get("model")
    if model_key is not None and not isinstance(model_key, str):
        return jsonify({"error": "Invalid model selector."}), 400
    if model_key and model_key not in verifier.models:
        return jsonify({"error": f"Unknown model '{model_key}'. Choose from: {list(verifier.models.keys())}"}), 400

    try:
        result = verifier.predict(text, model_key=model_key)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        logger.exception("Unexpected error during news verification.")
        return jsonify({"error": "An internal error occurred while analyzing the text."}), 500

    # Privacy: never log or store user-submitted text
    return jsonify(result)


@app.route("/api/verify/compare", methods=["POST"])
@jwt_required
def compare_models_on_input():
    """Run the same submitted text across all four trained classifiers for side-by-side comparison."""
    if not verifier.loaded:
        return jsonify({"error": "Trained model artifacts are missing."}), 503

    data = request.get_json(silent=True) or {}
    text, err = _validate_news_text(data.get("text"))
    if err:
        return jsonify({"error": err}), 400

    comparisons = []
    best_key = verifier.metrics.get("best_model_key")
    for key in verifier.models:
        try:
            res = verifier.predict(text, model_key=key)
            comparisons.append({
                "key": key,
                "name": res["model_used"]["name"],
                "is_best": key == best_key,
                "label": res["label"],
                "confidence": res["confidence"],
                "low_confidence": res["low_confidence"],
                "probabilities": res["probabilities"],
                "processing_time_ms": res["processing_time_ms"],
            })
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    fake_votes = sum(1 for item in comparisons if item["label"] == "Fake")
    genuine_votes = len(comparisons) - fake_votes
    consensus = "Unanimous" if fake_votes in (0, len(comparisons)) else "Majority" if fake_votes != genuine_votes else "Split"

    return jsonify({
        "comparisons": comparisons,
        "summary": {
            "fake_votes": fake_votes,
            "genuine_votes": genuine_votes,
            "consensus": consensus,
        },
    })


@app.errorhandler(404)
def not_found(_err):
    if request.path.startswith("/api/"):
        return jsonify({"error": "API endpoint not found."}), 404
    return render_template("index.html"), 404


@app.errorhandler(413)
def payload_too_large(_err):
    return jsonify({"error": "Request payload is too large."}), 413


if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    logger.info("Starting Social Media News Verification API at http://%s:%d", host, port)
    app.run(host=host, port=port, debug=debug)

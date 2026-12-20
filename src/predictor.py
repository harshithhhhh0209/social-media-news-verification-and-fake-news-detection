"""Inference engine for classifying social media news content.

Loads the persisted TF-IDF vectorizer and trained ML classifiers from models/.
Provides:
- Genuine / Fake prediction
- Confidence score (0–100%) and per-class probabilities
- Low-confidence flagging and user advisory
- Step-by-step NLP preprocessing summary
- Per-prediction feature contribution explainability (top terms pushing toward Fake / Genuine)
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import joblib
import numpy as np

from src.config import (
    ALL_MODELS_PATH,
    BEST_MODEL_PATH,
    DISCLAIMER,
    LABEL_NAMES,
    LOW_CONFIDENCE_THRESHOLD,
    METRICS_PATH,
    VECTORIZER_PATH,
)
from src.preprocessing import extract_text_signals, preprocess_with_details


class NewsVerifier:
    """Thread-safe inference wrapper around trained TF-IDF + ML models."""

    def __init__(
        self,
        best_model_path: Path = BEST_MODEL_PATH,
        vectorizer_path: Path = VECTORIZER_PATH,
        all_models_path: Path = ALL_MODELS_PATH,
        metrics_path: Path = METRICS_PATH,
        low_confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.best_model_path = best_model_path
        self.vectorizer_path = vectorizer_path
        self.all_models_path = all_models_path
        self.metrics_path = metrics_path
        self.low_confidence_threshold = low_confidence_threshold

        self._lock = threading.Lock()
        self.vectorizer = None
        self.best_model = None
        self.models: dict[str, object] = {}
        self.metrics: dict = {}
        self.feature_names: np.ndarray | None = None
        self.explainer_coef: np.ndarray | None = None
        self.loaded = False

        self.load()

    def load(self) -> None:
        """Load persisted vectorizer, models, and evaluation metadata."""
        with self._lock:
            if not self.vectorizer_path.exists() or not self.best_model_path.exists():
                self.loaded = False
                return

            self.vectorizer = joblib.load(self.vectorizer_path)
            self.best_model = joblib.load(self.best_model_path)
            self.feature_names = np.array(self.vectorizer.get_feature_names_out())

            if self.metrics_path.exists():
                self.metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            else:
                self.metrics = {}

            if self.all_models_path.exists():
                self.models = joblib.load(self.all_models_path)
            else:
                best_key = self.metrics.get("best_model_key", "best")
                self.models = {best_key: self.best_model}

            # Prefer Logistic Regression coefficients for intuitive local term explanations
            if "logistic_regression" in self.models and hasattr(self.models["logistic_regression"], "coef_"):
                self.explainer_coef = self.models["logistic_regression"].coef_[0]
            elif hasattr(self.best_model, "coef_"):
                self.explainer_coef = self.best_model.coef_[0]
            else:
                self.explainer_coef = None

            self.loaded = True

    def get_available_models(self) -> list[dict]:
        """Return metadata list of loaded classifiers."""
        best_key = self.metrics.get("best_model_key")
        meta_models = self.metrics.get("models", {})
        items = []
        for key in self.models:
            info = meta_models.get(key, {})
            items.append({
                "key": key,
                "name": info.get("name", key.replace("_", " ").title()),
                "is_best": key == best_key,
                "f1_score": info.get("f1_score"),
                "accuracy": info.get("accuracy"),
            })
        return items

    def _explain_prediction(self, tfidf_vec, top_k: int = 8) -> list[dict]:
        """Return top contributing TF-IDF terms for the submitted text."""
        if self.feature_names is None or self.explainer_coef is None:
            return []

        row = tfidf_vec.tocoo()
        if row.nnz == 0:
            return []

        contributions = []
        for col_idx, val in zip(row.col, row.data):
            impact = float(val * self.explainer_coef[col_idx])
            if abs(impact) < 1e-4:
                continue
            contributions.append({
                "term": str(self.feature_names[col_idx]),
                "direction": "Fake" if impact > 0 else "Genuine",
                "impact": round(abs(impact), 4),
                "signed_impact": round(impact, 4),
                "tfidf": round(float(val), 4),
            })

        contributions.sort(key=lambda item: item["impact"], reverse=True)
        return contributions[:top_k]

    def _build_advisory(self, label: str, confidence_prob: float, low_confidence: bool) -> tuple[str, str]:
        """Generate human-readable risk level and guidance."""
        if low_confidence:
            return (
                "Uncertain — Needs Manual Check",
                "The model's confidence is below the reliability threshold. "
                "Please cross-check this claim with reputable news outlets or independent fact-checkers before trusting or sharing.",
            )
        if label == "Fake":
            if confidence_prob >= 0.85:
                return (
                    "High Risk of Misinformation",
                    "Strong linguistic patterns associated with fake or misleading news were detected. "
                    "Verify the original source and avoid forwarding until independently confirmed.",
                )
            return (
                "Likely Fake — Verify Carefully",
                "The text shares notable patterns with misleading news items in the training data. "
                "Check credible news sources before acting on or sharing it.",
            )
        else:
            if confidence_prob >= 0.85:
                return (
                    "Likely Genuine (High Confidence)",
                    "The language strongly resembles verified genuine news items. "
                    "Still consider checking the original publisher for breaking or sensitive topics.",
                )
            return (
                "Likely Genuine — Moderate Confidence",
                "The text leans toward genuine reporting, though some uncertainty remains. "
                "Confirm key claims with a primary source if the topic is important.",
            )

    def predict(self, text: str, model_key: str | None = None) -> dict:
        """Classify news text and return full structured verification report."""
        if not self.loaded:
            raise RuntimeError("Trained model artifacts are not loaded. Run training first.")

        t0 = time.perf_counter()
        prep = preprocess_with_details(text)
        text_signals = extract_text_signals(text)

        if not prep.cleaned_text:
            raise ValueError(
                "No meaningful words remained after removing links, mentions, and stop words. "
                "Please enter a full headline, social media post, or article excerpt."
            )

        best_key = self.metrics.get("best_model_key")
        selected_key = model_key if (model_key and model_key in self.models) else best_key
        if selected_key and selected_key in self.models:
            classifier = self.models[selected_key]
        else:
            classifier = self.best_model
            selected_key = best_key or "best"

        model_info = self.metrics.get("models", {}).get(selected_key, {})
        model_name = model_info.get("name", selected_key.replace("_", " ").title())

        X = self.vectorizer.transform([prep.cleaned_text])
        matched_vocab_terms = int(X.nnz)

        probs = classifier.predict_proba(X)[0]
        prob_genuine = float(probs[0])
        prob_fake = float(probs[1])

        pred_idx = 1 if prob_fake >= prob_genuine else 0
        label = LABEL_NAMES[pred_idx]
        confidence_prob = prob_fake if pred_idx == 1 else prob_genuine

        # Flag low confidence if probability is below threshold OR vocabulary coverage is too sparse
        token_count = max(prep.token_count, 1)
        unigram_matched = sum(
            1
            for col_idx in X.tocoo().col
            if self.feature_names is not None and " " not in str(self.feature_names[col_idx])
        )
        vocab_coverage = unigram_matched / token_count
        sparse_vocab = (matched_vocab_terms < 3) or (token_count >= 4 and vocab_coverage < 0.35)
        low_confidence = (confidence_prob < self.low_confidence_threshold) or sparse_vocab
        risk_level, advisory = self._build_advisory(label, confidence_prob, low_confidence)

        if sparse_vocab and confidence_prob >= self.low_confidence_threshold:
            advisory = (
                "Too few words from this submission appeared in the model's learned vocabulary "
                f"({unigram_matched}/{prep.token_count} recognized tokens), so this assessment is unreliable. "
                "Please verify this item manually with trusted sources."
            )

        top_signals = self._explain_prediction(X, top_k=8)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        return {
            "label": label,
            "is_fake": pred_idx == 1,
            "confidence": round(confidence_prob * 100, 2),
            "confidence_threshold": round(self.low_confidence_threshold * 100, 1),
            "low_confidence": low_confidence,
            "probabilities": {
                "genuine": round(prob_genuine * 100, 2),
                "fake": round(prob_fake * 100, 2),
            },
            "risk_level": risk_level,
            "advisory": advisory,
            "model_used": {
                "key": selected_key,
                "name": model_name,
                "is_best": selected_key == best_key,
            },
            "matched_vocabulary_terms": matched_vocab_terms,
            "processing_time_ms": elapsed_ms,
            "preprocessing": {
                "cleaned_text": prep.cleaned_text,
                "original_char_count": prep.original_char_count,
                "original_word_count": prep.original_word_count,
                "urls_removed": prep.urls_removed,
                "mentions_removed": prep.mentions_removed,
                "hashtags_normalized": prep.hashtags_normalized,
                "stop_words_removed": prep.stop_words_removed,
                "token_count": prep.token_count,
            },
            "top_signals": top_signals,
            "text_signals": text_signals,
            "disclaimer": DISCLAIMER,
        }

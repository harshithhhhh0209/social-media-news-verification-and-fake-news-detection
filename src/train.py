"""Train, compare, and persist ML classifiers for news verification.

Implements the full Phase-II workflow from the Capstone Phase-I Report:
1. Load cleaned labelled dataset (FakeNewsNet + COVID-19 Fake News Dataset)
2. Stratified train/test split (80/20)
3. TF-IDF feature extraction (fit strictly on training data)
4. Train & compare 4 candidate classifiers:
   - Logistic Regression
   - Naive Bayes (MultinomialNB)
   - Support Vector Machine (Calibrated LinearSVC)
   - Random Forest
5. Evaluate with Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion Matrix,
   and per-source accuracy (to surface cross-domain generalization)
6. Select best classifier by F1-score and persist artifacts to models/
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

# Allow running directly as `python src/train.py`
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    ALL_MODELS_PATH,
    BEST_MODEL_PATH,
    LABEL_NAMES,
    LOW_CONFIDENCE_THRESHOLD,
    METRICS_PATH,
    MODELS_DIR,
    PREPARED_DATASET_PATH,
    VECTORIZER_PATH,
)
from src.preprocessing import preprocess_text

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def build_candidate_models(random_state: int = 42) -> dict:
    """Instantiate the four candidate classifiers specified in the report."""
    return {
        "logistic_regression": (
            "Logistic Regression",
            LogisticRegression(
                C=2.0,
                max_iter=1000,
                class_weight="balanced",
                random_state=random_state,
            ),
        ),
        "naive_bayes": (
            "Naive Bayes (MultinomialNB)",
            MultinomialNB(alpha=0.5),
        ),
        "svm": (
            "Support Vector Machine (LinearSVC)",
            CalibratedClassifierCV(
                estimator=LinearSVC(
                    C=0.7,
                    class_weight="balanced",
                    random_state=random_state,
                ),
                cv=3,
                method="sigmoid",
            ),
        ),
        "random_forest": (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=180,
                max_depth=45,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=random_state,
            ),
        ),
    }


def _select_sample_test_items(test_df: pd.DataFrame, max_per_source: int = 1) -> list[dict]:
    """Select clean, representative held-out test samples for one-click UI testing."""
    samples: list[dict] = []
    for source in sorted(test_df["source"].unique()):
        for label_int in (0, 1):
            subset = test_df[
                (test_df["source"] == source)
                & (test_df["label"] == label_int)
                & (test_df["text"].str.len().between(45, 280))
            ]
            if subset.empty:
                subset = test_df[(test_df["source"] == source) & (test_df["label"] == label_int)]
            if subset.empty:
                continue
            row = subset.iloc[0]
            samples.append({
                "title": f"{source} — {LABEL_NAMES[label_int]}",
                "source": source,
                "true_label": LABEL_NAMES[label_int],
                "text": str(row["text"]).strip(),
            })
            if len([s for s in samples if s["source"] == source and s["true_label"] == LABEL_NAMES[label_int]]) >= max_per_source:
                continue
    return samples


def train_and_evaluate(dataset_path: Path = PREPARED_DATASET_PATH, random_state: int = 42) -> dict:
    """Run full training, comparison, evaluation, and artifact persistence."""
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found at {dataset_path}. Run `python src/download_data.py` first."
        )

    logger.info("Loading dataset from %s ...", dataset_path)
    df = pd.read_csv(dataset_path)
    df = df.dropna(subset=["text", "label"]).copy()
    df["label"] = df["label"].astype(int)

    if "cleaned_text" not in df.columns:
        df["cleaned_text"] = df["text"].astype(str).apply(preprocess_text)
    df["cleaned_text"] = df["cleaned_text"].fillna("").astype(str)
    df = df[df["cleaned_text"].str.split().str.len() >= 2].reset_index(drop=True)

    # Stratify on source+label so every domain is proportionally represented in train & test
    strat_key = df["source"].astype(str) + "_" + df["label"].astype(str)
    if strat_key.value_counts().min() < 2:
        strat_key = df["label"]

    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=random_state,
        stratify=strat_key,
    )
    logger.info("Split complete: %d train rows | %d test rows", len(train_df), len(test_df))

    # TF-IDF feature extraction (fit strictly on training split)
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=30000,
        min_df=2,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(train_df["cleaned_text"])
    X_test = vectorizer.transform(test_df["cleaned_text"])
    y_train = train_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()
    logger.info("TF-IDF vocabulary size: %d features", len(vectorizer.vocabulary_))

    candidates = build_candidate_models(random_state=random_state)
    cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    trained_models: dict[str, object] = {}
    results: dict[str, dict] = {}

    for key, (display_name, model) in candidates.items():
        logger.info("Training %s ...", display_name)
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_time_s = round(time.perf_counter() - t0, 3)

        t1 = time.perf_counter()
        y_pred = model.predict(X_test)
        infer_time_ms = round(((time.perf_counter() - t1) / max(len(y_test), 1)) * 1000, 4)

        y_proba = model.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

        # 5-fold cross-validation F1 on training data for robustness check
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv_splitter, scoring="f1", n_jobs=-1)

        # Per-source accuracy on held-out test set
        per_source: dict[str, dict] = {}
        for source in sorted(test_df["source"].unique()):
            mask = (test_df["source"] == source).to_numpy()
            if mask.sum() == 0:
                continue
            per_source[source] = {
                "count": int(mask.sum()),
                "accuracy": round(float(accuracy_score(y_test[mask], y_pred[mask])), 4),
                "f1_score": round(float(f1_score(y_test[mask], y_pred[mask], pos_label=1, zero_division=0)), 4),
            }

        metrics = {
            "key": key,
            "name": display_name,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
            "cv_f1_mean": round(float(cv_scores.mean()), 4),
            "cv_f1_std": round(float(cv_scores.std()), 4),
            "confusion_matrix": {
                "tn": int(cm[0, 0]),  # Genuine correctly classified as Genuine
                "fp": int(cm[0, 1]),  # Genuine wrongly flagged as Fake
                "fn": int(cm[1, 0]),  # Fake missed (classified as Genuine)
                "tp": int(cm[1, 1]),  # Fake correctly caught as Fake
            },
            "train_time_seconds": train_time_s,
            "avg_inference_ms": infer_time_ms,
            "per_source": per_source,
        }
        results[key] = metrics
        trained_models[key] = model

        logger.info(
            "  -> Acc=%.4f | Prec=%.4f | Rec=%.4f | F1=%.4f | AUC=%.4f | CV-F1=%.4f±%.4f (%.2fs)",
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1_score"],
            metrics["roc_auc"],
            metrics["cv_f1_mean"],
            metrics["cv_f1_std"],
            train_time_s,
        )

    # Select best model by F1-score, tie-broken by accuracy then ROC-AUC
    best_key = max(
        results.keys(),
        key=lambda k: (results[k]["f1_score"], results[k]["accuracy"], results[k]["roc_auc"]),
    )
    best_model = trained_models[best_key]
    logger.info("Best model selected: %s (F1=%.4f)", results[best_key]["name"], results[best_key]["f1_score"])

    # Compute top global TF-IDF indicators using Logistic Regression weights (interpretable)
    feature_names = np.array(vectorizer.get_feature_names_out())
    lr_coefs = trained_models["logistic_regression"].coef_[0]
    top_fake_idx = np.argsort(lr_coefs)[-15:][::-1]
    top_genuine_idx = np.argsort(lr_coefs)[:15]
    top_global_terms = {
        "fake": [{"term": str(feature_names[i]), "weight": round(float(lr_coefs[i]), 3)} for i in top_fake_idx],
        "genuine": [{"term": str(feature_names[i]), "weight": round(float(abs(lr_coefs[i])), 3)} for i in top_genuine_idx],
    }

    # Dataset composition summary
    source_stats = []
    for source, group in df.groupby("source"):
        source_stats.append({
            "source": str(source),
            "total": int(len(group)),
            "genuine": int((group["label"] == 0).sum()),
            "fake": int((group["label"] == 1).sum()),
        })

    payload = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "best_model_key": best_key,
        "best_model_name": results[best_key]["name"],
        "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
        "positive_class": "Fake (1)",
        "dataset": {
            "total_rows": int(len(df)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "genuine_count": int((df["label"] == 0).sum()),
            "fake_count": int((df["label"] == 1).sum()),
            "sources": source_stats,
        },
        "tfidf": {
            "vocabulary_size": int(len(vectorizer.vocabulary_)),
            "ngram_range": [1, 2],
            "max_features": 30000,
            "min_df": 2,
            "sublinear_tf": True,
        },
        "models": results,
        "top_global_terms": top_global_terms,
        "sample_test_items": _select_sample_test_items(test_df),
    }

    # Persist artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, BEST_MODEL_PATH, compress=3)
    joblib.dump(vectorizer, VECTORIZER_PATH, compress=3)
    joblib.dump(trained_models, ALL_MODELS_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    logger.info("Saved model artifacts to %s", MODELS_DIR)
    return payload


if __name__ == "__main__":
    train_and_evaluate()

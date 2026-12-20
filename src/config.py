"""Central configuration for the Social Media News Verification System."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PREPARED_DATASET_PATH = DATA_DIR / "prepared_news_dataset.csv"
MODELS_DIR = BASE_DIR / "models"

BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
ALL_MODELS_PATH = MODELS_DIR / "all_models.joblib"
METRICS_PATH = MODELS_DIR / "evaluation_metrics.json"

# Confidence threshold below which predictions are flagged for manual verification
LOW_CONFIDENCE_THRESHOLD = float(os.environ.get("LOW_CONFIDENCE_THRESHOLD", "0.65"))

# Input validation constraints
MIN_INPUT_LENGTH = 10
MAX_INPUT_LENGTH = 15000

# JWT Authentication settings
JWT_ALGORITHM = "HS256"
JWT_EXPIRY_MINUTES = int(os.environ.get("JWT_EXPIRY_MINUTES", "60"))
JWT_SECRET_KEY = os.environ.get("JWT_SECRET_KEY") or secrets.token_hex(32)

# Publicly available labelled datasets referenced in the Capstone Phase-I Report
DATASET_SOURCES = {
    "fakenewsnet_politifact_fake": {
        "url": "https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset/politifact_fake.csv",
        "filename": "politifact_fake.csv",
        "label": 1,  # 1 = Fake
        "source": "FakeNewsNet (PolitiFact)",
        "text_column": "title",
    },
    "fakenewsnet_politifact_real": {
        "url": "https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset/politifact_real.csv",
        "filename": "politifact_real.csv",
        "label": 0,  # 0 = Genuine
        "source": "FakeNewsNet (PolitiFact)",
        "text_column": "title",
    },
    "fakenewsnet_gossipcop_fake": {
        "url": "https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset/gossipcop_fake.csv",
        "filename": "gossipcop_fake.csv",
        "label": 1,
        "source": "FakeNewsNet (GossipCop)",
        "text_column": "title",
    },
    "fakenewsnet_gossipcop_real": {
        "url": "https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset/gossipcop_real.csv",
        "filename": "gossipcop_real.csv",
        "label": 0,
        "source": "FakeNewsNet (GossipCop)",
        "text_column": "title",
    },
    "covid19_train": {
        "url": "https://raw.githubusercontent.com/diptamath/covid_fake_news/main/data/Constraint_Train.csv",
        "filename": "Constraint_Train.csv",
        "source": "COVID-19 Fake News (CONSTRAINT 2021)",
        "text_column": "tweet",
        "label_column": "label",
    },
    "covid19_val": {
        "url": "https://raw.githubusercontent.com/diptamath/covid_fake_news/main/data/Constraint_Val.csv",
        "filename": "Constraint_Val.csv",
        "source": "COVID-19 Fake News (CONSTRAINT 2021)",
        "text_column": "tweet",
        "label_column": "label",
    },
    "covid19_test": {
        "url": "https://raw.githubusercontent.com/diptamath/covid_fake_news/main/data/english_test_with_labels.csv",
        "filename": "english_test_with_labels.csv",
        "source": "COVID-19 Fake News (CONSTRAINT 2021)",
        "text_column": "tweet",
        "label_column": "label",
    },
}

# Fallback mirror URLs for COVID-19 dataset in case primary path differs
COVID_FALLBACK_URLS = {
    "covid19_train": [
        "https://raw.githubusercontent.com/diptamath/covid_fake_news/master/data/Constraint_Train.csv",
    ],
    "covid19_val": [
        "https://raw.githubusercontent.com/diptamath/covid_fake_news/master/data/Constraint_Val.csv",
    ],
    "covid19_test": [
        "https://raw.githubusercontent.com/diptamath/covid_fake_news/master/data/english_test_with_labels.csv",
    ],
}

# Cap GossipCop to prevent overwhelming PolitiFact & COVID-19 social posts
MAX_PER_SOURCE_CLASS = 3500

# Label encoding (matches report Section 3.2.VI: Fake is positive class for Precision/Recall)
LABEL_NAMES = {
    0: "Genuine",
    1: "Fake",
}

DISCLAIMER = (
    "This result is a preliminary automated assessment based on linguistic patterns "
    "in the submitted text. It does not check claims against external fact databases "
    "and is not a substitute for independent fact-checking or verifying the original source."
)

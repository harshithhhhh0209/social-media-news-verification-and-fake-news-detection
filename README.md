# VeriCheck — Social Media News Verification System

Phase-II implementation of the CMR University Capstone Project:
**"Social Media News Verification Using Machine Learning"**
*(Nithin S · Darshan K H · Harshith Kumar M — Guided by Prof. Renuka Prasad)*

## Overview

VeriCheck is an end-to-end NLP and Machine Learning web application that classifies news headlines, social media posts, and article excerpts as **Genuine** or **Fake**, reports a **confidence score**, flags **low-confidence predictions** for manual fact-checking, and explains **which terms drove the verdict**.

### Key Features
- **Real Labelled Benchmark Datasets**: Combines **FakeNewsNet** (PolitiFact & GossipCop) and the **COVID-19 Fake News Dataset (CONSTRAINT 2021)** — deduplicated with conflicting labels removed.
- **Social-Media NLP Preprocessing**: HTML decoding, URL & `@mention` removal, hashtag text preservation, emoji/symbol normalization, lowercasing, tokenization, and negation-preserving stop-word filtering.
- **TF-IDF Feature Extraction**: Unigram + bigram TF-IDF vectorization (`max_features=30,000`, `sublinear_tf=True`), fit strictly on the training split to prevent data leakage.
- **Four-Classifier Comparison**: Trains, cross-validates (5-fold Stratified CV), and compares:
  1. Logistic Regression
  2. Naive Bayes (`MultinomialNB`)
  3. Support Vector Machine (Calibrated `LinearSVC`)
  4. Random Forest
  Automatically selects the highest F1-score classifier (Fake = positive class).
- **Confidence Scoring & Low-Confidence Warnings**: Flags predictions below the **65%** reliability threshold (or with `< 2` vocabulary matches) and advises manual verification.
- **JWT-Authenticated Flask API**: HS256 Bearer tokens via `PyJWT` protect `/api/verify`, `/api/verify/compare`, `/api/models`, `/api/metrics`, and `/api/auth/me`.
- **Explainable Web Interface**:
  - **Verify News**: Verdict banner, probability split bar, contributing TF-IDF terms, style cues, collapsible preprocessing inspector, **Compare All 4 Models** button, and browser-session-only history.
  - **Model Evaluation**: Live KPIs, full metrics table, Accuracy/Precision/Recall/F1 chart, interactive Confusion Matrix per model, dataset breakdown, per-source generalization, and strongest global indicator terms.
  - **Architecture**: Layered system architecture, limitations, and REST API reference.
- **Privacy by Design**: User-submitted news text is processed purely in memory and never stored server-side.

## Project Structure

```text
news_verification_system/
├── app.py                        # Flask REST API with JWT authentication
├── requirements.txt              # Python dependencies
├── data/
│   ├── raw/                      # Downloaded FakeNewsNet & COVID-19 CSVs
│   └── prepared_news_dataset.csv # Cleaned, deduplicated unified dataset
├── models/
│   ├── best_model.joblib         # Best-performing serialized classifier
│   ├── tfidf_vectorizer.joblib   # Fitted TF-IDF vocabulary & IDF weights
│   ├── all_models.joblib         # All 4 trained classifiers for comparison
│   └── evaluation_metrics.json   # Full metrics, confusion matrices & samples
├── src/
│   ├── config.py                 # Paths, thresholds, JWT & dataset settings
│   ├── download_data.py          # Dataset downloader & cleaner
│   ├── preprocessing.py          # Social-media NLP preprocessing & cues
│   ├── train.py                  # Training, 5-fold CV & evaluation pipeline
│   └── predictor.py              # Thread-safe inference & explanation engine
├── templates/index.html          # Responsive web UI
├── static/css/style.css          # Editorial verification theme
├── static/js/app.js              # JWT session, verification & charts
└── tests/test_app.py             # Unit & API integration tests
```

## Desktop & Mobile App

VeriCheck ships as **both** a **native Windows Desktop App** and an **installable Mobile/Desktop Progressive Web App (PWA)**:

### Windows Desktop App
- Double-click **`VeriCheck App.lnk`** or **`Launch_VeriCheck_Desktop.bat`** inside `news_verification_system/`.
- Opens VeriCheck inside a standalone native window (powered by `pywebview` / WebView2, with automatic Edge/Chrome `--app=` fallback) — no browser tabs or address bar.

### Mobile App (Android & iPhone / iPad)
1. Double-click **`Launch_Phone_Server.bat`** on your PC (binds Flask to `0.0.0.0:5000` on your local Wi-Fi).
2. Open the printed **Phone URL** (e.g., `http://192.168.x.x:5000`) on your phone connected to the same Wi-Fi network.
3. Install it to your home screen:
   - **Android (Chrome/Edge):** Tap **`Install App`** (or menu `⋮` → **Install app**). Supports sharing text directly from WhatsApp, X, or Chrome into VeriCheck!
   - **iPhone / iPad (Safari):** Tap **Share** → **Add to Home Screen**.

## Quick Start (Windows PowerShell)

1. Activate the virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. *(Optional — already run during setup)* Download datasets & retrain models:
   ```powershell
   python src\download_data.py
   python src\train.py
   ```
3. Run the automated test suite:
   ```powershell
   pytest -v
   ```
4. Start the web application:
   ```powershell
   python app.py
   ```
5. Open **http://127.0.0.1:5000** in your browser.
   - Demo JWT account: **`reviewer`** / **`Verify@2026`** (or click **Continue with Guest JWT Session**).

## Disclaimer

This system provides a **preliminary automated assessment** based on linguistic patterns in the submitted text. It does not verify claims against external real-world fact databases and is **not a substitute for independent fact-checking**.

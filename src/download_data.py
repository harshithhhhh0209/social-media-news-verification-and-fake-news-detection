"""Download and prepare real labelled datasets for fake news verification.

Downloads the two benchmark datasets specified in the Capstone Phase-I Report:
1. FakeNewsNet (PolitiFact & GossipCop headlines)
2. COVID-19 Fake News Dataset (CONSTRAINT 2021 social media posts)

Produces a clean, deduplicated, balanced CSV at data/prepared_news_dataset.csv.
"""

from __future__ import annotations

import logging
import sys
import urllib.request
from pathlib import Path

import pandas as pd

# Allow running directly as `python src/download_data.py`
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    COVID_FALLBACK_URLS,
    DATASET_SOURCES,
    MAX_PER_SOURCE_CLASS,
    PREPARED_DATASET_PATH,
    RAW_DATA_DIR,
)
from src.preprocessing import preprocess_text

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _download_file(urls: list[str], destination: Path) -> bool:
    """Download from the first reachable URL in `urls` to `destination`."""
    headers = {"User-Agent": "Mozilla/5.0 (SocialMediaNewsVerification/1.0)"}
    for url in urls:
        try:
            logger.info("Downloading %s ...", url)
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            if len(data) < 500:
                logger.warning("Downloaded file too small (%d bytes), trying next URL.", len(data))
                continue
            destination.write_bytes(data)
            logger.info("Saved %s (%.1f KB)", destination.name, len(data) / 1024)
            return True
        except Exception as exc:
            logger.warning("Failed to download %s: %s", url, exc)
    return False


def download_raw_datasets(force: bool = False) -> dict[str, Path]:
    """Download raw CSV files for FakeNewsNet and COVID-19 Fake News datasets."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    downloaded: dict[str, Path] = {}

    for key, spec in DATASET_SOURCES.items():
        dest = RAW_DATA_DIR / spec["filename"]
        if dest.exists() and not force and dest.stat().st_size > 500:
            logger.info("Using cached %s (%.1f KB)", dest.name, dest.stat().st_size / 1024)
            downloaded[key] = dest
            continue

        candidate_urls = [spec["url"]] + COVID_FALLBACK_URLS.get(key, [])
        if _download_file(candidate_urls, dest):
            downloaded[key] = dest
        else:
            logger.error("Could not download dataset key '%s'.", key)

    return downloaded


def build_prepared_dataset(downloaded: dict[str, Path], random_state: int = 42) -> pd.DataFrame:
    """Merge, clean, deduplicate, and save unified labelled dataset."""
    frames: list[pd.DataFrame] = []

    for key, path in downloaded.items():
        spec = DATASET_SOURCES[key]
        try:
            df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")

        text_col = spec["text_column"]
        if text_col not in df.columns:
            # Handle alternate column naming if a mirror differs slightly
            for fallback_col in ("text", "title", "tweet", "headline", "content"):
                if fallback_col in df.columns:
                    text_col = fallback_col
                    break
            else:
                logger.warning("Skipping %s: text column '%s' not found in %s", key, text_col, list(df.columns))
                continue

        part = pd.DataFrame()
        part["text"] = df[text_col].astype(str).str.strip()

        if "label_column" in spec:
            lbl_col = spec["label_column"]
            if lbl_col not in df.columns:
                logger.warning("Skipping %s: label column '%s' not found in %s", key, lbl_col, list(df.columns))
                continue
            mapped = (
                df[lbl_col]
                .astype(str)
                .str.strip()
                .str.lower()
                .map({"real": 0, "genuine": 0, "true": 0, "0": 0, "fake": 1, "false": 1, "1": 1})
            )
            part["label"] = mapped
        else:
            part["label"] = int(spec["label"])

        part["source"] = spec["source"]
        part = part.dropna(subset=["text", "label"])
        part["label"] = part["label"].astype(int)
        frames.append(part)
        logger.info("Loaded %-36s -> %5d rows", path.name, len(part))

    if not frames:
        raise RuntimeError(
            "No datasets could be loaded. Ensure internet access or place CSV files in data/raw/."
        )

    combined = pd.concat(frames, ignore_index=True)

    # Remove empty, ultra-short, and null-like rows
    combined = combined[combined["text"].str.len() >= 15].copy()
    combined = combined[~combined["text"].str.lower().isin({"nan", "none", "null"})]

    # Preprocess for deduplication & sanity check
    combined["cleaned_text"] = combined["text"].apply(preprocess_text)
    combined = combined[combined["cleaned_text"].str.split().str.len() >= 3].copy()

    # Remove conflicting duplicates (same cleaned text labeled both 0 and 1)
    label_counts = combined.groupby("cleaned_text")["label"].nunique()
    conflicting = set(label_counts[label_counts > 1].index)
    if conflicting:
        logger.info("Removed %d conflicting duplicate texts.", len(conflicting))
        combined = combined[~combined["cleaned_text"].isin(conflicting)].copy()

    # Deduplicate on cleaned text while keeping first occurrence
    before_dedup = len(combined)
    combined = combined.drop_duplicates(subset=["cleaned_text"]).reset_index(drop=True)
    logger.info("Deduplicated dataset: %d -> %d unique rows", before_dedup, len(combined))

    # Balance large sources (e.g. GossipCop) so one domain doesn't dominate
    balanced_parts: list[pd.DataFrame] = []
    for (source, label), group in combined.groupby(["source", "label"]):
        if len(group) > MAX_PER_SOURCE_CLASS:
            group = group.sample(n=MAX_PER_SOURCE_CLASS, random_state=random_state)
            logger.info("Capped %s (label=%d) to %d rows", source, label, MAX_PER_SOURCE_CLASS)
        balanced_parts.append(group)

    prepared = pd.concat(balanced_parts, ignore_index=True)
    prepared = prepared.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    PREPARED_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(PREPARED_DATASET_PATH, index=False, encoding="utf-8")

    logger.info("Saved prepared dataset to %s (%d rows)", PREPARED_DATASET_PATH, len(prepared))
    logger.info("Class distribution: %s", prepared["label"].value_counts().to_dict())
    logger.info("Source breakdown:\n%s", prepared.groupby(["source", "label"]).size().to_string())
    return prepared


def main() -> None:
    downloaded = download_raw_datasets(force="--force" in sys.argv)
    build_prepared_dataset(downloaded)


if __name__ == "__main__":
    main()

"""NLP preprocessing pipeline tailored for noisy social media news text.

Follows the preprocessing steps specified in the Capstone Phase-I Report:
- Lowercasing
- Removing URLs and @mentions
- Stripping hashtag symbols while preserving hashtag text
- Removing emojis, special symbols, and extra spaces
- Tokenizing text
- Removing selected English stop words (keeping negation words that affect truthfulness)
"""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass, asdict

# Built-in curated stop-word list so preprocessing works reliably offline.
# Intentionally preserves negation words ("not", "no", "never", "neither", "nor",
# "without", "false", "fake", "true", "real") because they carry strong signal
# in fake-news verification.
STOP_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "while", "with", "about",
    "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down", "in", "out", "on", "off",
    "over", "under", "again", "further", "then", "once", "here", "there",
    "when", "where", "why", "how", "all", "any", "both", "each", "few",
    "more", "most", "other", "some", "such", "own", "same", "so", "than",
    "too", "very", "s", "t", "can", "will", "just", "should", "now", "d",
    "ll", "m", "o", "re", "ve", "y", "am", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "having", "do", "does",
    "did", "doing", "as", "at", "by", "for", "of", "this", "that", "these",
    "those", "i", "me", "my", "myself", "we", "our", "ours", "ourselves",
    "you", "your", "yours", "yourself", "yourselves", "he", "him", "his",
    "himself", "she", "her", "hers", "herself", "it", "its", "itself",
    "they", "them", "their", "theirs", "themselves", "what", "which", "who",
    "whom", "rt", "amp", "via",
})

# Compiled regex patterns for fast processing
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+|\bt\.co/\S+", re.IGNORECASE)
MENTION_PATTERN = re.compile(r"@[A-Za-z0-9_]+")
HASHTAG_PATTERN = re.compile(r"#([A-Za-z0-9_]+)")
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
NON_ALPHA_PATTERN = re.compile(r"[^a-z0-9\s']")
APOSTROPHE_PATTERN = re.compile(r"(^'|'$|\s'|'\s)")
MULTISPACE_PATTERN = re.compile(r"\s+")
TOKEN_PATTERN = re.compile(r"[a-z]{2,}")

# Heuristic style cues commonly observed in sensationalized misinformation
SENSATIONAL_PHRASES = (
    "breaking", "shocking", "exposed", "bombshell", "secret", "they don't want you",
    "doctors hate", "miracle cure", "100% proven", "share before deleted",
    "forwarded many times", "must read", "wake up", "cover up", "cover-up",
    "banned", "mainstream media", "conspiracy", "hoax", "urgent", "alert",
    "watch before", "government hiding", "big pharma", "confirmed fake",
)


@dataclass
class PreprocessingResult:
    """Result and diagnostic statistics from preprocessing a single text."""

    original_text: str
    cleaned_text: str
    tokens: list[str]
    original_char_count: int
    original_word_count: int
    urls_removed: int
    mentions_removed: int
    hashtags_normalized: int
    stop_words_removed: int
    token_count: int

    def to_dict(self) -> dict:
        return asdict(self)


def preprocess_text(text: str, remove_stopwords: bool = True) -> str:
    """Return cleaned, normalized string suitable for TF-IDF vectorization."""
    return preprocess_with_details(text, remove_stopwords=remove_stopwords).cleaned_text


def preprocess_with_details(text: str, remove_stopwords: bool = True) -> PreprocessingResult:
    """Clean noisy social media text and return step-by-step preprocessing metrics."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    original_text = text.strip()
    original_char_count = len(original_text)
    original_word_count = len(original_text.split()) if original_text else 0

    # Decode HTML entities (e.g., &amp;, &#39;) and strip raw HTML tags
    working = html.unescape(original_text)
    working = HTML_TAG_PATTERN.sub(" ", working)

    # Remove URLs
    urls = URL_PATTERN.findall(working)
    working = URL_PATTERN.sub(" ", working)

    # Remove @mentions
    mentions = MENTION_PATTERN.findall(working)
    working = MENTION_PATTERN.sub(" ", working)

    # Normalize hashtags (keep meaningful word text, drop '#')
    hashtags = HASHTAG_PATTERN.findall(working)
    working = HASHTAG_PATTERN.sub(r" \1 ", working)

    # Normalize Unicode characters and strip emojis / non-ASCII symbols
    working = unicodedata.normalize("NFKD", working)
    working = working.encode("ascii", "ignore").decode("ascii")

    # Convert to lowercase
    working = working.lower()

    # Replace non-alphanumeric characters with spaces
    working = NON_ALPHA_PATTERN.sub(" ", working)
    working = APOSTROPHE_PATTERN.sub(" ", working)
    working = MULTISPACE_PATTERN.sub(" ", working).strip()

    # Expand simple contractions before tokenization
    working = (
        working.replace("n't", " not")
        .replace("'s", "")
        .replace("'re", "")
        .replace("'ve", "")
        .replace("'ll", "")
        .replace("'d", "")
        .replace("'", "")
    )

    # Tokenize into alphabetic words of length >= 2
    raw_tokens = TOKEN_PATTERN.findall(working)

    # Remove stop words
    stop_words_removed = 0
    if remove_stopwords:
        tokens = []
        for tok in raw_tokens:
            if tok in STOP_WORDS:
                stop_words_removed += 1
            else:
                tokens.append(tok)
    else:
        tokens = raw_tokens

    cleaned_text = " ".join(tokens)

    return PreprocessingResult(
        original_text=original_text,
        cleaned_text=cleaned_text,
        tokens=tokens,
        original_char_count=original_char_count,
        original_word_count=original_word_count,
        urls_removed=len(urls),
        mentions_removed=len(mentions),
        hashtags_normalized=len(hashtags),
        stop_words_removed=stop_words_removed,
        token_count=len(tokens),
    )


def extract_text_signals(original_text: str) -> dict:
    """Extract readable linguistic/style cues from the original uncleaned text.

    These cues are shown as supplementary context alongside the ML prediction;
    they do NOT replace the trained TF-IDF + ML classification.
    """
    text = (original_text or "").strip()
    if not text:
        return {
            "caps_ratio": 0.0,
            "exclamation_count": 0,
            "question_count": 0,
            "url_count": 0,
            "mention_count": 0,
            "hashtag_count": 0,
            "sensational_phrases": [],
        }

    letters = [ch for ch in text if ch.isalpha()]
    upper_letters = [ch for ch in letters if ch.isupper()]
    caps_ratio = round(len(upper_letters) / len(letters), 3) if letters else 0.0

    lowered = text.lower()
    matched_phrases = [phrase for phrase in SENSATIONAL_PHRASES if phrase in lowered]

    return {
        "caps_ratio": caps_ratio,
        "exclamation_count": text.count("!"),
        "question_count": text.count("?"),
        "url_count": len(URL_PATTERN.findall(text)),
        "mention_count": len(MENTION_PATTERN.findall(text)),
        "hashtag_count": len(HASHTAG_PATTERN.findall(text)),
        "sensational_phrases": matched_phrases,
    }

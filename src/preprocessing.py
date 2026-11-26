"""
Text preprocessing module for the Fake News Detection project.

Handles all text cleaning and normalization used both during
training and prediction to ensure consistent preprocessing.
"""

import re
import logging

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Download required NLTK data silently at module load
# ---------------------------------------------------------------------------
_NLTK_RESOURCES = [
    "punkt",
    "punkt_tab",
    "stopwords",
    "wordnet",
    "averaged_perceptron_tagger",
]

for _resource in _NLTK_RESOURCES:
    try:
        nltk.download(_resource, quiet=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to download NLTK resource '%s': %s", _resource, exc)

# Pre-initialise reusable objects once
_lemmatizer = WordNetLemmatizer()
_stop_words = set(stopwords.words("english"))

# Pre-compile regex patterns for performance
_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
_NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
_MULTI_SPACE_PATTERN = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def preprocess_text(text: str) -> str:
    """Clean and normalise a single text string.

    Processing steps (in order):
    1. Convert to lowercase.
    2. Remove URLs (http / https / www patterns).
    3. Remove HTML tags.
    4. Remove special characters and numbers (keep only letters and spaces).
    5. Tokenize using ``nltk.word_tokenize``.
    6. Remove English stopwords.
    7. Lemmatize each token with ``WordNetLemmatizer``.
    8. Join tokens back into a single space-separated string.

    Parameters
    ----------
    text : str
        Raw input text.

    Returns
    -------
    str
        Preprocessed text with tokens joined by spaces.
        Returns an empty string when *text* is ``None``, empty,
        or not a string.
    """
    # Guard against non-string / empty input
    if not isinstance(text, str) or not text.strip():
        return ""

    try:
        # 1. Lowercase
        text = text.lower()

        # 2. Remove URLs
        text = _URL_PATTERN.sub("", text)

        # 3. Remove HTML tags
        text = _HTML_TAG_PATTERN.sub("", text)

        # 4. Keep only letters and spaces
        text = _NON_ALPHA_PATTERN.sub(" ", text)

        # Collapse multiple spaces
        text = _MULTI_SPACE_PATTERN.sub(" ", text).strip()

        # 5. Tokenize
        tokens = word_tokenize(text)

        # 6. Remove stopwords
        tokens = [t for t in tokens if t not in _stop_words]

        # 7. Lemmatize
        tokens = [_lemmatizer.lemmatize(t) for t in tokens]

        return " ".join(tokens)

    except Exception as exc:  # noqa: BLE001
        logger.error("Error preprocessing text: %s", exc)
        return ""


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean a DataFrame for model training / evaluation.

    Steps:
    1. Remove duplicate rows.
    2. Drop rows where the ``text`` column is missing or empty.
    3. Apply :func:`preprocess_text` to every value in the ``text`` column.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame that must contain at least a ``text`` column.

    Returns
    -------
    pd.DataFrame
        A *copy* of the input DataFrame after cleaning.  The original
        DataFrame is never modified.

    Raises
    ------
    ValueError
        If *df* does not contain a ``text`` column.
    """
    if "text" not in df.columns:
        raise ValueError(
            "DataFrame must contain a 'text' column. "
            f"Found columns: {list(df.columns)}"
        )

    df = df.copy()

    initial_rows = len(df)

    # 1. Remove duplicates
    df.drop_duplicates(inplace=True)
    after_dedup = len(df)
    logger.info(
        "Removed %d duplicate rows (%d → %d).",
        initial_rows - after_dedup,
        initial_rows,
        after_dedup,
    )

    # 2. Remove rows with missing / empty text
    df["text"] = df["text"].astype(str)
    df = df[df["text"].str.strip().astype(bool)].reset_index(drop=True)
    after_missing = len(df)
    logger.info(
        "Removed %d rows with missing text (%d → %d).",
        after_dedup - after_missing,
        after_dedup,
        after_missing,
    )

    # 3. Apply preprocessing
    logger.info("Applying text preprocessing to %d rows …", len(df))
    df["text"] = df["text"].apply(preprocess_text)

    # Drop any rows that became empty after preprocessing
    df = df[df["text"].str.strip().astype(bool)].reset_index(drop=True)
    logger.info("Cleaned DataFrame contains %d rows.", len(df))

    return df

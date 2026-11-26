"""
Dataset loading and splitting module for the Fake News Detection System.

Supports publicly available labelled datasets placed in ``data/raw/``:
  - Kaggle / ISOT Fake and Real News Dataset (``Fake.csv`` and ``True.csv``)
  - Kaggle Fake News competition format (``train.csv``)
  - LIAR Dataset (``train.tsv``, ``valid.tsv``, ``test.tsv``)

Label convention across the entire project:
  0 = FAKE
  1 = REAL
"""

from __future__ import annotations

import os
import logging
from typing import Tuple, Optional

import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

DATASET_DOWNLOAD_INSTRUCTIONS = """
No real dataset files were found in: {raw_dir}

To train the models on real labelled data, download one of the following
publicly available datasets and place the files in data/raw/:

1. Kaggle Fake and Real News Dataset / ISOT Fake News Dataset:
   - Source: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
     (or ISOT: https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/)
   - Place: data/raw/Fake.csv and data/raw/True.csv

2. LIAR Dataset:
   - Source: https://www.cs.ucsb.edu/~william/data/liar_dataset.zip
   - Extract: data/raw/train.tsv, data/raw/valid.tsv, data/raw/test.tsv

3. Kaggle Fake News Competition Dataset:
   - Source: https://www.kaggle.com/c/fake-news/data
   - Place: data/raw/train.csv (columns: title, text, label where 1=Fake, 0=Real or vice-versa)
""".strip()

# LIAR 6-way labels mapped to binary (0 = FAKE, 1 = REAL)
_LIAR_LABEL_MAP = {
    "pants-fire": 0,
    "false": 0,
    "barely-true": 0,
    "half-true": 1,
    "mostly-true": 1,
    "true": 1,
}

_LIAR_COLUMNS = [
    "id",
    "label_raw",
    "statement",
    "subject",
    "speaker",
    "speaker_job",
    "state_info",
    "party_affiliation",
    "barely_true_counts",
    "false_counts",
    "half_true_counts",
    "mostly_true_counts",
    "pants_on_fire_counts",
    "context",
]


def _load_fake_true_pair(raw_dir: str) -> pd.DataFrame:
    """Load Kaggle / ISOT Fake.csv (label=0) and True.csv (label=1)."""
    fake_path = os.path.join(raw_dir, "Fake.csv")
    true_path = os.path.join(raw_dir, "True.csv")

    if not (os.path.isfile(fake_path) and os.path.isfile(true_path)):
        raise FileNotFoundError(
            f"Expected both 'Fake.csv' and 'True.csv' in {raw_dir}.\n\n"
            + DATASET_DOWNLOAD_INSTRUCTIONS.format(raw_dir=raw_dir)
        )

    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    fake_df["label"] = 0
    true_df["label"] = 1

    combined = pd.concat([fake_df, true_df], ignore_index=True)

    # Combine title + body when both exist to preserve headline signal
    title_col = combined["title"].fillna("") if "title" in combined.columns else ""
    text_col = combined["text"].fillna("") if "text" in combined.columns else ""

    if isinstance(title_col, pd.Series) and isinstance(text_col, pd.Series):
        combined["text"] = (title_col.astype(str) + " " + text_col.astype(str)).str.strip()
    elif isinstance(title_col, pd.Series):
        combined["text"] = title_col.astype(str).str.strip()
    elif isinstance(text_col, pd.Series):
        combined["text"] = text_col.astype(str).str.strip()
    else:
        raise ValueError("Dataset CSVs must contain a 'title' or 'text' column.")

    df = combined[["text", "label"]].copy()
    df = df.dropna(subset=["text", "label"])
    df = df[df["text"].str.strip().astype(bool)]
    df["label"] = df["label"].astype(int)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df


def _load_liar(raw_dir: str) -> pd.DataFrame:
    """Load LIAR dataset TSV files and map labels to binary (0=FAKE, 1=REAL)."""
    tsv_files = [
        os.path.join(raw_dir, fname)
        for fname in ("train.tsv", "valid.tsv", "test.tsv")
        if os.path.isfile(os.path.join(raw_dir, fname))
    ]
    if not tsv_files:
        raise FileNotFoundError(
            f"No LIAR TSV files (train.tsv / valid.tsv / test.tsv) found in {raw_dir}.\n\n"
            + DATASET_DOWNLOAD_INSTRUCTIONS.format(raw_dir=raw_dir)
        )

    frames = []
    for path in tsv_files:
        part = pd.read_csv(path, sep="\t", header=None, names=_LIAR_COLUMNS)
        frames.append(part)

    combined = pd.concat(frames, ignore_index=True)
    combined["label"] = combined["label_raw"].astype(str).str.lower().map(_LIAR_LABEL_MAP)
    combined["text"] = combined["statement"].fillna("").astype(str).str.strip()

    df = combined.dropna(subset=["label", "text"])[["text", "label"]].copy()
    df = df[df["text"].astype(bool)]
    df["label"] = df["label"].astype(int)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df


def _load_kaggle_train_csv(raw_dir: str) -> pd.DataFrame:
    """Load Kaggle competition train.csv (1=unreliable/FAKE, 0=reliable/REAL)."""
    train_path = os.path.join(raw_dir, "train.csv")
    if not os.path.isfile(train_path):
        raise FileNotFoundError(
            f"Expected 'train.csv' in {raw_dir}.\n\n"
            + DATASET_DOWNLOAD_INSTRUCTIONS.format(raw_dir=raw_dir)
        )

    raw_df = pd.read_csv(train_path)
    if "label" not in raw_df.columns:
        raise ValueError("train.csv must contain a 'label' column.")

    title_col = raw_df["title"].fillna("") if "title" in raw_df.columns else ""
    text_col = raw_df["text"].fillna("") if "text" in raw_df.columns else ""

    if isinstance(title_col, pd.Series) and isinstance(text_col, pd.Series):
        raw_df["text"] = (title_col.astype(str) + " " + text_col.astype(str)).str.strip()
    elif isinstance(text_col, pd.Series):
        raw_df["text"] = text_col.astype(str).str.strip()
    else:
        raise ValueError("train.csv must contain 'text' or 'title' column.")

    # Kaggle Fake News competition uses 1=unreliable (FAKE), 0=reliable (REAL)
    # Invert to match project convention (0=FAKE, 1=REAL)
    raw_df = raw_df.dropna(subset=["text", "label"]).copy()
    raw_df["label"] = raw_df["label"].astype(int).apply(lambda v: 0 if v == 1 else 1)

    df = raw_df[["text", "label"]].copy()
    df = df[df["text"].str.strip().astype(bool)]
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df


def detect_available_dataset(raw_dir: str = RAW_DATA_DIR) -> Optional[str]:
    """Detect which dataset format is currently present in ``data/raw/``."""
    if (
        os.path.isfile(os.path.join(raw_dir, "Fake.csv"))
        and os.path.isfile(os.path.join(raw_dir, "True.csv"))
    ):
        return "kaggle"
    if os.path.isfile(os.path.join(raw_dir, "train.tsv")):
        return "liar"
    if os.path.isfile(os.path.join(raw_dir, "train.csv")):
        return "kaggle_csv"
    return None


def load_dataset(dataset_name: str = "auto", raw_dir: str = RAW_DATA_DIR) -> pd.DataFrame:
    """Load a labelled fake news dataset from ``data/raw/``.

    Parameters
    ----------
    dataset_name : str
        One of ``'auto'``, ``'kaggle'``, ``'isot'``, ``'liar'``, ``'kaggle_csv'``.
        When ``'auto'``, automatically picks the first available dataset in ``data/raw/``.
    raw_dir : str
        Directory containing raw dataset files.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``['text', 'label']`` where ``0 = FAKE`` and ``1 = REAL``.

    Raises
    ------
    FileNotFoundError
        If the requested dataset files are missing from ``data/raw/``.
        Never substitutes fabricated data silently.
    """
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    name = (dataset_name or "auto").strip().lower()

    if name == "auto":
        detected = detect_available_dataset(raw_dir)
        if detected is None:
            raise FileNotFoundError(DATASET_DOWNLOAD_INSTRUCTIONS.format(raw_dir=raw_dir))
        name = detected

    if name in ("kaggle", "isot"):
        df = _load_fake_true_pair(raw_dir)
    elif name == "liar":
        df = _load_liar(raw_dir)
    elif name == "kaggle_csv":
        df = _load_kaggle_train_csv(raw_dir)
    else:
        raise ValueError(
            f"Unsupported dataset_name '{dataset_name}'. "
            "Supported options: 'auto', 'kaggle', 'isot', 'liar', 'kaggle_csv'."
        )

    logger.info(
        "Loaded dataset '%s' with %d deduplicated rows (FAKE=%d, REAL=%d).",
        name,
        len(df),
        int((df["label"] == 0).sum()),
        int((df["label"] == 1).sum()),
    )
    return df


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Perform a stratified train/test split after deduplication to prevent data leakage."""
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("DataFrame must contain 'text' and 'label' columns.")

    clean_df = df.dropna(subset=["text", "label"]).drop_duplicates(subset=["text"]).reset_index(drop=True)
    return train_test_split(
        clean_df["text"],
        clean_df["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=clean_df["label"],
    )


def get_dataset_info(raw_dir: str = RAW_DATA_DIR) -> dict:
    """Return metadata about the dataset available in ``data/raw/``.

    Never raises when datasets are absent; instead returns ``available: False``
    alongside clear download instructions so API consumers can surface it cleanly.
    """
    detected = detect_available_dataset(raw_dir)
    if detected is None:
        return {
            "available": False,
            "dataset_name": None,
            "total_samples": 0,
            "fake_count": 0,
            "real_count": 0,
            "raw_directory": raw_dir,
            "supported_datasets": [
                "ISOT / Kaggle Fake and Real News (Fake.csv + True.csv)",
                "LIAR Dataset (train.tsv, valid.tsv, test.tsv)",
                "Kaggle Fake News Competition (train.csv)",
            ],
            "instructions": DATASET_DOWNLOAD_INSTRUCTIONS.format(raw_dir=raw_dir),
        }

    try:
        df = load_dataset(detected, raw_dir=raw_dir)
        fake_count = int((df["label"] == 0).sum())
        real_count = int((df["label"] == 1).sum())
        total = len(df)
        dataset_labels = {
            "kaggle": "Kaggle / ISOT Fake and Real News Dataset",
            "isot": "ISOT Fake News Dataset",
            "liar": "LIAR Benchmark Dataset",
            "kaggle_csv": "Kaggle Fake News Dataset (train.csv)",
        }
        return {
            "available": True,
            "dataset_key": detected,
            "dataset_name": dataset_labels.get(detected, detected),
            "total_samples": total,
            "fake_count": fake_count,
            "real_count": real_count,
            "fake_percentage": round((fake_count / total) * 100, 2) if total else 0.0,
            "real_percentage": round((real_count / total) * 100, 2) if total else 0.0,
            "raw_directory": raw_dir,
        }
    except Exception as exc:
        return {
            "available": False,
            "dataset_name": detected,
            "error": str(exc),
            "raw_directory": raw_dir,
        }


if __name__ == "__main__":
    info = get_dataset_info()
    if info["available"]:
        print("Dataset found:", info)
    else:
        print(info["instructions"])

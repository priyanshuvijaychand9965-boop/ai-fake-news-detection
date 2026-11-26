"""
BERT Fine-Tuning Module for Fake News Detection.

Fine-tunes bert-base-uncased for binary classification (FAKE=0, REAL=1).
Saves the model and tokenizer to models/bert_model/.

WARNING: BERT training is resource-intensive. GPU is recommended but CPU is supported.
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

try:
    from transformers import (
        BertTokenizer,
        BertForSequenceClassification,
        get_linear_schedule_with_warmup,
    )
except ImportError:
    raise ImportError(
        "The 'transformers' library is required. Install it with:\n"
        "  pip install transformers"
    )

from src.preprocessing import preprocess_text

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "bert_model")

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class FakeNewsDataset(Dataset):
    """PyTorch Dataset for fake-news classification with BERT.

    Each item returns:
        input_ids      – (max_len,) tensor of token ids
        attention_mask – (max_len,) tensor of 1/0 masks
        label          – scalar tensor (0 = FAKE, 1 = REAL)
    """

    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer: BertTokenizer,
        max_len: int = 128,
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_device() -> torch.device:
    """Select the best available device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def has_trained_bert() -> bool:
    """Return True if a saved BERT model exists in *models/bert_model/*."""
    config_path = os.path.join(MODEL_DIR, "config.json")
    return os.path.isdir(MODEL_DIR) and os.path.isfile(config_path)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_bert_model(
    df: pd.DataFrame,
    test_size: float = 0.2,
    epochs: int = 3,
    batch_size: int = 16,
    max_len: int = 128,
) -> dict:
    """Fine-tune *bert-base-uncased* on the fake-news dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns ``text`` and ``label`` (0=FAKE, 1=REAL).
    test_size : float
        Fraction of data reserved for evaluation.
    epochs : int
        Number of training epochs.
    batch_size : int
        Batch size for both training and evaluation.
    max_len : int
        Maximum token length for BERT tokenizer.

    Returns
    -------
    dict
        ``{accuracy, precision, recall, f1, classification_report,
          confusion_matrix, training_time, device, epochs, batch_size,
          max_len, model_path}``
    """

    device = _get_device()
    print(f"[BERT] Using device: {device}")
    if device.type == "cpu":
        warnings.warn(
            "Training BERT on CPU will be very slow. "
            "A CUDA-capable GPU is strongly recommended.",
            RuntimeWarning,
            stacklevel=2,
        )

    # ----- Preprocessing -----
    print("[BERT] Preprocessing texts …")
    df = df.copy()
    df["text"] = df["text"].fillna("").apply(preprocess_text)

    texts = df["text"].tolist()
    labels = df["label"].tolist()

    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=test_size, random_state=42, stratify=labels
    )

    print(f"[BERT] Train size: {len(X_train)} | Val size: {len(X_val)}")

    # ----- Tokenizer & datasets -----
    print("[BERT] Loading tokenizer (bert-base-uncased) …")
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    train_dataset = FakeNewsDataset(X_train, y_train, tokenizer, max_len)
    val_dataset = FakeNewsDataset(X_val, y_val, tokenizer, max_len)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # ----- Model -----
    print("[BERT] Loading model (bert-base-uncased) …")
    model = BertForSequenceClassification.from_pretrained(
        "bert-base-uncased",
        num_labels=2,
    )
    model.to(device)

    # ----- Optimizer & scheduler -----
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, eps=1e-8)

    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )

    # ----- Training loop -----
    print(f"[BERT] Starting training for {epochs} epoch(s) …")
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for step, batch in enumerate(train_loader, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels_t = batch["label"].to(device)

            model.zero_grad()

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels_t,
            )
            loss = outputs.loss
            total_loss += loss.item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            if step % 50 == 0 or step == len(train_loader):
                print(
                    f"  Epoch {epoch}/{epochs} | "
                    f"Step {step}/{len(train_loader)} | "
                    f"Loss {loss.item():.4f}"
                )

        avg_loss = total_loss / len(train_loader)
        print(f"  Epoch {epoch} average loss: {avg_loss:.4f}")

    training_time = time.time() - start_time
    print(f"[BERT] Training completed in {training_time:.1f}s")

    # ----- Evaluation -----
    print("[BERT] Evaluating on validation set …")
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels_t = batch["label"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels_t.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average="weighted", zero_division=0)
    recall = recall_score(all_labels, all_preds, average="weighted", zero_division=0)
    f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    report = classification_report(
        all_labels, all_preds, target_names=["FAKE", "REAL"], zero_division=0
    )
    cm = confusion_matrix(all_labels, all_preds).tolist()

    print(f"\n[BERT] Validation accuracy: {accuracy:.4f}")
    print(report)

    # ----- Save model & tokenizer -----
    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    print(f"[BERT] Model and tokenizer saved to {MODEL_DIR}")

    # ----- Persist evaluation metrics & charts -----
    from src.evaluate import evaluate_model, load_evaluation_results, save_evaluation_results, compare_models

    eval_metrics = evaluate_model("BERT", all_labels, all_preds)

    results = {
        "model_name": "BERT (bert-base-uncased)",
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "f1_score": float(f1),
        "classification_report": report,
        "confusion_matrix": cm,
        "training_time": round(training_time, 2),
        "device": str(device),
        "epochs": epochs,
        "batch_size": batch_size,
        "max_len": max_len,
        "model_path": MODEL_DIR,
        "confusion_matrix_path": eval_metrics.get("confusion_matrix_path"),
    }

    all_eval = load_evaluation_results()
    all_eval["bert"] = results
    save_evaluation_results(all_eval)
    compare_models(all_eval)
    return results


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("  BERT Fine-Tuning for Fake News Detection")
    print("=" * 70)

    device = _get_device()

    # Resource warnings
    if device.type == "cpu":
        print(
            "\n⚠️  WARNING: No GPU detected. Training will run on CPU.\n"
            "   This will be VERY slow (potentially hours).\n"
            "   Consider using a machine with a CUDA-capable GPU.\n"
        )
    else:
        print(f"\n✅ GPU detected: {device}")
        if device.type == "cuda":
            print(f"   Device name : {torch.cuda.get_device_name(0)}")
            props = torch.cuda.get_device_properties(0)
            mem = getattr(props, "total_memory", getattr(props, "total_mem", 0)) / (1024 ** 3)
            print(f"   Memory      : {mem:.1f} GB")
        print()

    print("[BERT] Loading dataset …")
    from src.dataset_loader import load_dataset as load_news_dataset

    df = load_news_dataset("auto")
    print(f"[BERT] Dataset loaded: {len(df)} rows")

    results = train_bert_model(df, test_size=0.2, epochs=3, batch_size=16, max_len=128)

    print("\n" + "=" * 70)
    print("  Training Results")
    print("=" * 70)
    print(f"  Accuracy  : {results['accuracy']:.4f}")
    print(f"  Precision : {results['precision']:.4f}")
    print(f"  Recall    : {results['recall']:.4f}")
    print(f"  F1 Score  : {results['f1']:.4f}")
    print(f"  Time      : {results['training_time']}s")
    print(f"  Device    : {results['device']}")
    print(f"  Saved to  : {results['model_path']}")
    print("=" * 70)

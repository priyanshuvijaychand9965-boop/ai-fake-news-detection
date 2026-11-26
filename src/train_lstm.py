"""
LSTM model training module for fake news detection.
Trains a Long Short-Term Memory neural network using TensorFlow/Keras.
Saves the trained model to models/lstm_model.keras and tokenizer to models/lstm_tokenizer.pkl.
"""

import os
import pickle
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SpatialDropout1D, LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

NUM_WORDS = 50_000
MAX_LEN = 300
EMBEDDING_DIM = 128
LSTM_UNITS = 100


def _limit_gpu_memory():
    """Limit TensorFlow GPU memory growth to avoid OOM errors."""
    try:
        gpus = tf.config.list_physical_devices("GPU")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        if gpus:
            logger.info("GPU memory growth enabled for %d GPU(s).", len(gpus))
    except RuntimeError as e:
        logger.warning("Could not configure GPU memory growth: %s", e)


def _build_model() -> Sequential:
    """Build and compile the LSTM model."""
    model = Sequential(
        [
            Embedding(input_dim=NUM_WORDS, output_dim=EMBEDDING_DIM, input_length=MAX_LEN),
            SpatialDropout1D(0.2),
            LSTM(LSTM_UNITS, dropout=0.2, recurrent_dropout=0.2),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.summary(print_fn=logger.info)
    return model


def train_lstm_model(
    df: pd.DataFrame,
    test_size: float = 0.2,
    epochs: int = 5,
    batch_size: int = 64,
) -> dict:
    """
    Train an LSTM model for fake news classification.

    Args:
        df: DataFrame with 'text' and 'label' columns (0=FAKE, 1=REAL).
        test_size: Fraction of data reserved for testing.
        epochs: Number of training epochs.
        batch_size: Training batch size.

    Returns:
        dict with accuracy, precision, recall, f1, classification_report,
        confusion_matrix, and history.
    """
    _limit_gpu_memory()

    # ------------------------------------------------------------------
    # 1. Validate input
    # ------------------------------------------------------------------
    required_cols = {"text", "label"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"DataFrame must contain columns: {required_cols}")

    logger.info("Dataset size: %d samples", len(df))

    # ------------------------------------------------------------------
    # 2. Split data
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"].astype(str).values,
        df["label"].values,
        test_size=test_size,
        random_state=42,
        stratify=df["label"].values,
    )
    logger.info("Train: %d | Test: %d", len(X_train), len(X_test))

    # ------------------------------------------------------------------
    # 3. Tokenize
    # ------------------------------------------------------------------
    tokenizer = Tokenizer(num_words=NUM_WORDS)
    tokenizer.fit_on_texts(X_train)

    X_train_seq = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=MAX_LEN)
    X_test_seq = pad_sequences(tokenizer.texts_to_sequences(X_test), maxlen=MAX_LEN)

    logger.info("Vocabulary size: %d (capped at %d)", len(tokenizer.word_index), NUM_WORDS)

    # ------------------------------------------------------------------
    # 4. Build model
    # ------------------------------------------------------------------
    model = _build_model()

    # ------------------------------------------------------------------
    # 5. Train
    # ------------------------------------------------------------------
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, verbose=1),
    ]

    try:
        history = model.fit(
            X_train_seq,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.1,
            callbacks=callbacks,
            verbose=1,
        )
    except (tf.errors.ResourceExhaustedError, MemoryError) as e:
        logger.error("Memory error during training: %s", e)
        logger.info("Retrying with halved batch size (%d)…", batch_size // 2)
        tf.keras.backend.clear_session()
        model = _build_model()
        history = model.fit(
            X_train_seq,
            y_train,
            epochs=epochs,
            batch_size=max(batch_size // 2, 1),
            validation_split=0.1,
            callbacks=callbacks,
            verbose=1,
        )

    # ------------------------------------------------------------------
    # 6. Evaluate
    # ------------------------------------------------------------------
    y_probs = model.predict(X_test_seq, batch_size=batch_size)
    y_pred = (y_probs > 0.5).astype(int).ravel()

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    report = classification_report(y_test, y_pred, target_names=["FAKE", "REAL"])
    cm = confusion_matrix(y_test, y_pred)

    logger.info("\n%s", report)
    logger.info("Accuracy: %.4f | F1: %.4f", accuracy, f1)

    # ------------------------------------------------------------------
    # 7. Save model & tokenizer
    # ------------------------------------------------------------------
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODELS_DIR / "lstm_model.keras"
    tokenizer_path = MODELS_DIR / "lstm_tokenizer.pkl"

    model.save(str(model_path))
    logger.info("Model saved to %s", model_path)

    with open(tokenizer_path, "wb") as f:
        pickle.dump(tokenizer, f)
    logger.info("Tokenizer saved to %s", tokenizer_path)

    # ------------------------------------------------------------------
    # 8. Persist evaluation metrics & charts
    # ------------------------------------------------------------------
    from src.evaluate import evaluate_model, load_evaluation_results, save_evaluation_results, compare_models

    eval_metrics = evaluate_model("LSTM", y_test, y_pred, y_proba=y_probs.ravel())

    results = {
        "model_name": "LSTM",
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "f1_score": float(f1),
        "roc_auc": eval_metrics.get("roc_auc"),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "epochs_completed": len(history.history["loss"]),
        "model_path": str(model_path),
        "tokenizer_path": str(tokenizer_path),
        "confusion_matrix_path": eval_metrics.get("confusion_matrix_path"),
        "roc_curve_path": eval_metrics.get("roc_curve_path"),
    }

    all_eval = load_evaluation_results()
    all_eval["lstm"] = results
    save_evaluation_results(all_eval)
    compare_models(all_eval)
    return results


# ======================================================================
# CLI entry point
# ======================================================================
if __name__ == "__main__":
    from src.dataset_loader import load_dataset
    from src.preprocessing import clean_dataframe

    logger.info("Loading dataset…")
    df = load_dataset()

    logger.info("Cleaning and preprocessing text…")
    df = clean_dataframe(df)

    logger.info("Training LSTM model…")
    results = train_lstm_model(df)

    print("\n" + "=" * 60)
    print("LSTM Training Complete")
    print("=" * 60)
    print(f"  Accuracy:  {results['accuracy']:.4f}")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  Recall:    {results['recall']:.4f}")
    print(f"  F1 Score:  {results['f1_score']:.4f}")
    print(f"  Epochs:    {results['epochs_completed']}")
    print("=" * 60)

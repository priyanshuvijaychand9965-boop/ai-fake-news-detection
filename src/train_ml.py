"""
Train traditional ML models (Logistic Regression, Naive Bayes) for fake news detection.
"""

import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")


def train_ml_models(df: pd.DataFrame, test_size: float = 0.2) -> dict:
    """
    Train Logistic Regression and Multinomial Naive Bayes on TF-IDF features.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns ['text', 'label'].
        Labels: 0 = FAKE, 1 = REAL.
    test_size : float
        Fraction of data reserved for the test set.

    Returns
    -------
    dict
        Results for each model including metrics, training time, and file paths.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)

    # --- Stratified train / test split ---
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=test_size,
        random_state=42,
        stratify=df["label"],
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Test samples:     {len(X_test)}")
    print(f"Label distribution (train): {dict(y_train.value_counts())}")
    print(f"Label distribution (test):  {dict(y_test.value_counts())}")

    # --- TF-IDF vectorisation ---
    print("\nFitting TF-IDF vectorizer (max_features=50000, ngram_range=(1,2)) ...")
    tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1, 2))
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    tfidf_path = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
    joblib.dump(tfidf, tfidf_path)
    print(f"TF-IDF vectorizer saved to {tfidf_path}")

    # --- Define models to train ---
    models = {
        "logistic_regression": {
            "model": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
            "save_path": os.path.join(MODELS_DIR, "logistic_regression_model.pkl"),
        },
        "naive_bayes": {
            "model": MultinomialNB(alpha=1.0),
            "save_path": os.path.join(MODELS_DIR, "naive_bayes_model.pkl"),
        },
    }

    results: dict = {}

    for name, cfg in models.items():
        print(f"\n{'='*60}")
        print(f"Training {name} ...")
        print(f"{'='*60}")

        model = cfg["model"]
        start = time.time()
        model.fit(X_train_tfidf, y_train)
        train_time = time.time() - start

        y_pred = model.predict(X_test_tfidf)
        y_proba = model.predict_proba(X_test_tfidf)[:, 1] if hasattr(model, "predict_proba") else None

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        cm = confusion_matrix(y_test, y_pred).tolist()
        report = classification_report(y_test, y_pred, target_names=["FAKE", "REAL"])

        print(f"\n{report}")
        print(f"Training time: {train_time:.2f}s")

        # Save model
        joblib.dump(model, cfg["save_path"])
        print(f"Model saved to {cfg['save_path']}")

        # Generate evaluation charts and standardized metrics via evaluate module
        from src.evaluate import evaluate_model

        display_name = "Logistic Regression" if name == "logistic_regression" else "Multinomial Naive Bayes"
        eval_metrics = evaluate_model(display_name, y_test, y_pred, y_proba=y_proba)

        results[name] = {
            "model_name": display_name,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "f1_score": f1,
            "roc_auc": eval_metrics.get("roc_auc"),
            "confusion_matrix": cm,
            "classification_report": report,
            "training_time": round(train_time, 2),
            "model_path": cfg["save_path"],
            "confusion_matrix_path": eval_metrics.get("confusion_matrix_path"),
            "roc_curve_path": eval_metrics.get("roc_curve_path"),
        }

    # Persist evaluation results & comparison chart
    from src.evaluate import load_evaluation_results, save_evaluation_results, compare_models

    all_eval = load_evaluation_results()
    for key in ("logistic_regression", "naive_bayes"):
        all_eval[key] = results[key]
    save_evaluation_results(all_eval)
    compare_models(all_eval)

    # Attach vectorizer info to results
    results["tfidf_vectorizer"] = {
        "path": tfidf_path,
        "max_features": 50000,
        "ngram_range": (1, 2),
        "vocabulary_size": len(tfidf.vocabulary_),
    }

    print("\n✅ All ML models trained and saved successfully.")
    return results


if __name__ == "__main__":
    from src.dataset_loader import load_dataset
    from src.preprocessing import clean_dataframe

    # Load dataset
    print("Loading dataset ...")
    df = load_dataset()
    print(f"Dataset shape: {df.shape}")

    # Clean & preprocess text (removes duplicates and empty rows consistently)
    print("Preprocessing and cleaning dataset ...")
    df = clean_dataframe(df)
    print(f"Cleaned dataset shape: {df.shape}")

    # Train and evaluate
    results = train_ml_models(df)

    # Print summary
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    for model_name in ("logistic_regression", "naive_bayes"):
        r = results[model_name]
        print(f"\n{model_name}:")
        print(f"  Accuracy:  {r['accuracy']:.4f}")
        print(f"  Precision: {r['precision']:.4f}")
        print(f"  Recall:    {r['recall']:.4f}")
        print(f"  F1 Score:  {r['f1_score']:.4f}")
        print(f"  Time:      {r['training_time']:.2f}s")

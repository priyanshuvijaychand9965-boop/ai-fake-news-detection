"""
evaluate.py - Model evaluation and report generation for Fake News Detection.

Exposes:
    evaluate_model(model_name, y_true, y_pred, y_proba=None) -> dict
    compare_models(results_dict) -> None
    save_evaluation_results(results) -> None
    load_evaluation_results() -> dict
    generate_all_charts(results) -> list
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CHARTS_DIR = os.path.join(PROJECT_ROOT, "reports", "charts")
EVAL_DIR = os.path.join(PROJECT_ROOT, "reports", "evaluation")
RESULTS_PATH = os.path.join(EVAL_DIR, "results.json")

# ---------------------------------------------------------------------------
# Style helpers
# ---------------------------------------------------------------------------
_DARK_BG = "#1e1e2f"
_CARD_BG = "#2a2a3d"
_TEXT_COLOR = "#e0e0e0"
_ACCENT_COLORS = ["#00bcd4", "#ff6f61", "#ffc107", "#66bb6a", "#ab47bc"]


def _apply_dark_style():
    """Apply a professional dark-background style to the current figure/axes."""
    plt.rcParams.update(
        {
            "figure.facecolor": _DARK_BG,
            "axes.facecolor": _CARD_BG,
            "axes.edgecolor": _TEXT_COLOR,
            "axes.labelcolor": _TEXT_COLOR,
            "text.color": _TEXT_COLOR,
            "xtick.color": _TEXT_COLOR,
            "ytick.color": _TEXT_COLOR,
            "legend.facecolor": _CARD_BG,
            "legend.edgecolor": _TEXT_COLOR,
            "font.size": 12,
        }
    )


def _ensure_dirs():
    """Create output directories if they don't exist."""
    os.makedirs(CHARTS_DIR, exist_ok=True)
    os.makedirs(EVAL_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. evaluate_model
# ---------------------------------------------------------------------------
def evaluate_model(model_name: str, y_true, y_pred, y_proba=None) -> dict:
    """Evaluate a single model and generate its confusion-matrix chart.

    Parameters
    ----------
    model_name : str
        Human-readable model name (e.g. "Logistic Regression").
    y_true : array-like
        Ground-truth labels (0 = FAKE, 1 = REAL).
    y_pred : array-like
        Predicted labels.
    y_proba : array-like or None
        Predicted probabilities for the positive class (used for ROC-AUC).

    Returns
    -------
    dict  with keys: model_name, accuracy, precision, recall, f1,
          confusion_matrix (as list), classification_report (str),
          roc_auc (float or None), confusion_matrix_path.
    """
    _ensure_dirs()
    _apply_dark_style()

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, target_names=["FAKE", "REAL"], zero_division=0
    )

    roc_auc_val = None
    if y_proba is not None:
        y_proba = np.asarray(y_proba)
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc_val = float(auc(fpr, tpr))

    # ---- Confusion matrix chart ----
    safe_name = model_name.lower().replace(" ", "_")
    cm_path = os.path.join(CHARTS_DIR, f"{safe_name}_confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["FAKE", "REAL"],
        yticklabels=["FAKE", "REAL"],
        linewidths=0.8,
        linecolor=_DARK_BG,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"{model_name} — Confusion Matrix", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(cm_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    # ---- Optional ROC curve chart ----
    roc_path = None
    if y_proba is not None:
        roc_path = os.path.join(CHARTS_DIR, f"{safe_name}_roc_curve.png")
        fig, ax = plt.subplots(figsize=(7, 5.5))
        ax.plot(fpr, tpr, color=_ACCENT_COLORS[0], linewidth=2,
                label=f"AUC = {roc_auc_val:.4f}")
        ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"{model_name} — ROC Curve", fontsize=14, fontweight="bold")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(roc_path, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)

    result = {
        "model_name": model_name,
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "roc_auc": roc_auc_val,
        "confusion_matrix_path": cm_path,
    }
    if roc_path:
        result["roc_curve_path"] = roc_path

    print(f"[evaluate] {model_name}  —  Acc: {acc:.4f} | P: {prec:.4f} | "
          f"R: {rec:.4f} | F1: {f1:.4f}"
          + (f" | AUC: {roc_auc_val:.4f}" if roc_auc_val is not None else ""))
    return result


# ---------------------------------------------------------------------------
# 2. compare_models
# ---------------------------------------------------------------------------
def compare_models(results_dict: dict) -> None:
    """Create a grouped bar chart comparing all models and save it.

    Parameters
    ----------
    results_dict : dict
        Mapping of model_name -> metrics dict (as returned by evaluate_model).
    """
    _ensure_dirs()
    _apply_dark_style()

    model_names = list(results_dict.keys())
    metrics = ["accuracy", "precision", "recall", "f1"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]

    x = np.arange(len(model_names))
    width = 0.18
    offsets = np.arange(len(metrics)) - (len(metrics) - 1) / 2

    fig, ax = plt.subplots(figsize=(max(10, len(model_names) * 2.5), 6))

    for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
        if metric == "f1":
            values = [results_dict[m].get("f1", results_dict[m].get("f1_score", 0)) for m in model_names]
        else:
            values = [results_dict[m].get(metric, 0) for m in model_names]
        bars = ax.bar(
            x + offsets[i] * width,
            values,
            width,
            label=label,
            color=_ACCENT_COLORS[i % len(_ACCENT_COLORS)],
            edgecolor=_DARK_BG,
            linewidth=0.6,
        )
        # Value labels on each bar
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.008,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=_TEXT_COLOR,
            )

    ax.set_ylabel("Score")
    ax.set_title("Model Comparison", fontsize=16, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15, ha="right")
    ax.set_ylim(0, 1.12)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    chart_path = os.path.join(CHARTS_DIR, "model_comparison.png")
    fig.tight_layout()
    fig.savefig(chart_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[evaluate] Model comparison chart saved → {chart_path}")


# ---------------------------------------------------------------------------
# 3. save_evaluation_results
# ---------------------------------------------------------------------------
def save_evaluation_results(results: dict) -> None:
    """Persist evaluation results to reports/evaluation/results.json.

    Parameters
    ----------
    results : dict
        Typically ``{model_name: metrics_dict, ...}``.
    """
    _ensure_dirs()

    # Strip non-serialisable fields (like numpy arrays) just in case
    def _sanitise(obj):
        if isinstance(obj, dict):
            return {k: _sanitise(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_sanitise(i) for i in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(_sanitise(results), f, indent=2, ensure_ascii=False)

    print(f"[evaluate] Results saved → {RESULTS_PATH}")


# ---------------------------------------------------------------------------
# 4. load_evaluation_results
# ---------------------------------------------------------------------------
def load_evaluation_results() -> dict:
    """Load previously saved evaluation results.

    Returns
    -------
    dict  (empty dict if the file does not exist).
    """
    if not os.path.exists(RESULTS_PATH):
        print(f"[evaluate] No results file found at {RESULTS_PATH}")
        return {}
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"[evaluate] Results loaded ← {RESULTS_PATH}")
    return data


# ---------------------------------------------------------------------------
# 5. generate_all_charts
# ---------------------------------------------------------------------------
def generate_all_charts(results: dict) -> list:
    """(Re)generate every chart from a results dict.

    Parameters
    ----------
    results : dict
        ``{model_name: metrics_dict, ...}`` — each metrics_dict must contain
        at least accuracy, precision, recall, f1 and confusion_matrix.

    Returns
    -------
    list[str]  Absolute file paths of all charts created.
    """
    _ensure_dirs()
    _apply_dark_style()

    paths: list[str] = []

    for model_name, metrics in results.items():
        cm = np.asarray(metrics["confusion_matrix"])
        safe_name = model_name.lower().replace(" ", "_")

        # ---- Confusion matrix ----
        cm_path = os.path.join(CHARTS_DIR, f"{safe_name}_confusion_matrix.png")
        fig, ax = plt.subplots(figsize=(7, 5.5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="cyan",
            xticklabels=["FAKE", "REAL"],
            yticklabels=["FAKE", "REAL"],
            linewidths=0.8,
            linecolor=_DARK_BG,
            cbar_kws={"shrink": 0.8},
            ax=ax,
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(f"{model_name} — Confusion Matrix", fontsize=14, fontweight="bold")
        fig.tight_layout()
        fig.savefig(cm_path, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        paths.append(cm_path)

        # ---- Per-model metrics donut ----
        donut_path = os.path.join(CHARTS_DIR, f"{safe_name}_metrics_donut.png")
        metric_names = ["Accuracy", "Precision", "Recall", "F1"]
        metric_vals = [
            metrics.get("accuracy", 0),
            metrics.get("precision", 0),
            metrics.get("recall", 0),
            metrics.get("f1", metrics.get("f1_score", 0)),
        ]
        fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
        for ax, name, val, color in zip(axes, metric_names, metric_vals, _ACCENT_COLORS):
            ax.pie(
                [val, 1 - val],
                colors=[color, "#3a3a50"],
                startangle=90,
                wedgeprops={"width": 0.35, "edgecolor": _DARK_BG},
            )
            ax.text(0, 0, f"{val:.1%}", ha="center", va="center",
                    fontsize=14, fontweight="bold", color=_TEXT_COLOR)
            ax.set_title(name, fontsize=11, color=_TEXT_COLOR)
        fig.suptitle(f"{model_name} — Metrics Overview", fontsize=14,
                     fontweight="bold", color=_TEXT_COLOR)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(donut_path, dpi=150, facecolor=_DARK_BG)
        plt.close(fig)
        paths.append(donut_path)

    # ---- Comparison bar chart ----
    if len(results) > 1:
        compare_models(results)
        paths.append(os.path.join(CHARTS_DIR, "model_comparison.png"))

    print(f"[evaluate] Generated {len(paths)} chart(s).")
    return paths


# ---------------------------------------------------------------------------
# CLI entry-point for quick standalone testing
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Synthetic demo data
    np.random.seed(42)
    n = 200
    y_true_demo = np.random.randint(0, 2, n)

    demo_results = {}
    for name in ["Logistic Regression", "Naive Bayes", "LSTM"]:
        noise = np.random.rand(n) * 0.15
        y_pred_demo = (np.random.rand(n) > 0.3).astype(int)
        y_proba_demo = np.clip(y_pred_demo + noise - 0.07, 0, 1)
        res = evaluate_model(name, y_true_demo, y_pred_demo, y_proba_demo)
        demo_results[name] = res

    compare_models(demo_results)
    save_evaluation_results(demo_results)
    loaded = load_evaluation_results()
    chart_files = generate_all_charts(loaded)
    print("Chart files:", chart_files)

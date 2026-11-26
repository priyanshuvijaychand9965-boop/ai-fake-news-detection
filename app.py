"""
Fake News Detection - Main Flask Application
"""

import os
import sys
import json
import platform
import traceback

from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS

from src.predict import ModelPredictor
from src.evaluate import load_evaluation_results
from src.dataset_loader import get_dataset_info

# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

app = Flask(__name__)
CORS(app)

# ---------------------------------------------------------------------------
# Startup: initialise the shared predictor
# ---------------------------------------------------------------------------

predictor: ModelPredictor | None = None

try:
    predictor = ModelPredictor()
    print("[✓] ModelPredictor initialised successfully.")
except Exception as exc:
    print(f"[✗] Failed to initialise ModelPredictor: {exc}")
    traceback.print_exc()

# ---------------------------------------------------------------------------
# Page routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Render the landing / home page."""
    return render_template("index.html")


@app.route("/dashboard")
def dashboard():
    """Render the evaluation dashboard page."""
    return render_template("dashboard.html")


@app.route("/results")
def results():
    """Render the results page."""
    return render_template("results.html")

# ---------------------------------------------------------------------------
# JSON API routes
# ---------------------------------------------------------------------------

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    Accept a JSON body with `text` (required) and `model` (optional),
    return the prediction result.
    """
    if predictor is None:
        return jsonify({
            "error": "Model predictor is not available. "
                     "Please ensure the models are trained and saved."
        }), 503

    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Invalid or missing JSON body."}), 400

    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "The 'text' field is required and cannot be empty."}), 400

    model_name = data.get("model", "logistic_regression")

    try:
        result = predictor.predict_news(text, model_name)
        return jsonify(result), 200
    except FileNotFoundError as exc:
        return jsonify({
            "error": f"Model '{model_name}' not found. "
                     f"Please train it first. Details: {exc}"
        }), 404
    except ValueError as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500


@app.route("/api/models", methods=["GET"])
def api_models():
    """Return metadata and readiness status of supported ML/DL models."""
    models_dir = os.path.join(os.path.dirname(__file__), "models")

    model_specs = [
        {
            "name": "logistic_regression",
            "display_name": "Logistic Regression (TF-IDF)",
            "type": "Machine Learning",
            "path": "logistic_regression_model.pkl",
        },
        {
            "name": "naive_bayes",
            "display_name": "Multinomial Naive Bayes (TF-IDF)",
            "type": "Machine Learning",
            "path": "naive_bayes_model.pkl",
        },
        {
            "name": "lstm",
            "display_name": "LSTM Neural Network",
            "type": "Deep Learning",
            "path": "lstm_model.keras",
        },
        {
            "name": "bert",
            "display_name": "BERT (bert-base-uncased)",
            "type": "Deep Learning (Transformer)",
            "path": "bert_model",
        },
    ]

    available_models = []
    for spec in model_specs:
        full_path = os.path.join(models_dir, spec["path"])
        exists_on_disk = os.path.exists(full_path)
        loaded = bool(predictor and predictor.loaded_models.get(spec["name"], False))
        # Auto-reload if model was trained after server startup
        if exists_on_disk and not loaded and predictor is not None:
            if spec["name"] in ("logistic_regression", "naive_bayes"):
                predictor.load_ml_models()
            elif spec["name"] == "lstm":
                predictor.load_lstm_model()
            elif spec["name"] == "bert":
                predictor.load_bert_model()
            loaded = bool(predictor.loaded_models.get(spec["name"], False))

        available_models.append({
            "name": spec["name"],
            "display_name": spec["display_name"],
            "type": spec["type"],
            "path": spec["path"],
            "ready": exists_on_disk and loaded,
        })

    return jsonify({"models": available_models}), 200


@app.route("/api/system-info", methods=["GET"])
def api_system_info():
    """Return runtime environment and framework information."""
    charts_dir = os.path.join(os.path.dirname(__file__), "reports", "charts")
    chart_files = []
    if os.path.isdir(charts_dir):
        chart_files = sorted(
            f for f in os.listdir(charts_dir) if f.lower().endswith((".png", ".jpg", ".svg"))
        )

    return jsonify({
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "loaded_models": predictor.get_available_models() if predictor else [],
        "charts": chart_files,
        "frameworks": ["Flask", "Scikit-learn", "NLTK", "TensorFlow/Keras", "PyTorch", "Transformers"],
    }), 200


@app.route("/reports/charts/<path:filename>")
def serve_chart(filename):
    """Serve generated evaluation chart images."""
    charts_dir = os.path.join(os.path.dirname(__file__), "reports", "charts")
    return send_from_directory(charts_dir, filename)


@app.route("/api/evaluation", methods=["GET"])
def api_evaluation():
    """Return saved evaluation / comparison results."""
    try:
        results = load_evaluation_results()
        return jsonify(results), 200
    except FileNotFoundError:
        return jsonify({
            "error": "Evaluation results not found. "
                     "Please run model evaluation first."
        }), 404
    except json.JSONDecodeError:
        return jsonify({
            "error": "Evaluation results file is corrupted."
        }), 500
    except Exception as exc:
        return jsonify({"error": f"Failed to load evaluation results: {exc}"}), 500


@app.route("/api/dataset-info", methods=["GET"])
def api_dataset_info():
    """Return metadata about the loaded dataset."""
    try:
        info = get_dataset_info()
        return jsonify(info), 200
    except Exception as exc:
        return jsonify({"error": f"Failed to retrieve dataset info: {exc}"}), 500

# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------

@app.errorhandler(404)
def not_found(error):
    """Handle 404 – page / resource not found."""
    if request.path.startswith("/api/"):
        return jsonify({"error": "The requested API endpoint was not found."}), 404
    return render_template("index.html"), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 – unexpected server error."""
    if request.path.startswith("/api/"):
        return jsonify({
            "error": "An internal server error occurred. Please try again later."
        }), 500
    return render_template("index.html"), 500

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

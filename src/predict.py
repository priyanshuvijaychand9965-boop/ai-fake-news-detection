"""
Prediction module for fake news detection.

Provides ModelPredictor class that loads trained models and generates
predictions with confidence scores.
"""

import os
import pickle
import numpy as np
import joblib

from src.preprocessing import preprocess_text

# Paths
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

TFIDF_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
LR_PATH = os.path.join(MODELS_DIR, "logistic_regression_model.pkl")
NB_PATH = os.path.join(MODELS_DIR, "naive_bayes_model.pkl")
LSTM_MODEL_PATH = os.path.join(MODELS_DIR, "lstm_model.keras")
LSTM_TOKENIZER_PATH = os.path.join(MODELS_DIR, "lstm_tokenizer.pkl")
BERT_MODEL_DIR = os.path.join(MODELS_DIR, "bert_model")

LABEL_MAP = {0: "FAKE", 1: "REAL"}


class ModelPredictor:
    """Loads trained models and produces predictions on news text."""

    def __init__(self):
        self.loaded_models: dict = {}
        self._tfidf = None
        self._lr = None
        self._nb = None
        self._lstm_model = None
        self._lstm_tokenizer = None
        self._bert_model = None
        self._bert_tokenizer = None

        # Attempt to load every model family that is available on disk.
        self.load_ml_models()
        self.load_lstm_model()
        self.load_bert_model()

    # ------------------------------------------------------------------
    # Loaders
    # ------------------------------------------------------------------

    def load_ml_models(self):
        """Load TF-IDF vectorizer, Logistic Regression, and Naive Bayes."""
        try:
            if os.path.exists(TFIDF_PATH):
                self._tfidf = joblib.load(TFIDF_PATH)
            else:
                print(f"[ModelPredictor] TF-IDF vectorizer not found at {TFIDF_PATH}")
                return

            if os.path.exists(LR_PATH):
                self._lr = joblib.load(LR_PATH)
                self.loaded_models["logistic_regression"] = True
                print("[ModelPredictor] Logistic Regression model loaded.")
            else:
                print(f"[ModelPredictor] Logistic Regression model not found at {LR_PATH}")

            if os.path.exists(NB_PATH):
                self._nb = joblib.load(NB_PATH)
                self.loaded_models["naive_bayes"] = True
                print("[ModelPredictor] Naive Bayes model loaded.")
            else:
                print(f"[ModelPredictor] Naive Bayes model not found at {NB_PATH}")

        except Exception as e:
            print(f"[ModelPredictor] Error loading ML models: {e}")

    def load_lstm_model(self):
        """Load the Keras LSTM model and its tokenizer."""
        try:
            if os.path.exists(LSTM_MODEL_PATH) and os.path.exists(LSTM_TOKENIZER_PATH):
                from tensorflow.keras.models import load_model  # type: ignore

                self._lstm_model = load_model(LSTM_MODEL_PATH)
                with open(LSTM_TOKENIZER_PATH, "rb") as f:
                    self._lstm_tokenizer = pickle.load(f)
                self.loaded_models["lstm"] = True
                print("[ModelPredictor] LSTM model loaded.")
            else:
                if not os.path.exists(LSTM_MODEL_PATH):
                    print(f"[ModelPredictor] LSTM model not found at {LSTM_MODEL_PATH}")
                if not os.path.exists(LSTM_TOKENIZER_PATH):
                    print(f"[ModelPredictor] LSTM tokenizer not found at {LSTM_TOKENIZER_PATH}")
        except Exception as e:
            print(f"[ModelPredictor] Error loading LSTM model: {e}")

    def load_bert_model(self):
        """Load the fine-tuned BERT model and tokenizer."""
        try:
            if os.path.exists(BERT_MODEL_DIR):
                from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

                self._bert_tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_DIR)
                self._bert_model = AutoModelForSequenceClassification.from_pretrained(BERT_MODEL_DIR)
                self._bert_model.eval()
                self.loaded_models["bert"] = True
                print("[ModelPredictor] BERT model loaded.")
            else:
                print(f"[ModelPredictor] BERT model directory not found at {BERT_MODEL_DIR}")
        except Exception as e:
            print(f"[ModelPredictor] Error loading BERT model: {e}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_available_models(self) -> list:
        """Return a list of model name strings that were loaded successfully."""
        return [name for name, available in self.loaded_models.items() if available]

    def predict_news(self, text: str, model_name: str = "logistic_regression") -> dict:
        """
        Predict whether *text* is REAL or FAKE news.

        Parameters
        ----------
        text : str
            Raw news article text.
        model_name : str
            One of the available model names (``logistic_regression``,
            ``naive_bayes``, ``lstm``, ``bert``).

        Returns
        -------
        dict
            Keys: prediction, confidence, model_name, preprocessed_text,
            text_length, word_count.
        """
        if model_name not in self.loaded_models:
            available = self.get_available_models()
            raise ValueError(
                f"Model '{model_name}' is not available. "
                f"Available models: {available}"
            )

        preprocessed = preprocess_text(text)
        if not preprocessed.strip():
            raise ValueError(
                "Input text contains no analyzable alphabetic words after NLP "
                "preprocessing. Please provide a valid news headline or article."
            )

        if model_name == "logistic_regression":
            prediction, confidence = self._predict_ml(preprocessed, self._lr)
        elif model_name == "naive_bayes":
            prediction, confidence = self._predict_ml(preprocessed, self._nb)
        elif model_name == "lstm":
            prediction, confidence = self._predict_lstm(preprocessed)
        elif model_name == "bert":
            prediction, confidence = self._predict_bert(preprocessed)
        else:
            raise ValueError(f"Unknown model name: {model_name}")

        words = text.split()
        cleaned_tokens = preprocessed.split()
        alpha_chars = [c for c in text if c.isalpha()]
        upper_chars = [c for c in alpha_chars if c.isupper()]
        sentence_count = max(1, sum(text.count(p) for p in (".", "!", "?")))

        text_indicators = {
            "character_count": len(text),
            "word_count": len(words),
            "cleaned_token_count": len(cleaned_tokens),
            "sentence_count": sentence_count,
            "uppercase_ratio": round(len(upper_chars) / len(alpha_chars), 4) if alpha_chars else 0.0,
            "exclamation_count": text.count("!"),
            "question_count": text.count("?"),
            "avg_word_length": round(sum(len(w) for w in words) / len(words), 2) if words else 0.0,
        }

        return {
            "prediction": prediction,
            "confidence": round(float(confidence), 4),
            "model_name": model_name,
            "preprocessed_text": preprocessed[:300],
            "text_length": len(text),
            "word_count": len(words),
            "text_indicators": text_indicators,
            "disclaimer": (
                "Confidence reflects the trained model's output probability based on "
                "linguistic patterns in the training corpus, not objective fact verification."
            ),
        }

    # ------------------------------------------------------------------
    # Internal prediction helpers
    # ------------------------------------------------------------------

    def _predict_ml(self, preprocessed_text: str, model) -> tuple:
        """Run prediction through a scikit-learn pipeline (TF-IDF → model)."""
        vec = self._tfidf.transform([preprocessed_text])
        proba = model.predict_proba(vec)[0]
        label_idx = int(np.argmax(proba))
        confidence = float(proba[label_idx])
        return LABEL_MAP[label_idx], confidence

    def _predict_lstm(self, preprocessed_text: str) -> tuple:
        """Run prediction through the LSTM model."""
        from tensorflow.keras.preprocessing.sequence import pad_sequences  # type: ignore

        MAX_LEN = 300  # Must match training configuration

        seq = self._lstm_tokenizer.texts_to_sequences([preprocessed_text])
        # Match training pad_sequences defaults (padding='pre', truncating='pre')
        padded = pad_sequences(seq, maxlen=MAX_LEN)
        prob = float(self._lstm_model.predict(padded, verbose=0)[0][0])

        # Model outputs P(REAL). If > 0.5 → REAL, else FAKE.
        if prob >= 0.5:
            return "REAL", prob
        else:
            return "FAKE", 1.0 - prob

    def _predict_bert(self, preprocessed_text: str) -> tuple:
        """Run prediction through the BERT model."""
        import torch  # type: ignore

        inputs = self._bert_tokenizer(
            preprocessed_text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True,
        )
        with torch.no_grad():
            outputs = self._bert_model(**inputs)
        logits = outputs.logits
        proba = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
        label_idx = int(np.argmax(proba))
        confidence = float(proba[label_idx])
        return LABEL_MAP[label_idx], confidence

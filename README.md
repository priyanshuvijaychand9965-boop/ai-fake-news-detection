# AI-Based Fake News Detection Using Machine Learning and Deep Learning

A complete, end-to-end **BTech Computer Science (Artificial Intelligence)** major project that classifies English-language news headlines and articles as **REAL** or **FAKE** using Natural Language Processing (NLP), traditional Machine Learning (Logistic Regression, Multinomial Naive Bayes), and Deep Learning (LSTM, BERT) served through a Flask REST API and dark-navy SaaS web interface.

---

## 1. Problem Statement & Objectives

The rapid spread of online misinformation makes automated linguistic screening an essential first line of defense. This project builds an interactive web system capable of:
1. Cleaning and normalizing raw English-language news articles via a unified NLP pipeline shared between training and inference.
2. Training and benchmarking classical TF-IDF Machine Learning models alongside Deep Learning sequence/transformer models without train-test data leakage.
3. Serving real-time predictions with model output probability scores, linguistic indicators, and explicit AI limitation disclaimers.

### Current Project Scope
- **In Scope:** English-language news headline and article classification (`REAL` vs `FAKE`).
- **Out of Scope (Future Enhancements):** Real-time social media crawling, image/video deepfake detection, and live external knowledge-base fact verification.

---

## 2. Technology Stack

| Layer | Technologies |
|---|---|
| **Language** | Python 3.11 |
| **NLP & Data** | NLTK (tokenization, stopwords, WordNet lemmatization), Pandas, NumPy, TF-IDF Vectorizer |
| **Machine Learning** | Scikit-learn (`LogisticRegression`, `MultinomialNB`), Joblib |
| **Deep Learning** | TensorFlow / Keras (`LSTM` with word embeddings), PyTorch + Hugging Face Transformers (`bert-base-uncased`) |
| **Evaluation & Charts** | Scikit-learn metrics, Matplotlib, Seaborn, Chart.js |
| **Backend & Frontend** | Flask, Flask-CORS, HTML5, CSS3, Bootstrap 5, JavaScript (`fetch` API) |

---

## 3. System Architecture

```text
FAKE NEWS/
├── app.py                      # Flask web server & REST API
├── requirements.txt            # Pinned Python dependencies
├── README.md                   # Project documentation
├── data/
│   ├── raw/                    # Public datasets (Fake.csv/True.csv, train.tsv, train.csv)
│   └── processed/              # Processed data artifacts
├── models/                     # Saved trained models & vectorizers/tokenizers
├── notebooks/                  # Exploratory notebooks
├── reports/
│   ├── evaluation/             # Saved evaluation metrics (results.json)
│   └── charts/                 # Confusion matrices, ROC curves, comparison bar charts
├── src/
│   ├── __init__.py
│   ├── preprocessing.py        # Consistent NLP cleaning & lemmatization pipeline
│   ├── dataset_loader.py       # Public dataset loader, label mapping & stratified splitting
│   ├── train_ml.py             # TF-IDF + Logistic Regression & Multinomial Naive Bayes
│   ├── train_lstm.py           # Keras Embedding + SpatialDropout1D + LSTM trainer
│   ├── train_bert.py           # PyTorch + Hugging Face bert-base-uncased fine-tuner
│   ├── evaluate.py             # Metrics computation, JSON persistence & Matplotlib/Seaborn plots
│   └── predict.py              # Unified ModelPredictor inference & text indicators
├── templates/
│   ├── index.html              # Home page & interactive news analyzer
│   ├── results.html            # Model inventory, benchmarks & methodology
│   └── dashboard.html          # Admin dashboard & session analysis log
└── static/
    ├── css/style.css           # Dark navy & white AI SaaS theme
    ├── js/main.js              # API integration, Chart.js rendering & UI state
    └── images/
```

---

## 4. Methodology

1. **Dataset Ingestion (`src/dataset_loader.py`):**
   - Standardizes labels to `0 = FAKE` and `1 = REAL`.
   - Removes exact duplicate articles **before** stratified 80/20 splitting (`split_dataset`) to prevent train/test data leakage.
2. **NLP Preprocessing (`src/preprocessing.py`):**
   - Lowercasing -> URL stripping -> HTML tag removal -> non-alphabetic character filtering -> NLTK `word_tokenize` -> English stopword removal -> `WordNetLemmatizer`.
   - Identical `preprocess_text()` function is invoked during both training and live `/api/predict` inference.
3. **Model Training:**
   - **Logistic Regression & Multinomial Naive Bayes (`src/train_ml.py`):** TF-IDF (`max_features=50000`, `ngram_range=(1, 2)`) fit exclusively on training splits.
   - **LSTM (`src/train_lstm.py`):** Keras `Tokenizer(num_words=50000)`, `pad_sequences(maxlen=300)`, `Embedding(50000, 128)`, `SpatialDropout1D(0.2)`, `LSTM(100)`, `Dense(1, sigmoid)` with `EarlyStopping` and `ReduceLROnPlateau`.
   - **BERT (`src/train_bert.py`):** Fine-tunes `bert-base-uncased` (`max_len=128`, `AdamW`, linear warmup scheduler). GPU recommended.
4. **Evaluation (`src/evaluate.py`):**
   - Computes Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrices.
   - Saves metrics to `reports/evaluation/results.json` and exports dark-themed PNG charts to `reports/charts/`.

---

## 5. Dataset Information

This project supports publicly available labelled datasets placed inside `data/raw/`. No fabricated training data is substituted when datasets are missing.

| Dataset | Expected Files in `data/raw/` | Source |
|---|---|---|
| **Kaggle / ISOT Fake and Real News** | `Fake.csv` and `True.csv` | [Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) / [UVic ISOT](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/) |
| **LIAR Benchmark Dataset** | `train.tsv`, `valid.tsv`, `test.tsv` | [UCSB LIAR Dataset](https://www.cs.ucsb.edu/~william/data/liar_dataset.zip) |
| **Kaggle Fake News Competition** | `train.csv` | [Kaggle Competition](https://www.kaggle.com/c/fake-news/data) |

---

## 6. Installation & Execution Instructions

### 1. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(If using `uv`: `uv venv .venv --python 3.11 && uv pip install -r requirements.txt --python .\.venv\Scripts\python.exe`)*

### 2. Train Models
Ensure a supported dataset is placed in `data/raw/`, then run:
```bash
# Train TF-IDF + Logistic Regression & Multinomial Naive Bayes
python -m src.train_ml

# Train Deep Learning LSTM model
python -m src.train_lstm

# Optional: Fine-tune BERT (GPU strongly recommended)
python -m src.train_bert
```

### 3. Run the Flask Web Application
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

---

## 7. REST API Documentation

| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | Main web UI & news analyzer |
| `/results` | `GET` | Model registry, metrics & methodology page |
| `/dashboard` | `GET` | Admin dashboard & session history |
| `/api/predict` | `POST` | JSON body `{"text": "...", "model": "logistic_regression"}` -> returns `prediction`, `confidence`, `model_name`, `text_indicators`, `disclaimer` |
| `/api/models` | `GET` | Lists all 4 model architectures and live readiness status |
| `/api/evaluation` | `GET` | Returns saved experimental metrics from `reports/evaluation/results.json` |
| `/api/dataset-info` | `GET` | Returns dataset statistics or download instructions |
| `/api/system-info` | `GET` | Returns Python runtime, loaded predictors, and framework list |

---

## 8. Limitations & Future Enhancements

- **Limitations:** Output confidence is a statistical probability derived from training corpus linguistic cues, not real-world fact verification. Performance depends on dataset domain coverage.
- **Future Enhancements:**
  - Multilingual detection (Hindi & regional languages) using **mBERT** or **XLM-RoBERTa**
  - Explainable AI token attribution using **LIME** or **SHAP**
  - Fact-checking API & knowledge-graph verification
  - Browser extension & mobile companion application

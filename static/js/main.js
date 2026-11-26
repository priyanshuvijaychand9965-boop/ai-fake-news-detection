/**
 * FakeGuard AI — Frontend Application Logic
 * Connects the web UI to Flask REST endpoints:
 *   - GET  /api/models
 *   - POST /api/predict
 *   - GET  /api/evaluation
 *   - GET  /api/dataset-info
 *   - GET  /api/system-info
 */

let comparisonChartInstance = null;
const SESSION_HISTORY_KEY = "fakeguard_session_history";

document.addEventListener("DOMContentLoaded", () => {
    loadModels();
    loadEvaluationResults();
    loadDatasetInfo();
    loadSystemInfo();
    renderSessionHistory();
    bindAnalyzerForm();
});

/* --------------------------------------------------------------------------
   1. Model Loading & Dropdown Population
   -------------------------------------------------------------------------- */
async function loadModels() {
    const modelSelect = document.getElementById("modelSelect");
    const modelWarning = document.getElementById("noModelsAlert");
    const modelCardsContainer = document.getElementById("modelCardsContainer");
    const totalModelsStat = document.getElementById("statTotalModels");
    const trainedModelsStat = document.getElementById("statTrainedModels");
    const systemStatusBadge = document.getElementById("systemStatusBadge");

    try {
        const response = await fetch("/api/models");
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = await response.json();
        const models = data.models || [];
        const readyModels = models.filter((m) => m.ready);

        if (totalModelsStat) totalModelsStat.textContent = models.length;
        if (trainedModelsStat) trainedModelsStat.textContent = readyModels.length;

        if (systemStatusBadge) {
            if (readyModels.length === models.length && models.length > 0) {
                systemStatusBadge.innerHTML = `<span class="status-dot status-ready me-2"></span>All Models Ready`;
            } else if (readyModels.length > 0) {
                systemStatusBadge.innerHTML = `<span class="status-dot status-partial me-2"></span>${readyModels.length}/${models.length} Models Ready`;
            } else {
                systemStatusBadge.innerHTML = `<span class="status-dot status-missing me-2"></span>No Models Trained`;
            }
        }

        if (modelSelect) {
            modelSelect.innerHTML = "";
            if (readyModels.length === 0) {
                const opt = document.createElement("option");
                opt.value = "";
                opt.textContent = "No trained models available — train a model first";
                opt.disabled = true;
                opt.selected = true;
                modelSelect.appendChild(opt);
                if (modelWarning) modelWarning.classList.remove("d-none");
            } else {
                if (modelWarning) modelWarning.classList.add("d-none");
                models.forEach((m) => {
                    const opt = document.createElement("option");
                    opt.value = m.name;
                    opt.textContent = m.ready
                        ? `${m.display_name || m.name}`
                        : `${m.display_name || m.name} (Not Trained)`;
                    opt.disabled = !m.ready;
                    modelSelect.appendChild(opt);
                });
                // Select first ready model automatically
                modelSelect.value = readyModels[0].name;
            }
        }

        if (modelCardsContainer) {
            renderModelCards(modelCardsContainer, models);
        }
    } catch (err) {
        if (modelWarning) {
            modelWarning.textContent = `Unable to fetch model status: ${err.message}`;
            modelWarning.classList.remove("d-none");
        }
    }
}

function renderModelCards(container, models) {
    const descriptions = {
        logistic_regression: "Linear classifier using TF-IDF (1-2 gram, 50k features) for fast, interpretable baseline detection.",
        naive_bayes: "Probabilistic Multinomial Naive Bayes classifier built on TF-IDF word frequency distributions.",
        lstm: "Sequential Deep Learning model with word embeddings (128-dim) and 100-unit LSTM layer.",
        bert: "Fine-tuned bert-base-uncased Transformer capturing deep bidirectional contextual semantics.",
    };

    container.innerHTML = models
        .map((m) => {
            const statusClass = m.ready ? "bg-success" : "bg-secondary";
            const statusText = m.ready ? "Trained & Ready" : "Not Trained";
            const dotClass = m.ready ? "status-ready" : "status-missing";
            return `
            <div class="col-md-6 col-lg-3">
                <div class="glass-card h-100 hover-lift">
                    <div class="d-flex justify-content-between align-items-start mb-3">
                        <span class="badge bg-primary bg-opacity-25 text-info border border-primary border-opacity-25">
                            ${escapeHtml(m.type || "Model")}
                        </span>
                        <span class="d-inline-flex align-items-center gap-2 small">
                            <span class="status-dot ${dotClass}"></span>
                            <span class="badge ${statusClass} bg-opacity-75">${statusText}</span>
                        </span>
                    </div>
                    <h5 class="fw-bold mb-2">${escapeHtml(m.display_name || m.name)}</h5>
                    <p class="text-secondary small mb-3">${descriptions[m.name] || ""}</p>
                    <div class="small text-muted">Artifact: <code>models/${escapeHtml(m.path)}</code></div>
                </div>
            </div>`;
        })
        .join("");
}

/* --------------------------------------------------------------------------
   2. News Prediction Workflow
   -------------------------------------------------------------------------- */
function bindAnalyzerForm() {
    const form = document.getElementById("analyzeForm");
    if (!form) return;

    form.addEventListener("submit", analyzeNews);

    const clearBtn = document.getElementById("clearBtn");
    if (clearBtn) {
        clearBtn.addEventListener("click", () => {
            const input = document.getElementById("newsText");
            const resultBox = document.getElementById("analysisResult");
            const errorBox = document.getElementById("analysisError");
            if (input) input.value = "";
            if (resultBox) resultBox.classList.add("d-none");
            if (errorBox) errorBox.classList.add("d-none");
        });
    }
}

async function analyzeNews(event) {
    event.preventDefault();

    const textArea = document.getElementById("newsText");
    const modelSelect = document.getElementById("modelSelect");
    const analyzeBtn = document.getElementById("analyzeBtn");
    const btnSpinner = document.getElementById("analyzeSpinner");
    const btnText = document.getElementById("analyzeBtnText");
    const errorBox = document.getElementById("analysisError");
    const resultBox = document.getElementById("analysisResult");

    if (errorBox) errorBox.classList.add("d-none");

    const text = textArea ? textArea.value.trim() : "";
    const model = modelSelect ? modelSelect.value : "";

    if (!text) {
        showAnalysisError("Please enter a news headline or article before analyzing.");
        return;
    }
    if (text.length < 15) {
        showAnalysisError("Please enter at least 15 characters so the NLP pipeline has sufficient text to analyze.");
        return;
    }
    if (!model) {
        showAnalysisError("No trained model is selected or available. Train a model first.");
        return;
    }

    // Loading state
    if (analyzeBtn) analyzeBtn.disabled = true;
    if (btnSpinner) btnSpinner.classList.remove("d-none");
    if (btnText) btnText.textContent = "Analyzing...";

    try {
        const response = await fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text, model }),
        });

        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.error || `Prediction request failed (HTTP ${response.status})`);
        }

        renderPredictionResult(data, text);
        saveToSessionHistory(text, data);
        renderSessionHistory();
        if (resultBox) {
            resultBox.classList.remove("d-none");
            resultBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }
    } catch (err) {
        showAnalysisError(err.message);
        if (resultBox) resultBox.classList.add("d-none");
    } finally {
        if (analyzeBtn) analyzeBtn.disabled = false;
        if (btnSpinner) btnSpinner.classList.add("d-none");
        if (btnText) btnText.textContent = "Analyze News";
    }
}

function renderPredictionResult(data, originalText) {
    const isReal = data.prediction === "REAL";
    const pct = Math.round((data.confidence || 0) * 10000) / 100;

    const badge = document.getElementById("predictionBadge");
    if (badge) {
        badge.className = `prediction-badge ${isReal ? "prediction-real" : "prediction-fake"}`;
        badge.innerHTML = isReal
            ? `<i class="fas fa-circle-check"></i> REAL NEWS`
            : `<i class="fas fa-triangle-exclamation"></i> FAKE NEWS`;
    }

    const confText = document.getElementById("confidenceValue");
    if (confText) confText.textContent = `${pct.toFixed(2)}%`;

    const confBar = document.getElementById("confidenceBar");
    if (confBar) {
        confBar.className = `confidence-fill ${isReal ? "real" : "fake"}`;
        confBar.style.width = "0%";
        requestAnimationFrame(() => {
            setTimeout(() => {
                confBar.style.width = `${Math.min(100, Math.max(0, pct))}%`;
            }, 40);
        });
    }

    const modelUsed = document.getElementById("resultModelUsed");
    if (modelUsed) modelUsed.textContent = formatModelName(data.model_name);

    const disclaimerEl = document.getElementById("resultDisclaimer");
    if (disclaimerEl && data.disclaimer) {
        disclaimerEl.textContent = data.disclaimer;
    }

    const indicators = data.text_indicators || {};
    const setTxt = (id, val) => {
        const el = document.getElementById(id);
        if (el) el.textContent = val;
    };

    setTxt("indWordCount", indicators.word_count ?? data.word_count ?? "-");
    setTxt("indCharCount", indicators.character_count ?? data.text_length ?? "-");
    setTxt("indCleanTokens", indicators.cleaned_token_count ?? "-");
    setTxt(
        "indUpperRatio",
        indicators.uppercase_ratio !== undefined
            ? `${(indicators.uppercase_ratio * 100).toFixed(1)}%`
            : "-"
    );
    setTxt("indExclamations", indicators.exclamation_count ?? "-");
    setTxt("indSentences", indicators.sentence_count ?? "-");

    const previewEl = document.getElementById("preprocessedPreview");
    if (previewEl) {
        previewEl.textContent = data.preprocessed_text || "(empty)";
    }
}

function showAnalysisError(msg) {
    const errorBox = document.getElementById("analysisError");
    if (errorBox) {
        errorBox.innerHTML = `<i class="fas fa-exclamation-circle me-2"></i>${escapeHtml(msg)}`;
        errorBox.classList.remove("d-none");
    }
}

/* --------------------------------------------------------------------------
   3. Evaluation Results & Chart.js Rendering
   -------------------------------------------------------------------------- */
async function loadEvaluationResults() {
    const tableBody = document.getElementById("evaluationTableBody");
    const emptyNotice = document.getElementById("evaluationEmptyNotice");
    const chartCanvas = document.getElementById("modelComparisonChart");
    const bestModelStat = document.getElementById("statBestModel");
    const bestAccStat = document.getElementById("statBestAccuracy");

    try {
        const response = await fetch("/api/evaluation");
        if (!response.ok) return;
        const data = await response.json();
        const entries = Object.entries(data || {}).filter(
            ([, val]) => val && typeof val === "object" && val.accuracy !== undefined
        );

        if (entries.length === 0) {
            if (emptyNotice) emptyNotice.classList.remove("d-none");
            if (tableBody) {
                tableBody.innerHTML = `<tr><td colspan="7" class="text-center text-muted py-4">No model evaluation metrics recorded yet. Run training to generate real results.</td></tr>`;
            }
            return;
        }

        if (emptyNotice) emptyNotice.classList.add("d-none");

        // Find best model by F1 / Accuracy
        let bestEntry = entries[0];
        entries.forEach((entry) => {
            if ((entry[1].accuracy || 0) > (bestEntry[1].accuracy || 0)) {
                bestEntry = entry;
            }
        });
        if (bestModelStat) {
            bestModelStat.textContent = bestEntry[1].model_name || formatModelName(bestEntry[0]);
        }
        if (bestAccStat) {
            bestAccStat.textContent = `${((bestEntry[1].accuracy || 0) * 100).toFixed(2)}%`;
        }

        if (tableBody) {
            tableBody.innerHTML = entries
                .map(([key, m]) => {
                    const f1Val = m.f1 ?? m.f1_score ?? 0;
                    const aucVal = m.roc_auc !== null && m.roc_auc !== undefined ? `${(m.roc_auc * 100).toFixed(2)}%` : "N/A";
                    const timeVal = m.training_time !== undefined ? `${m.training_time}s` : "N/A";
                    const isBest = key === bestEntry[0];
                    return `
                    <tr>
                        <td class="fw-semibold text-white">
                            ${escapeHtml(m.model_name || formatModelName(key))}
                            ${isBest ? '<span class="badge bg-success bg-opacity-75 ms-2">Best</span>' : ""}
                        </td>
                        <td>${((m.accuracy || 0) * 100).toFixed(2)}%</td>
                        <td>${((m.precision || 0) * 100).toFixed(2)}%</td>
                        <td>${((m.recall || 0) * 100).toFixed(2)}%</td>
                        <td>${(f1Val * 100).toFixed(2)}%</td>
                        <td>${aucVal}</td>
                        <td>${timeVal}</td>
                    </tr>`;
                })
                .join("");
        }

        if (chartCanvas && typeof Chart !== "undefined") {
            renderComparisonChart(chartCanvas, entries);
        }

        renderConfusionMatrices(entries);
    } catch {
        // Leave graceful defaults on failure
    }
}

function renderComparisonChart(canvas, entries) {
    const labels = entries.map(([key, m]) => m.model_name || formatModelName(key));
    const accData = entries.map(([, m]) => +((m.accuracy || 0) * 100).toFixed(2));
    const precData = entries.map(([, m]) => +((m.precision || 0) * 100).toFixed(2));
    const recData = entries.map(([, m]) => +((m.recall || 0) * 100).toFixed(2));
    const f1Data = entries.map(([, m]) => +(((m.f1 ?? m.f1_score ?? 0) * 100).toFixed(2)));

    if (comparisonChartInstance) {
        comparisonChartInstance.destroy();
    }

    comparisonChartInstance = new Chart(canvas, {
        type: "bar",
        data: {
            labels,
            datasets: [
                { label: "Accuracy (%)", data: accData, backgroundColor: "rgba(59, 130, 246, 0.85)", borderRadius: 6 },
                { label: "Precision (%)", data: precData, backgroundColor: "rgba(6, 182, 212, 0.85)", borderRadius: 6 },
                { label: "Recall (%)", data: recData, backgroundColor: "rgba(16, 185, 129, 0.85)", borderRadius: 6 },
                { label: "F1-Score (%)", data: f1Data, backgroundColor: "rgba(245, 158, 11, 0.85)", borderRadius: 6 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    grid: { color: "rgba(255, 255, 255, 0.08)" },
                    ticks: { color: "#cbd5e1" },
                },
                x: {
                    grid: { display: false },
                    ticks: { color: "#ffffff", font: { weight: "600" } },
                },
            },
            plugins: {
                legend: {
                    labels: { color: "#cbd5e1" },
                },
            },
        },
    });
}

function renderConfusionMatrices(entries) {
    const container = document.getElementById("confusionMatricesContainer");
    if (!container) return;

    const cards = entries
        .filter(([, m]) => Array.isArray(m.confusion_matrix) && m.confusion_matrix.length === 2)
        .map(([key, m]) => {
            const cm = m.confusion_matrix;
            const tn = cm[0][0], fp = cm[0][1];
            const fn = cm[1][0], tp = cm[1][1];
            return `
            <div class="col-md-6 col-lg-4">
                <div class="glass-card h-100">
                    <h6 class="fw-bold mb-3">${escapeHtml(m.model_name || formatModelName(key))} — Confusion Matrix</h6>
                    <div class="row g-2 text-center">
                        <div class="col-6">
                            <div class="indicator-box border-success border-opacity-25">
                                <div class="indicator-value text-success">${tn}</div>
                                <div class="indicator-label">True FAKE (TN)</div>
                            </div>
                        </div>
                        <div class="col-6">
                            <div class="indicator-box border-danger border-opacity-25">
                                <div class="indicator-value text-danger">${fp}</div>
                                <div class="indicator-label">False REAL (FP)</div>
                            </div>
                        </div>
                        <div class="col-6">
                            <div class="indicator-box border-danger border-opacity-25">
                                <div class="indicator-value text-danger">${fn}</div>
                                <div class="indicator-label">False FAKE (FN)</div>
                            </div>
                        </div>
                        <div class="col-6">
                            <div class="indicator-box border-success border-opacity-25">
                                <div class="indicator-value text-success">${tp}</div>
                                <div class="indicator-label">True REAL (TP)</div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>`;
        })
        .join("");

    if (cards) container.innerHTML = cards;
}

/* --------------------------------------------------------------------------
   4. Dataset & System Info
   -------------------------------------------------------------------------- */
async function loadDatasetInfo() {
    const datasetBox = document.getElementById("datasetInfoContainer");
    const statDatasetSize = document.getElementById("statDatasetSize");

    try {
        const res = await fetch("/api/dataset-info");
        if (!res.ok) return;
        const info = await res.json();

        if (statDatasetSize) {
            statDatasetSize.textContent = info.available
                ? Number(info.total_samples).toLocaleString()
                : "Not Loaded";
        }

        if (!datasetBox) return;
        if (info.available) {
            datasetBox.innerHTML = `
                <div class="row g-3">
                    <div class="col-md-4">
                        <div class="indicator-box">
                            <div class="indicator-value text-info">${Number(info.total_samples).toLocaleString()}</div>
                            <div class="indicator-label">Total Deduplicated Articles</div>
                        </div>
                    </div>
                    <div class="col-md-4">
                        <div class="indicator-box">
                            <div class="indicator-value text-danger">${Number(info.fake_count).toLocaleString()} (${info.fake_percentage}%)</div>
                            <div class="indicator-label">FAKE Samples (Label 0)</div>
                        </div>
                    </div>
                    <div class="col-md-4">
                        <div class="indicator-box">
                            <div class="indicator-value text-success">${Number(info.real_count).toLocaleString()} (${info.real_percentage}%)</div>
                            <div class="indicator-label">REAL Samples (Label 1)</div>
                        </div>
                    </div>
                </div>
                <div class="mt-3 small text-secondary">
                    <strong>Active Dataset:</strong> ${escapeHtml(info.dataset_name || "")}<br>
                    <strong>Source Directory:</strong> <code>${escapeHtml(info.raw_directory || "data/raw/")}</code>
                </div>`;
        } else {
            datasetBox.innerHTML = `
                <div class="disclaimer-box">
                    <strong><i class="fas fa-database me-2"></i>No Raw Dataset Found</strong>
                    <p class="mb-2 mt-1">Place one of the supported public datasets in <code>data/raw/</code> before training:</p>
                    <ul class="mb-0 small">
                        ${(info.supported_datasets || []).map((d) => `<li>${escapeHtml(d)}</li>`).join("")}
                    </ul>
                </div>`;
        }
    } catch {
        // Ignore gracefully
    }
}

async function loadSystemInfo() {
    const sysBox = document.getElementById("systemInfoContainer");
    if (!sysBox) return;

    try {
        const res = await fetch("/api/system-info");
        if (!res.ok) return;
        const info = await res.json();

        sysBox.innerHTML = `
            <div class="row g-3">
                <div class="col-md-6">
                    <div class="small text-muted">Python Runtime</div>
                    <div class="fw-semibold">Python ${escapeHtml(info.python_version || "")}</div>
                </div>
                <div class="col-md-6">
                    <div class="small text-muted">Loaded Predictors</div>
                    <div class="fw-semibold">${(info.loaded_models || []).length ? info.loaded_models.map(formatModelName).join(", ") : "None"}</div>
                </div>
                <div class="col-12">
                    <div class="small text-muted mb-2">Core Stack</div>
                    <div class="d-flex flex-wrap gap-2">
                        ${(info.frameworks || []).map((fw) => `<span class="tech-pill">${escapeHtml(fw)}</span>`).join("")}
                    </div>
                </div>
            </div>`;
    } catch {
        // Ignore
    }
}

/* --------------------------------------------------------------------------
   5. Session Prediction History (Real Client-Session Log, Never Fabricated)
   -------------------------------------------------------------------------- */
function saveToSessionHistory(text, result) {
    try {
        const history = JSON.parse(sessionStorage.getItem(SESSION_HISTORY_KEY) || "[]");
        history.unshift({
            timestamp: new Date().toLocaleTimeString(),
            preview: text.length > 90 ? `${text.slice(0, 90)}...` : text,
            model: formatModelName(result.model_name),
            prediction: result.prediction,
            confidence: `${((result.confidence || 0) * 100).toFixed(2)}%`,
        });
        sessionStorage.setItem(SESSION_HISTORY_KEY, JSON.stringify(history.slice(0, 10)));
    } catch {
        // Ignore storage errors
    }
}

function renderSessionHistory() {
    const tbody = document.getElementById("sessionHistoryBody");
    if (!tbody) return;

    let history = [];
    try {
        history = JSON.parse(sessionStorage.getItem(SESSION_HISTORY_KEY) || "[]");
    } catch {
        history = [];
    }

    if (history.length === 0) {
        tbody.innerHTML = `<tr><td colspan="5" class="text-center text-muted py-4">No predictions analyzed in this browser session yet. Submit an article above to log real results.</td></tr>`;
        return;
    }

    tbody.innerHTML = history
        .map((item) => {
            const badgeClass = item.prediction === "REAL" ? "bg-success" : "bg-danger";
            return `
            <tr>
                <td class="small text-muted">${escapeHtml(item.timestamp)}</td>
                <td>${escapeHtml(item.preview)}</td>
                <td>${escapeHtml(item.model)}</td>
                <td><span class="badge ${badgeClass}">${escapeHtml(item.prediction)}</span></td>
                <td class="fw-semibold">${escapeHtml(item.confidence)}</td>
            </tr>`;
        })
        .join("");
}

/* --------------------------------------------------------------------------
   Utilities
   -------------------------------------------------------------------------- */
function formatModelName(name) {
    const map = {
        logistic_regression: "Logistic Regression",
        naive_bayes: "Multinomial Naive Bayes",
        lstm: "LSTM Neural Network",
        bert: "BERT (bert-base-uncased)",
    };
    return map[name] || name || "Unknown";
}

function escapeHtml(str) {
    return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}

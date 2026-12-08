// ============================================================================
// IMPORTS
// ============================================================================

import { state } from "./state.js";
import {
    isSocketConnected,
    sendSocketAction
} from "./socket.js";


// ============================================================================
// MODULE CONFIGURATION
// ============================================================================

const MODEL_EXTENSION = ".pth";
const MODEL_COLLATOR = new Intl.Collator(undefined, {
    numeric: true,
    sensitivity: "base"
});

const DEFAULT_LABELS = Object.freeze({
    analysis: "ANALYSIS",
    loadingModels: "Loading models...",
    noModels: "NO MODELS AVAILABLE",
    selectModel: "Select one model to start AI testing.",
    connect: "Connect to the backend to load models.",
    chartNotReady: "The chart is not ready yet.",
    running: "AI analysis is running.",
    completed: "AI analysis completed.",
    paused: "AI analysis paused.",
    selectionFailed: "The selected model could not be loaded."
});


// ============================================================================
// MODULE STATE
// ============================================================================

const elements = {};

let controller = null;
let initialized = false;
let viewOpen = false;
let pendingModelsMarket = null;
let confirmedModelFilename = null;
let pendingModelFilename = null;
let latestSnapshot = null;
let options = {};


// ============================================================================
// GENERAL HELPERS
// ============================================================================

function hasOwn(object, key) {
    return Object.prototype.hasOwnProperty.call(object, key);
}

function normalizeMarket(value) {
    return String(value ?? "").trim().toUpperCase();
}

function getCurrentMarket() {
    const configuredMarket = typeof options.getMarket === "function"
        ? options.getMarket()
        : null;

    return String(
        configuredMarket ||
        elements.marketSelect?.value ||
        state.chart?.lastData?.symbol ||
        state.testing?.market ||
        ""
    ).trim();
}

function isSafeModelFilename(value) {
    if (typeof value !== "string") {
        return false;
    }

    const filename = value.trim();

    if (!filename || filename !== value) {
        return false;
    }

    if (
        filename.includes("/") ||
        filename.includes("\\") ||
        filename.includes("..") ||
        !filename.toLowerCase().endsWith(MODEL_EXTENSION)
    ) {
        return false;
    }

    return /^[a-zA-Z0-9][a-zA-Z0-9._-]*\.pth$/i.test(filename);
}

function normalizeModelList(value) {
    if (!Array.isArray(value)) {
        return [];
    }

    const unique = new Set();

    for (const item of value) {
        const filename = typeof item === "string"
            ? item
            : item?.filename || item?.name || item?.model_filename;

        if (isSafeModelFilename(filename)) {
            unique.add(filename);
        }
    }

    return Array.from(unique).sort((left, right) => {
        const leftStem = left.slice(0, -MODEL_EXTENSION.length);
        const rightStem = right.slice(0, -MODEL_EXTENSION.length);
        const leftMatch = leftStem.match(/^(.*?)(?:_(\d+))?$/);
        const rightMatch = rightStem.match(/^(.*?)(?:_(\d+))?$/);

        const leftBase = leftMatch?.[1] || leftStem;
        const rightBase = rightMatch?.[1] || rightStem;
        const baseOrder = MODEL_COLLATOR.compare(leftBase, rightBase);
        if (baseOrder !== 0) {
            return baseOrder;
        }

        const leftVersion = leftMatch?.[2] ? Number(leftMatch[2]) : 0;
        const rightVersion = rightMatch?.[2] ? Number(rightMatch[2]) : 0;
        if (leftVersion !== rightVersion) {
            return leftVersion - rightVersion;
        }

        return MODEL_COLLATOR.compare(left, right) || left.localeCompare(right);
    });
}

function clampProgress(value) {
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) {
        return 0;
    }
    return Math.max(0, Math.min(100, Math.round(numeric)));
}

function emitStatus(message, type = "info") {
    const text = String(message ?? "");

    if (elements.testingStatus) {
        elements.testingStatus.textContent = text;
        elements.testingStatus.dataset.statusType = type;
    }

    if (elements.status) {
        elements.status.textContent = text;
        elements.status.dataset.statusType = type;
    }

    if (typeof options.onStatusChange === "function") {
        try {
            options.onStatusChange(text, type);
        } catch (error) {
            console.error("Testing status callback failed:", error);
        }
    }
}

function bindEvent(element, eventName, handler) {
    if (!element || !controller) {
        return;
    }

    element.addEventListener(eventName, handler, {
        signal: controller.signal
    });
}

function cacheElements() {
    const ids = [
        "openTestingViewButton",
        "testingView",
        "testingMainView",
        "testingAnalysisButton",
        "testingAnalysisButtonLabel",
        "testingMarket",
        "testingSelectedModel",
        "testingModelList",
        "testingEmptyState",
        "testingStatus",
        "status",
        "testingBackButton",
        "learningView",
        "learningMainView",
        "learningListView",
        "learningDetailView",
        "marketSelect"
    ];

    for (const id of ids) {
        elements[id] = document.getElementById(id);
    }

    return Boolean(
        elements.testingView &&
        elements.testingAnalysisButton &&
        elements.testingModelList
    );
}


// ============================================================================
// MODEL LIST RENDERING
// ============================================================================

function setEmptyState(visible, message = DEFAULT_LABELS.noModels) {
    if (!elements.testingEmptyState) {
        return;
    }

    elements.testingEmptyState.hidden = !visible;
    elements.testingEmptyState.textContent = message;
}

function applyModelButtonStyle(button, selected) {
    button.className = selected
        ? "testing-model-option is-selected"
        : "testing-model-option";

    button.style.display = "flex";
    button.style.alignItems = "center";
    button.style.justifyContent = "center";
    button.style.width = "100%";
    button.style.minHeight = "42px";
    button.style.padding = "10px 12px";
    button.style.borderRadius = "8px";
    button.style.border = selected
        ? "2px solid var(--testing-selected-border, #16a34a)"
        : "1px solid var(--testing-border, rgba(127, 127, 127, 0.45))";
    button.style.background = selected
        ? "var(--testing-selected-background, rgba(22, 163, 74, 0.10))"
        : "var(--testing-cell-background, transparent)";
    button.style.color = "inherit";
    button.style.font = "inherit";
    button.style.fontSize = "0.9rem";
    button.style.fontWeight = selected ? "600" : "500";
    button.style.textAlign = "center";
    button.style.cursor = selected ? "default" : "pointer";
    button.style.transition = "border-color 120ms ease, background 120ms ease";
}

function updateModelSelectionAppearance() {
    const selectedFilename = state.testing?.selectedModelFilename || null;

    elements.testingModelList?.querySelectorAll(
        "button[data-model-filename]"
    ).forEach(button => {
        const selected = button.dataset.modelFilename === selectedFilename;
        button.setAttribute("aria-selected", String(selected));
        button.tabIndex = selected ? 0 : -1;
        applyModelButtonStyle(button, selected);
    });

    if (elements.testingSelectedModel) {
        elements.testingSelectedModel.textContent = selectedFilename || "-";
    }
}

function renderModelList() {
    const container = elements.testingModelList;
    if (!container) {
        return false;
    }

    const models = normalizeModelList(state.testing?.models);
    const selectedFilename = state.testing?.selectedModelFilename || null;
    const fragment = document.createDocumentFragment();

    container.style.display = "grid";
    container.style.gridTemplateColumns = "repeat(2, minmax(0, 1fr))";
    container.style.gap = "8px";
    container.setAttribute("role", "listbox");
    container.setAttribute("aria-multiselectable", "false");

    for (const filename of models) {
        const button = document.createElement("button");
        const selected = filename === selectedFilename;

        button.type = "button";
        button.textContent = filename;
        button.dataset.modelFilename = filename;
        button.setAttribute("role", "option");
        button.setAttribute("aria-selected", String(selected));
        button.tabIndex = selected ? 0 : -1;
        button.title = `Select ${filename}`;
        applyModelButtonStyle(button, selected);

        button.addEventListener("click", () => {
            selectTestingModel(filename);
        }, {
            signal: controller?.signal
        });

        button.addEventListener("keydown", event => {
            handleModelListKeydown(event, button);
        }, {
            signal: controller?.signal
        });

        fragment.appendChild(button);
    }

    container.replaceChildren(fragment);

    const loading = Boolean(state.testing?.modelsLoading);
    const hasModels = models.length > 0;

    if (loading) {
        setEmptyState(true, DEFAULT_LABELS.loadingModels);
    } else if (!hasModels) {
        setEmptyState(true, DEFAULT_LABELS.noModels);
    } else {
        setEmptyState(false);
    }

    updateModelSelectionAppearance();
    updateAnalysisButton();

    return true;
}

function handleModelListKeydown(event, currentButton) {
    const buttons = Array.from(
        elements.testingModelList?.querySelectorAll(
            "button[data-model-filename]"
        ) || []
    );

    if (!buttons.length) {
        return;
    }

    const currentIndex = buttons.indexOf(currentButton);
    if (currentIndex < 0) {
        return;
    }

    let nextIndex = currentIndex;

    if (event.key === "ArrowRight" || event.key === "ArrowDown") {
        nextIndex = Math.min(buttons.length - 1, currentIndex + 1);
    } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
        nextIndex = Math.max(0, currentIndex - 1);
    } else if (event.key === "Home") {
        nextIndex = 0;
    } else if (event.key === "End") {
        nextIndex = buttons.length - 1;
    } else {
        return;
    }

    event.preventDefault();
    buttons[nextIndex].focus();
}


// ============================================================================
// MODEL SELECTION
// ============================================================================

function selectTestingModel(filename) {
    if (!isSafeModelFilename(filename)) {
        emitStatus("The selected model filename is invalid.", "error");
        return false;
    }

    const currentMarket = getCurrentMarket();
    const modelsMarket = state.testing?.modelsMarket;

    if (
        !currentMarket ||
        normalizeMarket(currentMarket) !== normalizeMarket(modelsMarket)
    ) {
        emitStatus("The model list does not belong to the active market.", "error");
        return false;
    }

    if (!state.testing.models.includes(filename)) {
        emitStatus("The selected model is not available for the active market.", "error");
        return false;
    }

    if (state.testing.analysisStatus === "running") {
        emitStatus("Stop the current AI analysis before selecting another model.", "warning");
        return false;
    }

    if (state.testing.selectedModelFilename === filename) {
        return true;
    }

    if (!isSocketConnected()) {
        emitStatus(DEFAULT_LABELS.connect, "error");
        return false;
    }

    const previousFilename = confirmedModelFilename ||
        state.testing.selectedModelFilename ||
        null;

    pendingModelFilename = filename;
    state.testing.selectedModelFilename = filename;
    state.testing.error = null;
    state.testing.modelVersion = null;

    updateModelSelectionAppearance();
    updateAnalysisButton();
    emitStatus(`Loading ${filename}...`);

    const sent = sendSocketAction("select_testing_model", {
        model_filename: filename
    });

    if (!sent) {
        pendingModelFilename = null;
        state.testing.selectedModelFilename = previousFilename;
        updateModelSelectionAppearance();
        updateAnalysisButton();
        emitStatus(DEFAULT_LABELS.selectionFailed, "error");
        return false;
    }

    state.testing._previousSelectedModelFilename = previousFilename;
    return true;
}


// ============================================================================
// MODEL LOADING
// ============================================================================

export function syncTestingMarket(market, { refresh = true } = {}) {
    const nextMarket = String(market ?? "").trim();
    if (!nextMarket) {
        return false;
    }

    if (normalizeMarket(state.testing.market) === normalizeMarket(nextMarket)) {
        state.testing.market = nextMarket;
        if (elements.testingMarket) {
            elements.testingMarket.textContent = nextMarket;
        }
        return false;
    }

    state.testing.market = nextMarket;
    state.testing.models = [];
    state.testing.modelsMarket = null;
    state.testing.modelsLoading = false;
    state.testing.modelsError = null;
    state.testing.selectedModelFilename = null;
    state.testing.modelVersion = null;
    state.testing.runId = null;
    state.testing.analysisStatus = "idle";
    state.testing.analysisStarted = false;
    state.testing.analysisCompleted = false;
    state.testing.analysisPhase = "idle";
    state.testing.progress = 0;
    state.testing.currentIndex = 0;
    state.testing.totalCandles = 0;
    state.testing.processedCandles = 0;
    state.testing.message = "";
    state.testing.error = null;
    state.testing.results = null;
    state.testing.currentTrades = [];
    state.testing.predictionCount = 0;
    state.testing.lastPredictionTime = null;
    confirmedModelFilename = null;
    pendingModelFilename = null;
    pendingModelsMarket = null;

    if (elements.testingMarket) {
        elements.testingMarket.textContent = nextMarket;
    }

    renderModelList();
    updateAnalysisButton();

    if (viewOpen && refresh) {
        refreshTestingModels(nextMarket);
    }

    return true;
}

export function refreshTestingModels(market = getCurrentMarket()) {
    const normalizedMarket = normalizeMarket(market);

    if (!normalizedMarket) {
        state.testing.models = [];
        state.testing.modelsMarket = null;
        state.testing.modelsLoading = false;
        renderModelList();
        emitStatus("The active market is unavailable.", "error");
        return false;
    }

    if (!isSocketConnected()) {
        state.testing.modelsLoading = false;
        renderModelList();
        emitStatus(DEFAULT_LABELS.connect, "error");
        return false;
    }

    if (
        pendingModelsMarket === normalizedMarket &&
        state.testing.modelsLoading
    ) {
        return true;
    }

    pendingModelsMarket = normalizedMarket;
    state.testing.market = String(market).trim();
    state.testing.modelsLoading = true;
    state.testing.modelsError = null;

    renderModelList();
    emitStatus(`Loading models for ${state.testing.market}...`);

    const sent = sendSocketAction("testing_models");

    if (!sent) {
        pendingModelsMarket = null;
        state.testing.modelsLoading = false;
        state.testing.modelsError = "The model list request could not be sent.";
        renderModelList();
        emitStatus(state.testing.modelsError, "error");
        return false;
    }

    return true;
}


// ============================================================================
// ANALYSIS CONTROL
// ============================================================================

function isChartReady(snapshot = latestSnapshot) {
    if (state.chart?.pendingSessionId) {
        return false;
    }

    if (typeof options.isChartReady === "function") {
        return options.isChartReady(snapshot) === true;
    }

    if (snapshot && typeof snapshot.ready === "boolean") {
        return snapshot.ready;
    }
    return state.chart?.lastData?.ready === true;
}

function isAnalysisRunning() {
    return String(state.testing?.analysisStatus || "idle").toLowerCase() === "running";
}

function updateAnalysisButton() {
    const button = elements.testingAnalysisButton;
    if (!button) {
        return;
    }

    const selectedFilename = state.testing?.selectedModelFilename;
    const currentMarket = getCurrentMarket();
    const selectedMarket = state.testing?.modelsMarket || state.testing?.market;
    const marketMatches = Boolean(
        currentMarket &&
        selectedMarket &&
        normalizeMarket(currentMarket) === normalizeMarket(selectedMarket)
    );
    const modelIsAvailable = Boolean(
        selectedFilename &&
        Array.isArray(state.testing?.models) &&
        state.testing.models.includes(selectedFilename)
    );
    const running = isAnalysisRunning();
    const canStart = Boolean(
        isSocketConnected() &&
        isChartReady() &&
        marketMatches &&
        modelIsAvailable &&
        !state.testing.modelsLoading &&
        !running
    );

    button.disabled = !canStart;

    const progress = clampProgress(state.testing?.progress ?? 0);
    const label = running
        ? `${DEFAULT_LABELS.analysis} ${progress}%`
        : state.testing?.analysisCompleted
            ? `${DEFAULT_LABELS.analysis} 100%`
            : DEFAULT_LABELS.analysis;

    if (elements.testingAnalysisButtonLabel) {
        elements.testingAnalysisButtonLabel.textContent = label;
    } else {
        button.textContent = label;
    }

    button.setAttribute("aria-busy", String(running));
    button.title = running
        ? `AI backtest progress: ${progress}%`
        : "Run the selected AI model over the loaded historical chart";
}

function startTestingAnalysis() {
    if (isAnalysisRunning()) {
        return false;
    }

    if (!isSocketConnected()) {
        emitStatus(DEFAULT_LABELS.connect, "error");
        return false;
    }

    if (!isChartReady()) {
        emitStatus(DEFAULT_LABELS.chartNotReady, "warning");
        return false;
    }

    const filename = state.testing?.selectedModelFilename;
    if (!filename || !state.testing.models.includes(filename)) {
        emitStatus(DEFAULT_LABELS.selectModel, "warning");
        return false;
    }

    const currentMarket = getCurrentMarket();
    if (
        normalizeMarket(currentMarket) !==
        normalizeMarket(state.testing.modelsMarket || state.testing.market)
    ) {
        emitStatus("The selected model does not match the active market.", "error");
        return false;
    }

    state.testing.analysisStatus = "running";
    state.testing.analysisStarted = true;
    state.testing.analysisCompleted = false;
    state.testing.analysisPhase = "autonomous_backtest";
    state.testing.progress = 0;
    state.testing.currentIndex = 0;
    state.testing.processedCandles = 0;
    state.testing.error = null;
    state.testing.message = `Starting ${filename}...`;
    state.testing.startedAt = Date.now() / 1000;
    state.testing.completedAt = null;
    state.testing.runId = null;
    state.testing.currentTrades = [];
    state.testing.predictionCount = 0;
    state.testing.lastPredictionTime = null;

    updateAnalysisButton();
    emitStatus(state.testing.message);

    const sent = sendSocketAction("testing", {
        model_filename: filename
    });

    if (!sent) {
        state.testing.analysisStatus = "error";
        state.testing.analysisStarted = false;
        state.testing.analysisCompleted = false;
        state.testing.analysisPhase = "error";
        state.testing.error = "The AI analysis request could not be sent.";
        state.testing.message = state.testing.error;
        updateAnalysisButton();
        emitStatus(state.testing.error, "error");
        return false;
    }

    return true;
}

export function stopTestingAnalysis() {
    if (!isSocketConnected() || !isAnalysisRunning()) {
        return false;
    }

    const sent = sendSocketAction("stop_testing");
    if (sent) {
        emitStatus("Stopping AI analysis...");
    }
    return sent;
}


// ============================================================================
// MARKET AND BACKEND SNAPSHOT SYNCHRONIZATION
// ============================================================================

function syncMarketFromSnapshot(data) {
    const incomingMarket = String(data?.symbol || "").trim();
    if (!incomingMarket) {
        return false;
    }

    const modelListIsIncluded = (
        Array.isArray(data.testing_models) ||
        Array.isArray(data.available_models)
    );

    return syncTestingMarket(incomingMarket, {
        refresh: !modelListIsIncluded
    });
}

function syncTestingResults(data) {
    if (hasOwn(data, "manual_analysis_results")) {
        state.tradeDisplay.manualResults = data.manual_analysis_results || null;
    }

    const aiResults = data.testing_analysis_results ?? data.ai_analysis_results;
    if (aiResults && typeof aiResults === "object") {
        state.testing.results = aiResults;
        state.tradeDisplay.aiResults = aiResults;
    }

    if (Array.isArray(data.testing_current_trades)) {
        state.testing.currentTrades = data.testing_current_trades;
    } else if (Array.isArray(data.ai_trades)) {
        state.testing.currentTrades = data.ai_trades;
    }

    if (Array.isArray(data.manual_trades)) {
        state.tradeDisplay.manualTrades = data.manual_trades;
    } else if (Array.isArray(data.learning_trades)) {
        state.tradeDisplay.manualTrades = data.learning_trades;
    }

    if (Array.isArray(data.ai_trades)) {
        state.tradeDisplay.aiTrades = data.ai_trades;
    }
}

function syncTestingLifecycle(data) {
    const status = data.testing_analysis_status ?? (
        data.analysis_status === "testing"
            ? "running"
            : null
    );

    if (typeof status === "string" && status) {
        state.testing.analysisStatus = status.toLowerCase();
    }

    if (hasOwn(data, "testing_analysis_started")) {
        state.testing.analysisStarted = Boolean(data.testing_analysis_started);
    }

    if (hasOwn(data, "testing_analysis_completed")) {
        state.testing.analysisCompleted = Boolean(data.testing_analysis_completed);
    }

    if (hasOwn(data, "testing_analysis_phase")) {
        state.testing.analysisPhase = String(data.testing_analysis_phase || "idle");
    }

    if (hasOwn(data, "testing_analysis_progress")) {
        state.testing.progress = clampProgress(data.testing_analysis_progress);
    } else if (hasOwn(data, "testing_progress")) {
        state.testing.progress = clampProgress(data.testing_progress);
    }

    if (hasOwn(data, "testing_current_index")) {
        state.testing.currentIndex = Math.max(0, Number(data.testing_current_index) || 0);
    }

    if (hasOwn(data, "testing_total_candles")) {
        state.testing.totalCandles = Math.max(0, Number(data.testing_total_candles) || 0);
    }

    if (hasOwn(data, "testing_processed_candles")) {
        state.testing.processedCandles = Math.max(0, Number(data.testing_processed_candles) || 0);
    }

    if (hasOwn(data, "testing_analysis_message")) {
        state.testing.message = String(data.testing_analysis_message || "");
    }

    if (hasOwn(data, "testing_analysis_error")) {
        state.testing.error = data.testing_analysis_error
            ? String(data.testing_analysis_error)
            : null;
    }

    if (hasOwn(data, "testing_run_id")) {
        state.testing.runId = data.testing_run_id || null;
    }

    if (hasOwn(data, "testing_model_version")) {
        state.testing.modelVersion = data.testing_model_version || null;
    }

    if (hasOwn(data, "testing_started_at")) {
        state.testing.startedAt = data.testing_started_at ?? null;
    }

    if (hasOwn(data, "testing_completed_at")) {
        state.testing.completedAt = data.testing_completed_at ?? null;
    }

    if (hasOwn(data, "testing_prediction_count")) {
        state.testing.predictionCount = Math.max(0, Number(data.testing_prediction_count) || 0);
    }

    if (hasOwn(data, "testing_current_trades") && Array.isArray(data.testing_current_trades)) {
        state.testing.currentTrades = data.testing_current_trades;
    }

    if (state.testing.analysisStatus === "completed") {
        state.testing.progress = 100;
    }
}

export function handleTestingMessage(data) {
    if (!data || typeof data !== "object" || Array.isArray(data)) {
        return false;
    }

    latestSnapshot = data;
    syncMarketFromSnapshot(data);

    const modelList = Array.isArray(data.testing_models)
        ? data.testing_models
        : Array.isArray(data.available_models)
            ? data.available_models
            : null;

    if (modelList !== null) {
        state.testing.models = normalizeModelList(modelList);
        state.testing.modelsMarket = String(
            data.symbol || state.testing.market || getCurrentMarket()
        ).trim();
        state.testing.modelsLoading = false;
        state.testing.modelsError = null;
        pendingModelsMarket = null;

        if (
            state.testing.selectedModelFilename &&
            !state.testing.models.includes(state.testing.selectedModelFilename)
        ) {
            state.testing.selectedModelFilename = null;
            confirmedModelFilename = null;
        }

        if (data.selected_model_filename && isSafeModelFilename(data.selected_model_filename)) {
            state.testing.selectedModelFilename = data.selected_model_filename;
            confirmedModelFilename = data.selected_model_filename;
        }

        renderModelList();

        if (!state.testing.models.length) {
            emitStatus(`No models are available for ${state.testing.market || "the active market"}.`, "warning");
        } else if (!state.testing.selectedModelFilename) {
            emitStatus(DEFAULT_LABELS.selectModel);
        }
    }

    if (hasOwn(data, "selected_model_filename")) {
        const selected = data.selected_model_filename &&
            isSafeModelFilename(data.selected_model_filename)
            ? data.selected_model_filename
            : null;

        const confirmsPendingSelection = (
            pendingModelFilename === null ||
            pendingModelFilename === selected ||
            data.success === false
        );

        if (confirmsPendingSelection) {
            state.testing.selectedModelFilename = selected;
            confirmedModelFilename = selected;

            if (pendingModelFilename === selected || data.success === false) {
                pendingModelFilename = null;
            }
        }

        updateModelSelectionAppearance();

        if (selected && data.success === true && !isAnalysisRunning()) {
            emitStatus(`Selected ${selected}. Ready for ANALYSIS.`, "success");
        }
    }

    if (data.success === false && data.error) {
        state.testing.error = String(data.error);

        if (pendingModelFilename) {
            state.testing.selectedModelFilename = confirmedModelFilename;
            pendingModelFilename = null;
            updateModelSelectionAppearance();
        }

        emitStatus(state.testing.error, "error");
    } else {
        syncTestingLifecycle(data);
        syncTestingResults(data);

        if (state.testing.analysisStatus === "running") {
            emitStatus(
                state.testing.message ||
                `Processing ${state.testing.selectedModelFilename || "AI model"}: ${state.testing.progress}%`
            );
        } else if (state.testing.analysisStatus === "completed") {
            emitStatus(
                state.testing.message || DEFAULT_LABELS.completed,
                "success"
            );
        } else if (state.testing.analysisStatus === "idle" && state.testing.selectedModelFilename) {
            emitStatus(`Selected ${state.testing.selectedModelFilename}. Ready for ANALYSIS.`, "success");
        } else if (state.testing.analysisStatus === "paused") {
            emitStatus(state.testing.message || DEFAULT_LABELS.paused, "warning");
        } else if (state.testing.error) {
            emitStatus(state.testing.error, "error");
        }
    }

    if (elements.testingMarket && state.testing.market) {
        elements.testingMarket.textContent = state.testing.market;
    }

    updateModelSelectionAppearance();
    updateAnalysisButton();

    if (typeof options.onSnapshot === "function") {
        try {
            options.onSnapshot(data, state.testing);
        } catch (error) {
            console.error("Testing snapshot callback failed:", error);
        }
    }

    return true;
}


// ============================================================================
// VIEW NAVIGATION
// ============================================================================

export function openTestingView() {
    if (!elements.testingView) {
        return false;
    }

    viewOpen = true;
    state.testing.viewOpen = true;

    if (elements.learningView) {
        elements.learningView.style.display = "block";
    }

    if (elements.learningMainView) {
        elements.learningMainView.style.display = "none";
    }

    if (elements.learningListView) {
        elements.learningListView.style.display = "none";
    }

    if (elements.learningDetailView) {
        elements.learningDetailView.style.display = "none";
    }

    elements.testingView.style.display = "block";
    elements.openTestingViewButton?.setAttribute("aria-expanded", "true");

    const market = getCurrentMarket();
    if (market) {
        state.testing.market = market;
        if (elements.testingMarket) {
            elements.testingMarket.textContent = market;
        }
    }

    // Refresh on every open so the list always reflects files currently on disk.
    refreshTestingModels(market);

    if (typeof options.onViewChange === "function") {
        options.onViewChange(true);
    }

    return true;
}

export function closeTestingView() {
    if (!elements.testingView) {
        return false;
    }

    viewOpen = false;
    state.testing.viewOpen = false;
    elements.testingView.style.display = "none";

    if (elements.learningMainView) {
        elements.learningMainView.style.display = "block";
    }

    elements.openTestingViewButton?.setAttribute("aria-expanded", "false");

    if (typeof options.onViewChange === "function") {
        options.onViewChange(false);
    }

    return true;
}


// ============================================================================
// INITIALIZATION AND CLEANUP
// ============================================================================

export function initializeTesting(configuration = {}) {
    if (initialized) {
        return true;
    }

    if (typeof document === "undefined") {
        return false;
    }

    options = configuration && typeof configuration === "object"
        ? configuration
        : {};

    if (!cacheElements()) {
        console.error("TESTING initialization failed: required testing elements are missing.");
        return false;
    }

    controller = new AbortController();

    bindEvent(elements.openTestingViewButton, "click", event => {
        event.preventDefault();
        openTestingView();
    });

    bindEvent(elements.testingBackButton, "click", event => {
        event.preventDefault();
        closeTestingView();
    });

    bindEvent(elements.testingAnalysisButton, "click", event => {
        event.preventDefault();
        startTestingAnalysis();
    });

    bindEvent(elements.marketSelect, "change", () => {
        const market = getCurrentMarket();
        if (market) {
            state.testing.market = market;
            updateAnalysisButton();
        }
    });

    const initialMarket = getCurrentMarket();
    if (initialMarket) {
        state.testing.market = initialMarket;
        if (elements.testingMarket) {
            elements.testingMarket.textContent = initialMarket;
        }
    }

    if (latestSnapshot) {
        handleTestingMessage(latestSnapshot);
    } else if (state.chart?.lastData) {
        handleTestingMessage(state.chart.lastData);
    }

    renderModelList();
    updateAnalysisButton();
    initialized = true;
    return true;
}

export function destroyTesting() {
    if (controller) {
        controller.abort();
        controller = null;
    }

    initialized = false;
    viewOpen = false;
    pendingModelsMarket = null;
    pendingModelFilename = null;
    confirmedModelFilename = null;
    latestSnapshot = null;
    options = {};

    return true;
}


// ============================================================================
// PUBLIC STATE HELPERS
// ============================================================================

export function getTestingState() {
    return state.testing;
}

export function isTestingViewOpen() {
    return viewOpen;
}

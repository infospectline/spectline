// ============================================================================
// IMPORTS
// ============================================================================

import { state } from "./state.js";
import {
    isSocketConnected,
    sendSocketAction
} from "./socket.js";
import {
    closeTestingView,
    isTestingViewOpen,
    refreshTestingModels
} from "./testing.js";


// ============================================================================
// MODULE CONFIGURATION
// ============================================================================

const MODEL_EXTENSION = ".pth";
const DOWNLOAD_ENDPOINT_PREFIX = "/api/export-download/";
const MODEL_COLLATOR = new Intl.Collator(undefined, {
    numeric: true,
    sensitivity: "base"
});

const DEFAULT_LABELS = Object.freeze({
    download: "DOWNLOAD"
});


// ============================================================================
// MODULE STATE
// ============================================================================

const elements = {};

let controller = null;
let initialized = false;
let viewOpen = false;
let exportPending = false;
let pendingModelFilename = null;
let selectedModelFilename = null;
let selectedModelMarket = null;
let options = {};


// ============================================================================
// GENERAL HELPERS
// ============================================================================

function normalizeMarket(value) {
    return String(value ?? "").trim().toUpperCase();
}

function getCurrentMarket() {
    let configuredMarket = null;

    if (typeof options.getMarket === "function") {
        try {
            configuredMarket = options.getMarket();
        } catch {
            configuredMarket = null;
        }
    }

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

function bindEvent(element, eventName, handler) {
    if (!element || !controller) {
        return;
    }

    element.addEventListener(eventName, handler, {
        signal: controller.signal
    });
}

function getAvailableModels() {
    return normalizeModelList(state.testing?.models);
}

function modelListMatchesMarket() {
    const currentMarket = getCurrentMarket();
    const modelsMarket = state.testing?.modelsMarket;

    return Boolean(
        currentMarket &&
        modelsMarket &&
        normalizeMarket(currentMarket) === normalizeMarket(modelsMarket)
    );
}

function getSelectedModel() {
    const currentMarket = getCurrentMarket();

    if (
        selectedModelMarket &&
        normalizeMarket(selectedModelMarket) !== normalizeMarket(currentMarket)
    ) {
        selectedModelFilename = null;
        selectedModelMarket = null;
    }

    const models = getAvailableModels();

    if (selectedModelFilename && models.includes(selectedModelFilename)) {
        return selectedModelFilename;
    }

    const testingSelection = state.testing?.selectedModelFilename;

    if (
        isSafeModelFilename(testingSelection) &&
        models.includes(testingSelection)
    ) {
        selectedModelFilename = testingSelection;
        selectedModelMarket = currentMarket;
        return testingSelection;
    }

    return "";
}


// ============================================================================
// DOM INITIALIZATION
// ============================================================================

function cacheElements() {
    const ids = [
        "openExportViewButton",
        "exportView",
        "exportMainView",
        "exportDownloadButton",
        "exportDownloadButtonLabel",
        "exportModelSelect",
        "learningView",
        "learningMainView",
        "learningListView",
        "learningDetailView",
        "testingView",
        "marketSelect"
    ];

    for (const id of ids) {
        elements[id] = document.getElementById(id);
    }

    return Boolean(
        elements.openExportViewButton &&
        elements.exportView &&
        elements.exportMainView &&
        elements.exportDownloadButton &&
        elements.exportModelSelect
    );
}


// ============================================================================
// MODEL LIST
// ============================================================================

function updateDownloadButton() {
    const button = elements.exportDownloadButton;

    if (!button) {
        return;
    }

    const selectedFilename = elements.exportModelSelect?.value || "";
    const models = getAvailableModels();
    const selectedModelIsAvailable = Boolean(
        isSafeModelFilename(selectedFilename) &&
        models.includes(selectedFilename)
    );

    const canExport = Boolean(
        viewOpen &&
        isSocketConnected() &&
        modelListMatchesMarket() &&
        !state.testing?.modelsLoading &&
        !exportPending &&
        selectedModelIsAvailable
    );

    button.disabled = !canExport;
    button.setAttribute("aria-busy", String(exportPending));

    if (elements.exportDownloadButtonLabel) {
        elements.exportDownloadButtonLabel.textContent = DEFAULT_LABELS.download;
    } else {
        button.textContent = DEFAULT_LABELS.download;
    }

    button.removeAttribute("title");
}

function renderModelList() {
    const select = elements.exportModelSelect;

    if (!select) {
        return false;
    }

    const currentMarket = getCurrentMarket();
    const marketMatches = modelListMatchesMarket();
    const models = marketMatches ? getAvailableModels() : [];
    const loading = Boolean(state.testing?.modelsLoading);
    const previousSelection = getSelectedModel();
    const testingSelection = state.testing?.selectedModelFilename || "";

    const fragment = document.createDocumentFragment();
    const placeholder = document.createElement("option");

    placeholder.value = "";
    placeholder.disabled = true;
    placeholder.selected = true;

    placeholder.textContent = "Select model";

    fragment.appendChild(placeholder);

    for (const filename of models) {
        const option = document.createElement("option");
        option.value = filename;
        option.textContent = filename;
        fragment.appendChild(option);
    }

    select.replaceChildren(fragment);

    let nextSelection = models.includes(previousSelection)
        ? previousSelection
        : "";

    if (!nextSelection && isSafeModelFilename(testingSelection) && models.includes(testingSelection)) {
        nextSelection = testingSelection;
        selectedModelFilename = testingSelection;
        selectedModelMarket = currentMarket;
    }

    select.value = nextSelection;

    if (nextSelection) {
        selectedModelFilename = nextSelection;
        selectedModelMarket = currentMarket;
    } else if (!models.includes(selectedModelFilename)) {
        selectedModelFilename = null;
        selectedModelMarket = null;
    }

    select.disabled = Boolean(
        loading ||
        !marketMatches ||
        models.length === 0 ||
        exportPending
    );

    updateDownloadButton();
    return true;
}

function refreshExportModels(market = getCurrentMarket()) {
    const normalizedMarket = String(market ?? "").trim();

    if (!normalizedMarket || !isSocketConnected()) {
        renderModelList();
        return false;
    }

    const sent = refreshTestingModels(normalizedMarket);

    renderModelList();

    return sent;
}

function handleModelSelection() {
    const filename = elements.exportModelSelect?.value || "";

    if (!filename) {
        selectedModelFilename = null;
        selectedModelMarket = null;
        updateDownloadButton();
        return;
    }

    const models = getAvailableModels();

    if (
        !isSafeModelFilename(filename) ||
        !models.includes(filename) ||
        !modelListMatchesMarket()
    ) {
        selectedModelFilename = null;
        selectedModelMarket = null;
        renderModelList();
        return;
    }

    selectedModelFilename = filename;
    selectedModelMarket = getCurrentMarket();

    updateDownloadButton();
}


// ============================================================================
// EXPORT CONTROL
// ============================================================================

function isValidDownloadFilename(value, extension) {
    if (typeof value !== "string") {
        return false;
    }

    const filename = value.trim();

    if (
        !filename ||
        filename !== value ||
        filename.includes("/") ||
        filename.includes("\\") ||
        filename.includes("..")
    ) {
        return false;
    }

    return filename.toLowerCase().endsWith(extension);
}

function resolveDownloadUrl(value) {
    if (typeof value !== "string" || !value.trim()) {
        return null;
    }

    try {
        const url = new URL(value, window.location.href);

        if (url.origin !== window.location.origin) {
            return null;
        }

        if (
            !url.pathname.startsWith(DOWNLOAD_ENDPOINT_PREFIX) ||
            !/^[A-Za-z0-9_-]+$/.test(
                url.pathname.slice(DOWNLOAD_ENDPOINT_PREFIX.length)
            ) ||
            url.search ||
            url.hash
        ) {
            return null;
        }

        return url;
    } catch (error) {
        return null;
    }
}

function triggerDownload(urlValue, filename, extension) {
    const url = resolveDownloadUrl(urlValue);

    if (!url || !isValidDownloadFilename(filename, extension)) {
        return false;
    }

    const link = document.createElement("a");
    link.href = url.pathname;
    link.download = filename;
    link.rel = "noopener";
    link.hidden = true;

    document.body.appendChild(link);
    link.click();
    link.remove();

    return true;
}

function startModelExport() {
    if (exportPending) {
        return false;
    }

    if (!isSocketConnected()) {
        updateDownloadButton();
        return false;
    }

    const filename = elements.exportModelSelect?.value || "";
    const models = getAvailableModels();

    if (
        !isSafeModelFilename(filename) ||
        !models.includes(filename) ||
        !modelListMatchesMarket()
    ) {
        renderModelList();
        return false;
    }

    const currentMarket = getCurrentMarket();

    if (!currentMarket) {
        updateDownloadButton();
        return false;
    }

    const sent = sendSocketAction("export_model", {
        model_filename: filename
    });

    if (!sent) {
        updateDownloadButton();
        return false;
    }

    exportPending = true;
    pendingModelFilename = filename;
    selectedModelFilename = filename;
    selectedModelMarket = currentMarket;

    renderModelList();

    return true;
}


function handleExportResult(data) {
    if (!data || data.type !== "export_result") {
        return false;
    }

    exportPending = false;

    const requestedFilename = pendingModelFilename;
    pendingModelFilename = null;

    if (
        data.success !== true ||
        !data.export ||
        typeof data.export !== "object"
    ) {
        renderModelList();
        return true;
    }

    const result = data.export;

    const onnxFilename = result.onnx_filename;
    const configurationFilename = result.configuration_filename;
    const manualFilename = result.manual_filename;

    if (
        requestedFilename &&
        result.model_filename &&
        result.model_filename !== requestedFilename
    ) {
        renderModelList();
        return true;
    }

    const downloads = result.downloads;

    if (downloads && typeof downloads === "object") {
        const downloadItems = [
            {
                url: downloads.onnx,
                filename: onnxFilename,
                extension: ".onnx"
            },
            {
                url: downloads.configuration,
                filename: configurationFilename,
                extension: ".json"
            },
            {
                url: downloads.manual,
                filename: manualFilename,
                extension: ".txt"
            }
        ];

        const allDownloadsValid = downloadItems.every(item => (
            resolveDownloadUrl(item.url) !== null &&
            isValidDownloadFilename(
                item.filename,
                item.extension
            )
        ));

        if (allDownloadsValid) {
            for (const item of downloadItems) {
                triggerDownload(
                    item.url,
                    item.filename,
                    item.extension
                );
            }
        }
    }

    if (typeof options.onExportComplete === "function") {
        try {
            options.onExportComplete(result, data);
        } catch {
            // Keep the frontend silent. Export failures are logged by the backend.
        }
    }

    renderModelList();
    return true;
}



// ============================================================================
// VIEW NAVIGATION
// ============================================================================

export function openExportView() {
    if (!elements.exportView) {
        return false;
    }

    if (isTestingViewOpen()) {
        closeTestingView();
    }

    viewOpen = true;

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

    if (elements.testingView) {
        elements.testingView.style.display = "none";
    }

    elements.exportView.style.display = "block";
    elements.openExportViewButton?.setAttribute("aria-expanded", "true");

    const currentMarket = getCurrentMarket();

    if (
        selectedModelMarket &&
        normalizeMarket(selectedModelMarket) !== normalizeMarket(currentMarket)
    ) {
        selectedModelFilename = null;
        selectedModelMarket = null;
    }

    renderModelList();
    refreshExportModels(currentMarket);

    if (typeof options.onViewChange === "function") {
        options.onViewChange(true);
    }

    return true;
}

export function closeExportView() {
    if (!elements.exportView) {
        return false;
    }

    viewOpen = false;
    elements.exportView.style.display = "none";
    elements.openExportViewButton?.setAttribute("aria-expanded", "false");

    if (elements.learningMainView) {
        elements.learningMainView.style.display = "block";
    }

    if (typeof options.onViewChange === "function") {
        options.onViewChange(false);
    }

    return true;
}


// ============================================================================
// MESSAGE HANDLING
// ============================================================================

export function handleExportMessage(data) {
    if (!data || typeof data !== "object" || Array.isArray(data)) {
        return false;
    }

    const hasModelList = (
        Array.isArray(data.testing_models) ||
        Array.isArray(data.available_models) ||
        Object.prototype.hasOwnProperty.call(data, "selected_model_filename")
    );

    if (hasModelList) {
        renderModelList();
    }

    return handleExportResult(data);
}


// ============================================================================
// INITIALIZATION AND CLEANUP
// ============================================================================

export function initializeExport(configuration = {}) {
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
        return false;
    }

    controller = new AbortController();

    bindEvent(elements.openExportViewButton, "click", event => {
        event.preventDefault();
        openExportView();
    });

    bindEvent(elements.exportDownloadButton, "click", event => {
        event.preventDefault();
        startModelExport();
    });

    bindEvent(elements.exportModelSelect, "change", () => {
        handleModelSelection();
    });

    bindEvent(elements.marketSelect, "change", () => {
        if (!viewOpen) {
            return;
        }

        selectedModelFilename = null;
        selectedModelMarket = null;
        renderModelList();
        refreshExportModels(getCurrentMarket());
    });

    const initialMarket = getCurrentMarket();

    if (initialMarket && normalizeMarket(state.testing?.market) !== normalizeMarket(initialMarket)) {
        state.testing.market = initialMarket;
    }

    renderModelList();

    if (state.chart?.lastData) {
        handleExportMessage(state.chart.lastData);
    }

    initialized = true;
    return true;
}

export function destroyExport() {
    if (controller) {
        controller.abort();
        controller = null;
    }

    initialized = false;
    viewOpen = false;
    exportPending = false;
    pendingModelFilename = null;
    selectedModelFilename = null;
    selectedModelMarket = null;
    options = {};

    return true;
}


// ============================================================================
// PUBLIC STATE HELPERS
// ============================================================================

export function isExportViewOpen() {
    return viewOpen;
}

export function getExportState() {
    return {
        viewOpen,
        exportPending,
        pendingModelFilename,
        selectedModelFilename,
        selectedModelMarket
    };
}

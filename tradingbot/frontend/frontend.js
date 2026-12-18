
// ============================================================================
// IMPORTS
// ============================================================================

import { APP_CONFIG, state } from "./state.js";
import {
    initializeChart,
    setChartCandles,
    resetChartData,
    geometryTimeToX,
    geometryPriceToY
} from "./chart.js";
import {
    initializeResults,
    updateResultsContext,
    updateResultSummary,
    renderResultsOverlay,
} from "./results.js";
import {
    initializeLearning,
    setLearningTrades,
    updateLearningHeader,
    renderLearningAnchor,
    centerLearningChartOnAnchor,
    updateLearningGeometrySummary,
    openLearningMode,
    closeLearningMode,
    closeLearningTradeDetail,
    ensureLearningTrade,
    destroyLearning
} from "./learning.js";
import {
    initializeGeometry,
    setGeometryTool,
    renderLearningGeometry,
    destroyGeometry
} from "./geometry.js";
import {
    initializeGestures,
    cancelActiveGesture,
    destroyGestures
} from "./gestures.js";
import {
    initializeSocket,
    sendSocketAction,
    sendSocketMessage,
    isSocketConnected,
    destroySocket
} from "./socket.js";


// ============================================================================
// MODULE STATE
// ============================================================================

const elements = {};
const SETUP_LABEL_MIN_BAR_SPACING = 2.599;

let displayFiltersHomeAnchor = null;
let displayFiltersObserver = null;

let uiController = null;
let initialized = false;
let initializationPromise = null;
let overlayFrame = null;
let chartNavigationSyncBound = false;
let chartNavigationBubbleActive = false;
let updateDataRequestPending = false;
let updateDataRequestId = null;
let updateDataLastTerminalRequestId = null;
let trainingProgress = 0;
let trainingRequestPending = false;
let trainingObservedRunning = false;
let testingModule = null;
let testingModuleLoadPromise = null;
let testingModuleLoadError = null;
let exportModule = null;
let exportModuleLoadPromise = null;
let exportModuleLoadError = null;
// Tracks whether initial Learning trades were loaded from backend.
let learningTradesInitialized = false;


// ============================================================================
// DOM INITIALIZATION
// ============================================================================

function cacheElements() {
    const ids = [
        "chart",
        "overlay",
        "chart-panel",

        // Chart history navigation
        "chartNavigationPanel",
        "chartNavigationSlider",
        "chartNavigationValue",
        "status",
        "loading-screen",
        "loading-bar",
        "loading-percent",
        "loading-message",
        "loading-title",
        "marketSelect",
        "timeframeSelect",
        "trainingButton",
        "learningButton",
        "resultsTabButton",
        "learningTabButton",
        "openTestingViewButton",
        "testingAnalysisButton",
        "updateDataButton",
        "manualAnalysisButton",
        "logoutButton",
        "showLevels",
        "showWinningTrades",
        "showLosingTrades",
        "showManualSetups",

        // Trade source switch
        "tradeSourceControl",
        "tradeSourceToggle",
        "manualTradesLabel",
        "aiTradesLabel",
        "resultsContext",

        "resultsView",
        "learningView",
        "learningMainView",
        "learningListView",
        "learningDetailView",
        "learningDetailDisplayFiltersSlot",
        "sidebar",
        "sidebarToggle",
        "learningAddButton"
    ];

    for (const id of ids) {
        elements[id] = document.getElementById(id);
    }

    // Keep global status messages hidden throughout the application.
    if (elements.status) {
        elements.status.textContent = "";
        elements.status.hidden = true;
        elements.status.setAttribute("aria-hidden", "true");
    }

    // Keep a reference to the single existing toolbar.
    elements.displayFilters = document.querySelector(".display-filters");

    return Boolean(elements.chart && elements.overlay);
}

function restoreDisplayFiltersHome() {
    const filters = elements.displayFilters;
    const anchor = displayFiltersHomeAnchor;

    if (!filters || !anchor?.parentNode) {
        return false;
    }

    // Restore the toolbar to its exact original position.
    anchor.parentNode.insertBefore(
        filters,
        anchor.nextSibling
    );

    return true;
}


function syncDisplayFiltersLocation() {
    const filters = elements.displayFilters;
    const slot = elements.learningDetailDisplayFiltersSlot;
    const detailView = elements.learningDetailView;

    if (!filters || !slot || !detailView) {
        return false;
    }

    const isDetailOpen =
        detailView.style.display !== "none";

    if (isDetailOpen) {

        // Move the existing toolbar into EDIT mode.
        // This preserves all existing event listeners and button states.
        if (filters.parentNode !== slot) {
            slot.appendChild(filters);
        }

    } else {

        // Return the same toolbar to the original location.
        restoreDisplayFiltersHome();
    }

    return true;
}


function initializeDisplayFiltersRelocation() {
    const filters = elements.displayFilters;
    const slot = elements.learningDetailDisplayFiltersSlot;
    const detailView = elements.learningDetailView;

    if (!filters || !slot || !detailView) {
        console.warn(
            "Display filters relocation could not be initialized."
        );
        return false;
    }

    // Create a permanent placeholder at the original toolbar location.
    if (!displayFiltersHomeAnchor && filters.parentNode) {
        displayFiltersHomeAnchor = document.createComment(
            "display-filters-home"
        );

        filters.parentNode.insertBefore(
            displayFiltersHomeAnchor,
            filters
        );
    }

    // Avoid registering multiple observers.
    if (displayFiltersObserver) {
        displayFiltersObserver.disconnect();
    }

    displayFiltersObserver = new MutationObserver(() => {
        syncDisplayFiltersLocation();
    });

    // Watch EDIT view visibility.
    displayFiltersObserver.observe(detailView, {
        attributes: true,
        attributeFilter: ["style"]
    });

    // Synchronize the initial position.
    syncDisplayFiltersLocation();

    return true;
}

function bindEvent(element, eventName, handler, options = {}) {
    if (!element || !uiController) {
        return;
    }

    element.addEventListener(eventName, handler, {
        ...options,
        signal: uiController.signal
    });
}

function setStatus() {
    if (!elements.status) {
        return;
    }

    elements.status.textContent = "";
    elements.status.hidden = true;
    elements.status.setAttribute("aria-hidden", "true");
}

function isMobileTouchDevice() {
    return window.matchMedia(
        "(max-width: 900px) and (pointer: coarse)"
    ).matches;
}


// ============================================================================
// WEB MODE
// ============================================================================

function applyWebTimeframeRestrictions() {
    if (!state.app.webMode || !elements.timeframeSelect) {
        return;
    }

    Array.from(elements.timeframeSelect.options).forEach(option => {
        if (!APP_CONFIG.webAllowedTimeframes.includes(option.value)) {
            option.remove();
        }
    });

    if (
        !APP_CONFIG.webAllowedTimeframes.includes(
            elements.timeframeSelect.value
        )
    ) {
        elements.timeframeSelect.value = "M15";
    }
}

async function loadWebMode() {
    try {
        const response = await fetch("/api/config", {
            headers: { Accept: "application/json" }
        });

        if (!response.ok) {
            throw new Error(`Configuration request failed: ${response.status}`);
        }

        const config = await response.json();
        state.app.webMode = Boolean(config?.web_mode);
    } catch (error) {
        state.app.webMode = false;
        console.error("Failed to load web mode:", error);
    }

    if (elements.logoutButton) {
        elements.logoutButton.style.display = "block";
    }

    applyWebTimeframeRestrictions();
}

function readLaunchTicket() {
    const ticket = new URLSearchParams(
        window.location.hash.slice(1)
    ).get("ticket");

    state.app.launchTicket = ticket || null;

    if (ticket) {
        window.history.replaceState(
            null,
            "",
            window.location.pathname + window.location.search
        );
    }
}


// ============================================================================
// CHART AND OVERLAY RENDERING
// ============================================================================

function requestOverlayRender() {
    if (overlayFrame !== null) {
        return;
    }

    overlayFrame = requestAnimationFrame(() => {
        overlayFrame = null;
        renderOverlay();
    });
}

// ============================================================================
// CHART HISTORY NAVIGATION
// ============================================================================

function getChartNavigationMetrics() {
    const chart = state.chart.instance;
    const timeScale = chart?.timeScale?.();

    const candles = state.chart.lastData?.h1;

    if (
        !timeScale ||
        !Array.isArray(candles) ||
        candles.length < 2
    ) {
        return null;
    }

    const range = timeScale.getVisibleLogicalRange();

    if (!range) {
        return null;
    }

    const from = Number(range.from);
    const to = Number(range.to);
    const span = to - from;

    if (
        !Number.isFinite(from) ||
        !Number.isFinite(to) ||
        !Number.isFinite(span) ||
        span <= 0
    ) {
        return null;
    }

    return {
        timeScale,
        candleCount: candles.length,
        span,
        from,
        to
    };
}


function updateChartNavigationDisplay(percent) {
    const slider = elements.chartNavigationSlider;
    const bubble = elements.chartNavigationValue;

    const safePercent = Math.max(
        0,
        Math.min(100, Number(percent))
    );

    if (slider) {
        slider.value = String(Math.round(safePercent));
    }

    if (bubble) {
        bubble.textContent = `${Math.round(safePercent)}%`;
        bubble.style.left = `${safePercent}%`;
        bubble.hidden = !chartNavigationBubbleActive;
    }
}


function syncChartNavigationFromChart() {
    const slider = elements.chartNavigationSlider;
    const bubble = elements.chartNavigationValue;

    if (!slider) {
        return;
    }

    const metrics = getChartNavigationMetrics();

    if (!metrics) {
        slider.disabled = true;

        if (bubble) {
            bubble.hidden = true;
        }

        return;
    }

    slider.disabled = false;

    const center = (metrics.from + metrics.to) / 2;

    const percent = (
        center / (metrics.candleCount - 1)
    ) * 100;

    updateChartNavigationDisplay(percent);
}


function moveChartToNavigationPercent(value) {
    const metrics = getChartNavigationMetrics();

    if (!metrics) {
        return false;
    }

    const percent = Number(value);

    if (!Number.isFinite(percent)) {
        return false;
    }

    const safePercent = Math.max(
        0,
        Math.min(100, percent)
    );

    // Keep the current zoom level unchanged.
    const targetCenter =
        (safePercent / 100) *
        (metrics.candleCount - 1);

    const newFrom = targetCenter - metrics.span / 2;
    const newTo = targetCenter + metrics.span / 2;

    // Move the chart horizontally without changing its zoom.
    metrics.timeScale.setVisibleLogicalRange({
        from: newFrom,
        to: newTo
    });

    syncChartNavigationFromChart();

    return true;
}


function showChartNavigationBubble() {
    chartNavigationBubbleActive = true;
    syncChartNavigationFromChart();
}


function hideChartNavigationBubble() {
    chartNavigationBubbleActive = false;

    if (elements.chartNavigationValue) {
        elements.chartNavigationValue.hidden = true;
    }
}

function formatPrice(price) {
    const value = Number(price);
    return Number.isFinite(value) ? value.toFixed(5) : "-";
}

function formatChartTime(timestamp) {
    if (timestamp === null || timestamp === undefined) {
        return "-";
    }

    const date = new Date(Number(timestamp) * 1000);

    if (Number.isNaN(date.getTime())) {
        return "-";
    }

    return date.toISOString()
        .replace("T", " ")
        .replace(".000Z", " UTC");
}

function shouldShowSetupLabels() {
    const timeScale = state.chart.instance?.timeScale?.();

    const barSpacing = Number(
        timeScale?.options?.().barSpacing
    );

    return (
        Number.isFinite(barSpacing) &&
        barSpacing >= SETUP_LABEL_MIN_BAR_SPACING
    );
}

function clearManualSetupOverlays() {
    elements.overlay?.querySelectorAll(
        ".manual-setup-view-only"
    ).forEach(node => node.remove());
}

function appendManualSetupElement(className, styles = {}, text = null) {
    const element = document.createElement("div");
    element.className = className;

    for (const [property, value] of Object.entries(styles)) {
        element.style[property] = value;
    }

    if (text !== null) {
        element.textContent = String(text);
    }

    element.classList.add("manual-setup-view-only");
    elements.overlay.appendChild(element);
    return element;
}

function renderManualSetupOverlay(trade, index, titlePrefix = "MANUAL SETUP") {
    const geometry = trade?.trade_geometry;

    if (
        !geometry ||
        geometry.start_time == null ||
        geometry.end_time == null
    ) {
        return false;
    }

    const x1 = geometryTimeToX(geometry.start_time);
    const x2 = geometryTimeToX(geometry.end_time);

    if (x1 === null || x2 === null) {
        return false;
    }

    const prices = [
        geometry.breakout?.price,
        geometry.entry?.price,
        geometry.sl?.price,
        geometry.tp?.price
    ]
        .filter(value => value !== null && value !== undefined && Number.isFinite(Number(value)))
        .map(Number);

    if (!prices.length) {
        return false;
    }

    const yHigh = geometryPriceToY(Math.max(...prices));
    const yLow = geometryPriceToY(Math.min(...prices));

    if (yHigh === null || yLow === null) {
        return false;
    }

    const left = Math.min(x1, x2);
    const right = Math.max(x1, x2);
    const top = Math.min(yHigh, yLow);
    const bottom = Math.max(yHigh, yLow);
    const width = Math.max(12, right - left);
    const height = Math.max(20, bottom - top);

    appendManualSetupElement(
        "learning-geometry-rect learning-trade-setup-rect",
        {
            left: `${left}px`,
            top: `${top}px`,
            width: `${width}px`,
            height: `${height}px`
        }
    ).title = `${titlePrefix} ${index + 1}`;

    const entryY = geometry.entry?.price != null
        ? geometryPriceToY(geometry.entry.price)
        : null;

    const areas = [
        [geometry.tp?.price, "learning-setup-profit-area"],
        [geometry.sl?.price, "learning-setup-risk-area"]
    ];

    for (const [targetPrice, className] of areas) {
        if (entryY === null || targetPrice == null) {
            continue;
        }

        const targetY = geometryPriceToY(targetPrice);

        if (targetY === null) {
            continue;
        }

        appendManualSetupElement(
            `learning-setup-area ${className}`,
            {
                left: `${left}px`,
                top: `${Math.min(entryY, targetY)}px`,
                width: `${width}px`,
                height: `${Math.max(1, Math.abs(targetY - entryY))}px`
            }
        );
    }

    const levels = [
        ["breakout", "BREAKOUT", "learning-setup-breakout"],
        ["entry", "ENTRY", "learning-setup-entry"],
        ["sl", "SL", "learning-setup-sl"],
        ["tp", "TP", "learning-setup-tp"]
    ];

    const showSetupLabels = shouldShowSetupLabels();

    for (const [key, label, className] of levels) {
        const point = geometry[key];

        if (!point || point.price == null) {
            continue;
        }

        const y = geometryPriceToY(point.price);

        if (y === null) {
            continue;
        }

        appendManualSetupElement(
            `learning-setup-level ${className}`,
            {
                left: `${left}px`,
                width: `${width}px`,
                top: `${y - 2}px`
            }
        ).title = `${label} ${formatPrice(point.price)}`;

        if (showSetupLabels) {
            appendManualSetupElement(
                "learning-setup-label",
                {
                    left: `${left + 6}px`,
                    top: `${y - 18}px`
                },
                `${label} ${formatPrice(point.price)} | ${formatChartTime(point.time)}`
            );
        }
    }

    return true;
}

function renderManualSetupsOverlay() {

    // Remove only static Manual Setup overlays.
    // Never remove active editable geometry.
    clearManualSetupOverlays();

    // Detect whether a trade is currently being edited.
    const detailVisible =
        state.learning.mode &&
        elements.learningDetailView?.style.display !== "none" &&
        state.learning.selectedTradeId !== null;

    const activeTradeId = detailVisible
        ? state.learning.selectedTradeId
        : null;

    state.learning.trades.forEach((trade, index) => {

        // The currently edited trade must remain interactive.
        // It will be rendered separately by renderLearningGeometry().
        if (
            activeTradeId !== null &&
            trade?.id === activeTradeId
        ) {
            return;
        }

        // All other Manual Setups remain view-only.
        renderManualSetupOverlay(trade, index);
    });
}


// ============================================================================
// TRADE DISPLAY SOURCE
// ============================================================================

function firstFiniteValue(...values) {
    for (const value of values) {
        if (value === null || value === undefined || value === "") {
            continue;
        }

        const number = Number(value);
        if (Number.isFinite(number)) {
            return number;
        }
    }

    return null;
}

function normalizeTradeResult(trade = {}) {
    const rawResult = String(
        trade.result ?? trade.status ?? ""
    ).trim().toUpperCase();
    const rawOutcome = String(
        trade.actual_outcome ?? trade.exit_reason ?? ""
    ).trim().toUpperCase();

    if (rawResult === "WIN" || rawResult === "LOSS") {
        return rawResult;
    }

    if (rawResult === "TP" || rawOutcome === "TP") {
        return "WIN";
    }

    if (rawResult === "SL" || rawOutcome === "SL") {
        return "LOSS";
    }

    if (rawResult === "AMBIGUOUS" || rawOutcome === "AMBIGUOUS") {
        return "AMBIGUOUS";
    }

    if (["BE", "BREAKEVEN", "BREAK_EVEN", "BREAK EVEN"].includes(rawResult) ||
        ["BE", "BREAKEVEN", "BREAK_EVEN", "BREAK EVEN"].includes(rawOutcome)) {
        return "BREAKEVEN";
    }

    if (
        rawResult === "PROTECTED_SL" ||
        rawOutcome === "PROTECTED_SL" ||
        String(trade.exit_reason ?? "").toUpperCase().includes("PROTECTED_SL")
    ) {
        const realizedR = firstFiniteValue(trade.realized_r);
        if (realizedR !== null && Math.abs(realizedR) > 1e-12) {
            return realizedR > 0 ? "WIN" : "LOSS";
        }
    }

    return null;
}

function normalizeGeometryPoint(point, fallbackTime, fallbackPrice) {
    const source = point && typeof point === "object" ? point : {};
    const time = firstFiniteValue(
        source.time,
        source.timestamp,
        source.candle_time,
        fallbackTime
    );
    const price = firstFiniteValue(
        source.price,
        fallbackPrice
    );

    if (time === null || price === null) {
        return null;
    }

    return { ...source, time, price };
}

function normalizeTradeForOverlay(trade, index, source, currentTime = null) {
    if (!trade || typeof trade !== "object") {
        return null;
    }

    const snapshot = trade.setup_snapshot && typeof trade.setup_snapshot === "object"
        ? trade.setup_snapshot
        : {};
    const tradeGeometry = trade.trade_geometry && typeof trade.trade_geometry === "object"
        ? trade.trade_geometry
        : {};
    const snapshotGeometry = snapshot.trade_geometry && typeof snapshot.trade_geometry === "object"
        ? snapshot.trade_geometry
        : {};
    const sourceGeometry = {
        ...snapshotGeometry,
        ...tradeGeometry,
        breakout: tradeGeometry.breakout ?? snapshotGeometry.breakout,
        entry: tradeGeometry.entry ?? snapshotGeometry.entry,
        sl: tradeGeometry.sl ?? snapshotGeometry.sl,
        tp: tradeGeometry.tp ?? snapshotGeometry.tp
    };

    const openedAt = firstFiniteValue(
        trade.opened_at,
        trade.entry_time,
        trade.entry_candle_time,
        trade.entry_candle,
        snapshot.opened_at,
        snapshot.entry_time,
        snapshot.entry_candle_time,
        sourceGeometry.entry?.time,
        sourceGeometry.entry?.timestamp,
        trade.breakout_time,
        snapshot.breakout_time
    );

    const closedAt = firstFiniteValue(
        trade.closed_at,
        trade.end_time,
        trade.exit_time,
        snapshot.closed_at,
        snapshot.end_time,
        sourceGeometry.end_time
    );

    const result = normalizeTradeResult(trade);
    const normalizedSource = source === "ai" ? "ai" : "manual";

    if (normalizedSource === "ai") {
        const completedTpSl =
            (result === "WIN" || result === "LOSS") &&
            closedAt !== null;

        if (!completedTpSl) {
            return null;
        }
    }

    const breakoutCandle =
        trade.breakout_candle && typeof trade.breakout_candle === "object"
            ? trade.breakout_candle
            : snapshot.breakout_candle && typeof snapshot.breakout_candle === "object"
                ? snapshot.breakout_candle
                : {};

    const breakoutTime = firstFiniteValue(
        sourceGeometry.breakout?.time,
        sourceGeometry.breakout?.timestamp,
        trade.breakout_time,
        snapshot.breakout_time,
        breakoutCandle.time,
        breakoutCandle.timestamp
    );

    const breakoutPrice = firstFiniteValue(
        sourceGeometry.breakout?.price,
        trade.breakout_price,
        snapshot.breakout_price,
        breakoutCandle.close
    );

    const entryPrice = firstFiniteValue(
        sourceGeometry.entry?.price,
        trade.entry,
        trade.entry_price,
        snapshot.entry,
        snapshot.entry_price
    );

    const slPrice = firstFiniteValue(
        sourceGeometry.sl?.price,
        trade.sl,
        trade.current_sl,
        trade.initial_sl,
        trade.stop_loss,
        snapshot.sl,
        snapshot.initial_sl
    );

    const tpPrice = firstFiniteValue(
        sourceGeometry.tp?.price,
        trade.tp,
        trade.take_profit,
        snapshot.tp
    );

    const entryTime = firstFiniteValue(
        sourceGeometry.entry?.time,
        sourceGeometry.entry?.timestamp,
        openedAt,
        breakoutTime
    );

    const fallbackEndTime = normalizedSource === "ai"
        ? closedAt
        : firstFiniteValue(closedAt, currentTime, sourceGeometry.end_time, openedAt);

    const startTime = firstFiniteValue(
        sourceGeometry.start_time,
        breakoutTime,
        entryTime
    );

    if (
        startTime === null ||
        fallbackEndTime === null ||
        entryPrice === null ||
        slPrice === null ||
        tpPrice === null
    ) {
        return null;
    }

    const breakout = normalizeGeometryPoint(
        sourceGeometry.breakout,
        breakoutTime,
        breakoutPrice
    );
    const entry = normalizeGeometryPoint(
        sourceGeometry.entry,
        entryTime,
        entryPrice
    );
    const sl = normalizeGeometryPoint(
        sourceGeometry.sl,
        entryTime,
        slPrice
    );
    const tp = normalizeGeometryPoint(
        sourceGeometry.tp,
        entryTime,
        tpPrice
    );

    if (!entry || !sl || !tp) {
        return null;
    }

    if (normalizedSource === "ai" && !breakout) {
        return null;
    }

    const normalizedGeometry = {
        ...sourceGeometry,
        start_time: startTime,
        end_time: fallbackEndTime,
        breakout,
        entry,
        sl,
        tp
    };

    return {
        ...trade,
        trade_id: trade.trade_id ?? trade.id ?? index + 1,
        opened_at: openedAt,
        closed_at: closedAt,
        result,
        _display_source: normalizedSource,
        trade_geometry: normalizedGeometry
    };
}

function getTradesForCurrentSource(data, currentTime = data?.current_time) {
    const source = state.tradeDisplay?.source === "manual"
        ? "manual"
        : "ai";

    if (source === "manual") {
        const manualResults = data?.manual_analysis_results &&
            typeof data.manual_analysis_results === "object"
            ? data.manual_analysis_results
            : state.tradeDisplay?.manualResults;

        if (!Array.isArray(manualResults?.trades)) {
            return [];
        }

        const resultSymbol = String(
            manualResults.symbol || manualResults.market || ""
        ).toUpperCase();
        const resultTimeframe = String(
            manualResults.timeframe || ""
        ).toUpperCase();
        const currentSymbol = String(data?.symbol || "").toUpperCase();
        const currentTimeframe = String(data?.timeframe || "").toUpperCase();

        if (resultSymbol && currentSymbol && resultSymbol !== currentSymbol) {
            return [];
        }

        if (
            resultTimeframe &&
            currentTimeframe &&
            resultTimeframe !== currentTimeframe
        ) {
            return [];
        }

        return manualResults.trades
            .map((trade, index) => normalizeTradeForOverlay(
                trade,
                index,
                "manual",
                currentTime
            ))
            .filter(Boolean);
    }

    const hasModelField = Object.prototype.hasOwnProperty.call(
        data || {},
        "active_model_filename"
    );
    const rawModelFilename = hasModelField
        ? data.active_model_filename
        : data?.selected_model_filename ??
            state.tradeDisplay?.activeModelFilename ??
            state.testing?.selectedModelFilename;

    const activeModelFilename = String(rawModelFilename || "")
        .replace(/\\/g, "/")
        .split("/")
        .pop()
        .trim()
        .toLowerCase();

    if (!activeModelFilename) {
        return [];
    }

    let aiTrades = [];

    if (Array.isArray(data?.ai_trades)) {
        aiTrades = data.ai_trades;
    } else if (
        data?.session_id &&
        state.tradeDisplay?.dataSessionId === data.session_id &&
        Array.isArray(state.tradeDisplay?.aiTrades)
    ) {
        aiTrades = state.tradeDisplay.aiTrades;
    }

    return aiTrades
        .filter(trade => {
            const tradeModel = String(
                trade?.model_filename ??
                trade?.setup_snapshot?.model_filename ??
                ""
            )
                .replace(/\\/g, "/")
                .split("/")
                .pop()
                .trim()
                .toLowerCase();

            return !tradeModel || tradeModel === activeModelFilename;
        })
        .map((trade, index) => normalizeTradeForOverlay(
            trade,
            index,
            "ai",
            currentTime
        ))
        .filter(Boolean);
}

function renderTradeSetupsOverlay(trades, {
    showWinningTrades = false,
    showLosingTrades = false
} = {}) {
    clearManualSetupOverlays();

    if (!Array.isArray(trades)) {
        return 0;
    }

    let rendered = 0;
    const timeScale = state.chart.instance?.timeScale?.();
    const visibleRange = timeScale?.getVisibleRange?.();
    const visibleFrom = visibleRange
        ? firstFiniteValue(visibleRange.from)
        : null;
    const visibleTo = visibleRange
        ? firstFiniteValue(visibleRange.to)
        : null;

    trades.forEach((trade, index) => {
        if (trade?.result === "WIN" && !showWinningTrades) {
            return;
        }

        if (trade?.result === "LOSS" && !showLosingTrades) {
            return;
        }

        const geometry = trade?.trade_geometry;
        const startTime = firstFiniteValue(geometry?.start_time);
        const endTime = firstFiniteValue(geometry?.end_time);

        if (startTime === null || endTime === null) {
            return;
        }

        const tradeFrom = Math.min(startTime, endTime);
        const tradeTo = Math.max(startTime, endTime);

        if (
            visibleFrom !== null &&
            visibleTo !== null &&
            (tradeTo < visibleFrom || tradeFrom > visibleTo)
        ) {
            return;
        }

        if (renderManualSetupOverlay(trade, index, "TRADE SETUP")) {
            rendered += 1;
        }
    });

    return rendered;
}


// ============================================================================
// TRADE SOURCE SWITCH UI
// ============================================================================

function syncTradeSourceControl() {
    if (!state.tradeDisplay) {
        return;
    }

    const source = state.tradeDisplay.source === "manual"
        ? "manual"
        : "ai";

    state.tradeDisplay.source = source;
  
    // Disable manual setup display while AI mode is active.
    if (elements.showManualSetups) {
        elements.showManualSetups.disabled = source === "ai";

        if (source === "ai") {
            elements.showManualSetups.classList.remove("active");
        }
    }

    if (elements.tradeSourceControl) {
        elements.tradeSourceControl.dataset.source = source;
    }

    if (elements.tradeSourceToggle) {
        elements.tradeSourceToggle.dataset.tradeSource = source;

        elements.tradeSourceToggle.setAttribute(
            "aria-checked",
            String(source === "ai")
        );
    }

    elements.manualTradesLabel?.classList.toggle(
        "active",
        source === "manual"
    );

    elements.aiTradesLabel?.classList.toggle(
        "active",
        source === "ai"
    );
}


// ============================================================================
// TRADE SOURCE CONTEXT
// ============================================================================

function syncTradeSourceContext(data = state.chart.lastData) {
    if (!elements.resultsContext) {
        return;
    }

    const symbol = String(
        data?.symbol || elements.marketSelect?.value || ""
    ).toUpperCase();

    const timeframe = String(
        data?.timeframe || elements.timeframeSelect?.value || ""
    ).toUpperCase();

    const resultType = state.tradeDisplay?.source === "manual"
        ? "MANUAL"
        : "TESTING";

    elements.resultsContext.textContent =
        `${symbol}, ${timeframe}, ${resultType}`;
}


// ============================================================================
// TRADE SOURCE SWITCH ACTION
// ============================================================================

function handleTradeSourceToggle() {
    if (!state.tradeDisplay) {
        return;
    }

    const previousSource = state.tradeDisplay.source === "manual"
        ? "manual"
        : "ai";
    const nextSource = previousSource === "manual" ? "ai" : "manual";

    if (!isSocketConnected()) {
        setStatus("Backend is not connected. Trade source was not changed.");
        return;
    }

    if (!sendSocketAction("trade_display_source", { source: nextSource })) {
        setStatus("Trade source change could not be sent.");
        return;
    }

    state.tradeDisplay.source = nextSource;
    syncTradeSourceControl();
    syncTradeSourceContext();

    // Redraw chart trades immediately. The backend snapshot refreshes RESULT BAR values.
    requestOverlayRender();
}


function renderOverlay() {
    const data = state.chart.lastData;

    if (!elements.overlay || !data?.ready) {
        return false;
    }

    // Determine the active trade display source.
    const isManualSource =
        state.tradeDisplay?.source === "manual";

    const showManualSetups =
        elements.showManualSetups?.classList.contains("active");

    // Detect whether a trade is currently being edited.
    const detailVisible =
        state.learning.mode &&
        elements.learningDetailView?.style.display !== "none" &&
        state.learning.selectedTradeId !== null;

    // =====================================================
    // MANUAL SETUPS VIEW
    // =====================================================

    if (isManualSource && showManualSetups) {

        // Render all other Manual Setups as view-only.
        renderManualSetupsOverlay();

    } else {

        const showLevels = Boolean(
            elements.showLevels?.classList.contains("active")
        );
        const showWinningTrades = Boolean(
            elements.showWinningTrades?.classList.contains("active")
        );
        const showLosingTrades = Boolean(
            elements.showLosingTrades?.classList.contains("active")
        );

        const displayTrades = getTradesForCurrentSource(data);

        // Keep the existing results module for market levels and legacy detail cleanup.
        // Trade geometry is rendered through the shared Manual Setup renderer below.
        renderResultsOverlay({
            ...data,
            trades: [],
            trade: null
        }, {
            showLevels,
            showWinningTrades: false,
            showLosingTrades: false
        });

        renderTradeSetupsOverlay(displayTrades, {
            showWinningTrades,
            showLosingTrades
        });
    }

    // =====================================================
    // ACTIVE LEARNING EDIT GEOMETRY
    // =====================================================

    // This must execute even when Show All Manual Setups is active.
    // The active trade is rendered as interactive geometry
    // above the static Manual Setup overlays.
    if (detailVisible) {
        renderLearningAnchor();
        renderLearningGeometry();
    }

    return true;
}

function resetChartView() {
    resetChartData();

    if (elements.overlay) {
        elements.overlay.replaceChildren();
    }
}

function syncSelectorsFromBackend(data) {
    const symbol = data?.symbol;
    const timeframe = data?.timeframe;

    if (symbol && elements.marketSelect) {
        const exists = Array.from(elements.marketSelect.options)
            .some(option => option.value === symbol);

        if (exists) {
            elements.marketSelect.value = symbol;
        }
    }

    if (timeframe && elements.timeframeSelect) {
        const exists = Array.from(elements.timeframeSelect.options)
            .some(option => option.value === timeframe);

        if (exists) {
            elements.timeframeSelect.value = timeframe;
        }
    }

    updateLearningHeader();
}


// ============================================================================
// BACKEND DATA RENDERING
// ============================================================================

function updateLoading(data) {
    if (data?.type === "export_progress") {
        return;
    }

    const screen = elements["loading-screen"];

    if (!screen) {
        return;
    }

    const progress = Math.max(
        0,
        Math.min(100, Number(data?.startup_progress ?? 0))
    );

    const symbol = data?.symbol || elements.marketSelect?.value || "";
    const isLoading =
        data?.startup_stage === "Loading market data" ||
        data?.startup_stage === "Starting" ||
        data?.loading === true;

    if (elements["loading-title"]) {
        elements["loading-title"].textContent = symbol
            ? `Loading ${symbol} emulator`
            : "Loading emulator";
    }

    if (elements["loading-bar"]) {
        elements["loading-bar"].style.width = `${progress}%`;
    }

    if (elements["loading-percent"]) {
        elements["loading-percent"].textContent = `${progress}%`;
    }

    if (elements["loading-message"]) {
        elements["loading-message"].textContent = data?.startup_message || "Loading...";
    }

    screen.style.display = !isLoading && data?.ready && data?.h1?.length
        ? "none"
        : "flex";
}

function getStatusText(data) {
    const symbol = data?.symbol || elements.marketSelect?.value || "";
    const timeframe = data?.timeframe || elements.timeframeSelect?.value || "";
    const price = Number(data?.current_price ?? 0);
    const levels = Array.isArray(data?.levels) ? data.levels.length : 0;
    const trades = Array.isArray(data?.trades) ? data.trades.length : 0;
    const analysisStatus = data?.analysis_status || "idle";
    const testingStatus = String(data?.testing_analysis_status || "").toLowerCase();

    let status = "Waiting for analysis";

    if (data?.startup_stage === "Loading market data") {
        status = "Loading market data";
    } else if (analysisStatus === "training") {
        status = "TRAINING running";
    } else if (analysisStatus === "testing" || testingStatus === "running") {
        status = "TESTING running";
    } else if (data?.analysis_phase === "training_completed") {
        status = "TRAINING completed";
    } else if (
        data?.analysis_phase === "testing_completed" ||
        data?.testing_analysis_phase === "completed"
    ) {
        status = "TESTING completed";
    } else if (data?.analysis_phase === "training_error") {
        status = "TRAINING error";
    } else if (
        data?.analysis_phase === "testing_error" ||
        data?.testing_analysis_status === "error"
    ) {
        status = "TESTING error";
    } else if (analysisStatus === "manual_analysis") {
        status = "MANUAL ANALYSIS running";
    } else if (data?.analysis_phase === "manual_analysis_completed") {
        status = "MANUAL ANALYSIS completed";
    } else if (data?.analysis_phase === "manual_analysis_error") {
        status = "MANUAL ANALYSIS error";
    } else if (analysisStatus === "running") {
        status = "Analysis running";
    } else if (analysisStatus === "completed") {
        status = "Analysis completed";
    } else if (analysisStatus === "paused") {
        status = "Analysis paused";
    }

    const safePrice = Number.isFinite(price) ? price : 0;

    return `${symbol} | ${timeframe} | ${status} | Price ${safePrice.toFixed(5)} | Levels ${levels} | Trades ${trades}`;
}

function syncUpdateDataButton(data) {
    const button = elements.updateDataButton;

    if (!button || !data || typeof data !== "object") {
        return;
    }

    const status = String(
        data.update_data_status || ""
    ).trim().toLowerCase();

    if (!["running", "completed", "failed"].includes(status)) {
        return;
    }

    const incomingRequestId =
        data.update_data_request_id != null
            ? String(data.update_data_request_id)
            : null;

    // =====================================================
    // UPDATE IS RUNNING
    // =====================================================

    if (status === "running") {

        // Ignore an outdated running response for an
        // update that has already finished.
        if (
            incomingRequestId &&
            incomingRequestId === updateDataLastTerminalRequestId
        ) {
            return;
        }

        // If another update is already running, adopt its
        // ID only when the backend explicitly reports a conflict.
        if (
            updateDataRequestPending &&
            updateDataRequestId &&
            incomingRequestId &&
            incomingRequestId !== updateDataRequestId
        ) {
            const isDuplicateRequestResponse =
                data.success === false &&
                typeof data.error === "string" &&
                data.error.toLowerCase().includes("already running");

            if (!isDuplicateRequestResponse) {
                return;
            }

            updateDataRequestId = incomingRequestId;

        } else if (!updateDataRequestId || !updateDataRequestPending) {
            updateDataRequestId =
                incomingRequestId || updateDataRequestId;
        }

        
        updateDataRequestPending = true;
        button.disabled = true;

        const rawProgress = Number(data.startup_progress ?? 0);

        const progress = Number.isFinite(rawProgress)
            ? Math.max(0, Math.min(100, Math.floor(rawProgress)))
            : 0;

        button.textContent = `UPDATE DATA ${progress}%`;

        return;

    }

    // =====================================================
    // UPDATE COMPLETED OR FAILED
    // =====================================================

    // Ignore results belonging to another request.
    if (
        updateDataRequestId &&
        incomingRequestId &&
        incomingRequestId !== updateDataRequestId
    ) {
        return;
    }

    // Do not accept terminal responses without an ID
    // while waiting for a specific request.
    if (updateDataRequestId && !incomingRequestId) {
        return;
    }

    if (incomingRequestId) {
        updateDataRequestId = incomingRequestId;
    }

    updateDataLastTerminalRequestId =
        incomingRequestId || updateDataRequestId;

    updateDataRequestPending = false;
    button.disabled = false;
    button.textContent = "UPDATE DATA";
}

function processBackendData(data) {
    if (!data || typeof data !== "object") {
        return false;
    }

    // =====================================================
    // INITIAL LEARNING TRADES SYNCHRONIZATION
    // =====================================================

    if (!learningTradesInitialized) {

        const initialLearningTrades =
            Array.isArray(data.learning_trades)
                ? data.learning_trades
                : Array.isArray(data.manual_trades)
                    ? data.manual_trades
                    : null;

        if (initialLearningTrades !== null) {

            const initialized = setLearningTrades(
                initialLearningTrades
            );

            if (initialized) {
                learningTradesInitialized = true;

                // Refresh Manual Setups on the chart.
                requestOverlayRender();
            }
        }
    }

    syncUpdateDataButton(data);
    updateTrainingButton(data);
    updateLoading(data);
    syncSelectorsFromBackend(data);

    if (Object.prototype.hasOwnProperty.call(data, "trade_display_source")) {
        const source = String(data.trade_display_source || "").toLowerCase();
        if (source === "manual" || source === "ai") {
            state.tradeDisplay.source = source;
        }
    }

    // TESTING consumes every backend snapshot, including model-list and lifecycle responses.
    if (testingModule && typeof testingModule.handleTestingMessage === "function") {
        testingModule.handleTestingMessage(data);
    }

    // EXPORT consumes model-list updates and export result messages.
    if (exportModule && typeof exportModule.handleExportMessage === "function") {
        exportModule.handleExportMessage(data);
    }

    const isLoading =
        data?.startup_stage === "Loading market data" ||
        data?.startup_stage === "Starting" ||
        data?.loading === true;

    if (isLoading) {
        updateResultsContext(data);
        syncTradeSourceControl();
        syncTradeSourceContext(data);
        setStatus(data?.startup_message || "Loading market data...");
        return true;
    }

    updateResultsContext(data);

    // Keep the result label synchronized with the selected trade source.
    syncTradeSourceControl();
    syncTradeSourceContext(data);

    if (
        !data.ready ||
        !Array.isArray(data.h1) ||
        !Array.isArray(data.line)
    ) {
        return false;
    }

    const incomingSessionId = data.session_id ||
        `${data.symbol || ""}|${data.timeframe || ""}`;

    if (state.chart.activeSessionId !== incomingSessionId) {
        state.chart.activeSessionId = incomingSessionId;
        state.chart.pendingSessionId = null;
        resetChartView();
    }

    state.chart.lastData = data;

    if (!state.chart.dataLoaded) {
        const loaded = setChartCandles(data.h1, { fitContent: true });

        if (!loaded) {
            setStatus("Chart data could not be loaded.");
            return false;
        }

        if (
            state.learning.mode &&
            elements.learningDetailView?.style.display !== "none"
        ) {
            requestAnimationFrame(() => {
                centerLearningChartOnAnchor();
                renderLearningAnchor();
            });
        }
    }

    // Re-evaluate TESTING controls after the chart session becomes ready.
    if (testingModule && typeof testingModule.handleTestingMessage === "function") {
        testingModule.handleTestingMessage(data);
    }

    updateResultSummary(data);
    setStatus(getStatusText(data));
    requestOverlayRender();

    return true;
}


function updateManualAnalysisButton(data) {
    const button = elements.manualAnalysisButton;

    if (!button || !state.analysis.manualAnalysisActive) {
        return;
    }

    if (data?.analysis_status === "manual_analysis") {
        const progress = Math.max(
            0,
            Math.min(100, Number(data?.manual_analysis_progress ?? 0))
        );

        button.textContent = `ANALYSIS ${progress}%`;
        return;
    }

    if (
        data?.analysis_phase === "manual_analysis_completed" ||
        data?.analysis_phase === "manual_analysis_error" ||
        data?.analysis_phase === "manual_analysis_paused"
    ) {
        button.textContent = "ANALYSIS";
        state.analysis.manualAnalysisActive = false;
    }
}

function updateTrainingButton(data) {
    const button = elements.trainingButton;

    if (!button) {
        return;
    }

    const status = String(data?.analysis_status || "");
    const phase = String(data?.analysis_phase || "");

    if (status === "training") {
        trainingRequestPending = true;
        trainingObservedRunning = true;

        const rawProgress = Number(data?.training_progress ?? 0);
        const incomingProgress = Number.isFinite(rawProgress)
            ? Math.max(0, Math.min(99, Math.round(rawProgress)))
            : 0;

        trainingProgress = Math.max(trainingProgress, incomingProgress);

        button.disabled = true;
        button.textContent = `TRAINING ${trainingProgress}%`;


        return;
    }

    const successful = [
        "training_completed",
        "training_completed_draft"
    ].includes(phase);

    const failed = [
        "training_error",
        "training_paused"
    ].includes(phase);

    if (!successful && !failed) {
        return;
    }

    const stage = String(data?.training_stage || "").toLowerCase();

    // Ignore a stale completion snapshot from the previous training.
    if (
        successful &&
        trainingRequestPending &&
        !trainingObservedRunning &&
        stage === "completed"
    ) {
        return;
    }

    trainingRequestPending = false;
    trainingObservedRunning = false;

    button.textContent = "TRAINING";
    button.disabled = false;

}

function handleAnalysisFinished(data) {
    const phase = String(data?.analysis_phase || "");
    const successfulTraining = [
        "training_completed",
        "training_completed_draft"
    ].includes(phase);

    // Do not unlock buttons from an old completion snapshot.
    if (
        data?.analysis_status === "training" ||
        (
            successfulTraining &&
            trainingRequestPending &&
            !trainingObservedRunning &&
            String(data?.training_stage || "").toLowerCase() === "completed"
        )
    ) {
        return;
    }

    if (elements.trainingButton) {
        elements.trainingButton.disabled = false;
    }


    if (elements.manualAnalysisButton) {
        elements.manualAnalysisButton.disabled = false;
    }

    if (elements.learningAddButton) {
        elements.learningAddButton.disabled = false;
    }
}

// ============================================================================
// APPLICATION ACTIONS
// ============================================================================

function ensureBackendReady() {
    if (!isSocketConnected()) {
        setStatus("Backend is not connected.");
        return false;
    }

    if (!state.chart.lastData?.ready) {
        setStatus("Chart is not ready.");
        return false;
    }

    return true;
}

function handleTraining() {
    if (!ensureBackendReady()) {
        return;
    }

    if (state.testing?.analysisStatus === "running") {
        setStatus("Stop AI TESTING before starting TRAINING.");
        return;
    }

    elements.trainingButton.disabled = true;

    trainingRequestPending = true;
    trainingObservedRunning = false;
    trainingProgress = 0;
    elements.trainingButton.textContent = "TRAINING 0%";


    if (!sendSocketAction("training")) {
        trainingRequestPending = false;
        trainingObservedRunning = false;
        elements.trainingButton.textContent = "TRAINING";
        handleAnalysisFinished();
        setStatus("Training request could not be sent.");
        return;
    }

    setStatus(`Training ${elements.marketSelect?.value || ""} ${elements.timeframeSelect?.value || ""}...`);
}

function handleMarketChange() {
    if (!isSocketConnected()) {
        setStatus("Backend is not connected.");
        return false;
    }

    const symbol = elements.marketSelect?.value || "";
    const timeframe = elements.timeframeSelect?.value || "";

    if (!symbol || !sendSocketAction("symbol", { symbol })) {
        setStatus("Market change request could not be sent.");
        return false;
    }

    state.chart.pendingSessionId = `${symbol}|${timeframe}`;

    if (
        testingModule &&
        typeof testingModule.syncTestingMarket === "function"
    ) {
        testingModule.syncTestingMarket(symbol, { refresh: false });
    }

    resetChartView();

    setStatus(`Loading ${symbol} ${timeframe}...`);

    updateLearningHeader();

    return true;
}

function handleTimeframeChange() {
    const timeframe = elements.timeframeSelect?.value || "";

    if (
        state.app.webMode &&
        !APP_CONFIG.webAllowedTimeframes.includes(timeframe)
    ) {
        elements.timeframeSelect.value = "M15";
        return;
    }

    if (!isSocketConnected()) {
        setStatus("Backend is not connected.");
        return;
    }

    const symbol = elements.marketSelect?.value || "";

    if (!sendSocketAction("timeframe", { timeframe })) {
        setStatus("Timeframe change request could not be sent.");
        return;
    }

    state.chart.pendingSessionId = `${symbol}|${timeframe}`;

    if (
        state.learning.mode &&
        elements.learningDetailView?.style.display !== "none" &&
        state.learning.selectedTradeId !== null
    ) {
        state.learning.pendingAnchorCenter = true;
    }

    resetChartView();
    setStatus(`Loading ${symbol} ${timeframe}...`);
    updateLearningHeader();
}

function handleUpdateData() {

    // Prevent multiple update requests.
    if (updateDataRequestPending) {
        return;
    }

    if (!isSocketConnected()) {
        setStatus("Backend is not connected.");
        return;
    }

    // Generate a unique ID for this update.
    const requestId =
        typeof crypto !== "undefined" &&
        typeof crypto.randomUUID === "function"
            ? crypto.randomUUID()
            : `update-${Date.now()}-${Math.random().toString(16).slice(2)}`;

    // Lock the button immediately.
    updateDataRequestPending = true;
    updateDataRequestId = requestId;

    if (elements.updateDataButton) {
        elements.updateDataButton.disabled = true;
        elements.updateDataButton.textContent = "UPDATE DATA 0%";
    }

    // Send the update request together with its unique ID.
    if (!sendSocketAction("update_data", {
        request_id: requestId
    })) {

        updateDataRequestPending = false;
        updateDataRequestId = null;

        if (elements.updateDataButton) {
            elements.updateDataButton.disabled = false;
            elements.updateDataButton.textContent = "UPDATE DATA";
        }

        setStatus("Data update request could not be sent.");
        return;
    }

    setStatus("Updating market data...");
}

function handleManualAnalysis() {
    if (!isSocketConnected()) {
        setStatus("Backend is not connected.");
        return;
    }

    if (state.testing?.analysisStatus === "running") {
        setStatus("Stop AI TESTING before starting MANUAL ANALYSIS.");
        return;
    }

    state.analysis.manualAnalysisActive = true;

    if (elements.manualAnalysisButton) {
        elements.manualAnalysisButton.disabled = true;
        elements.manualAnalysisButton.textContent = "ANALYSIS 0%";
    }

    if (elements.learningAddButton) {
        elements.learningAddButton.disabled = true;
    }

    if (elements.trainingButton) {
        elements.trainingButton.disabled = true;
    }


    if (!sendSocketAction("manual_analysis")) {
        state.analysis.manualAnalysisActive = false;
        handleAnalysisFinished();
        if (elements.manualAnalysisButton) {
            elements.manualAnalysisButton.textContent = "ANALYSIS";
        }
        setStatus("Manual analysis request could not be sent.");
        return;
    }

    setStatus("Analyzing manually entered trades...");
}


// ============================================================================
// SIDEBAR AND NAVIGATION
// ============================================================================

function closeLearningDetailBeforeNavigation() {

    // Close nested TESTING view before switching top-level sections.
    if (
        state.testing?.viewOpen &&
        typeof testingModule?.closeTestingView === "function"
    ) {
        testingModule.closeTestingView();
    }

    // Close the EXPORT view before switching to another top-level section.
    if (
        typeof exportModule?.isExportViewOpen === "function" &&
        exportModule.isExportViewOpen()
    ) {
        exportModule.closeExportView();
    }

    const detailIsOpen =
        state.learning.mode &&
        elements.learningDetailView?.style.display !== "none" &&
        state.learning.selectedTradeId !== null;

    if (!detailIsOpen) {
        return false;
    }

    // Cancel active drag, drawing and picker interactions.
    // Close the current trade detail using the existing cleanup.
    closeLearningTradeDetail();

    // Remove any remaining active geometry and redraw the chart.
    renderLearningGeometry();
    requestOverlayRender();

    return true;
}

function setSidebarIcon(source) {
    const image = elements.sidebarToggle?.querySelector("img");

    if (image) {
        image.src = source;
    }
}

function handleSidebarToggle() {
    const sidebar = elements.sidebar;

    if (!sidebar || !elements.sidebarToggle) {
        return;
    }

    if (
        isMobileTouchDevice() &&
        sidebar.classList.contains("collapsed")
    ) {
        sidebar.classList.remove("collapsed");
        setSidebarIcon(state.learning.mode ? "images/left.png" : "images/right.png");
        return;
    }

    // Close EXPORT before collapsing or changing the sidebar view.
    if (
        typeof exportModule?.isExportViewOpen === "function" &&
        exportModule.isExportViewOpen()
    ) {
        exportModule.closeExportView();
        return;
    }

    if (state.learning.mode) {

        // TESTING -> CORE
        if (
            state.testing?.viewOpen &&
            typeof testingModule?.closeTestingView === "function"
        ) {
            testingModule.closeTestingView();
            return;
        }

        // DETAIL -> LEARNING LIST
        if (elements.learningDetailView?.style.display !== "none") {
            closeLearningDetailBeforeNavigation();
            return;
        }

        // LEARNING LIST -> CORE
        if (elements.learningListView?.style.display !== "none") {
            openLearningMode();
            return;
        }

        // CORE -> RESULTS
        closeLearningMode();
        return;
    }

    sidebar.classList.toggle("collapsed");
    setSidebarIcon(
        sidebar.classList.contains("collapsed")
            ? "images/left.png"
            : "images/right.png"
    );
}


// ============================================================================
// USER INTERFACE EVENTS
// ============================================================================

function initializeUIEvents() {
    if (uiController) {
        uiController.abort();
    }

    uiController = new AbortController();

    // =====================================================
    // CHART HISTORY SLIDER EVENTS
    // =====================================================

    bindEvent(
        elements.chartNavigationSlider,
        "pointerdown",
        showChartNavigationBubble
    );

    bindEvent(
        elements.chartNavigationSlider,
        "focus",
        showChartNavigationBubble
    );

    bindEvent(
        elements.chartNavigationSlider,
        "input",
        event => {
            chartNavigationBubbleActive = true;

            moveChartToNavigationPercent(
                event.target.value
            );
        }
    );

    bindEvent(
        elements.chartNavigationSlider,
        "blur",
        hideChartNavigationBubble
    );

    bindEvent(
        window,
        "pointerup",
        hideChartNavigationBubble
    );

    bindEvent(
        window,
        "pointercancel",
        hideChartNavigationBubble
    );

    bindEvent(elements.trainingButton, "click", handleTraining);
    bindEvent(
        elements.tradeSourceToggle,
        "click",
        handleTradeSourceToggle
    );
    bindEvent(elements.marketSelect, "change", handleMarketChange);
    bindEvent(elements.timeframeSelect, "change", handleTimeframeChange);
    bindEvent(elements.updateDataButton, "click", handleUpdateData);
    bindEvent(elements.manualAnalysisButton, "click", handleManualAnalysis);
    bindEvent(elements.sidebarToggle, "click", handleSidebarToggle);

    // Close EXPORT before opening another CORE view.
    for (const navigationButton of [
        elements.openTestingViewButton,
        elements.learningButton
    ]) {
        bindEvent(
            navigationButton,
            "click",
            () => {
                if (
                    typeof exportModule?.isExportViewOpen === "function" &&
                    exportModule.isExportViewOpen()
                ) {
                    exportModule.closeExportView();
                }
            },
            { capture: true }
        );
    }

    // Close active Learning EDIT before switching top-level views.
    // Capture phase runs before the existing Learning module handlers.
    bindEvent(
        elements.resultsTabButton,
        "click",
        closeLearningDetailBeforeNavigation,
        { capture: true }
    );

    bindEvent(
        elements.learningTabButton,
        "click",
        closeLearningDetailBeforeNavigation,
        { capture: true }
    );

    for (const id of [
        "showLevels",
        "showWinningTrades",
        "showLosingTrades",
        "showManualSetups"
    ]) {
        bindEvent(elements[id], "click", () => {
            elements[id].classList.toggle("active");
            requestOverlayRender();
        });
    }

    bindEvent(elements.logoutButton, "click", () => {
        const dashboardUrl = window.SPECTLINE_DASHBOARD_URL ||
            "https://www.spectline.com/dashboard";
        window.location.href = dashboardUrl;
    });

    syncTradeSourceControl();
    syncTradeSourceContext(state.chart.lastData);
}


// ============================================================================
// TESTING MODULE INITIALIZATION
// ============================================================================

async function initializeTestingModule() {
    if (testingModule) {
        return true;
    }

    if (testingModuleLoadPromise) {
        return testingModuleLoadPromise;
    }

    testingModuleLoadPromise = (async () => {
        try {
            const module = await import("./testing.js");
            const initializedTesting = module.initializeTesting({
                
                getMarket: () => (
                    elements.marketSelect?.value ||
                    state.chart.lastData?.symbol ||
                    state.testing?.market ||
                    ""
                ),

                isChartReady: () => (
                    state.chart.lastData?.ready === true &&
                    !state.chart.pendingSessionId &&
                    !trainingRequestPending &&
                    !state.analysis.manualAnalysisActive
                ),

                onMarketChange: market => {
                    const hasMarketOption = Array.from(
                        elements.marketSelect?.options || []
                    ).some(option => option.value === market);

                    if (!hasMarketOption || !elements.marketSelect) {
                        return false;
                    }

                    elements.marketSelect.value = market;

                    return handleMarketChange();
                },

                onViewChange: () => {
                    requestOverlayRender();
                },

                onSnapshot: () => {
                    requestOverlayRender();
                }
            });

            if (!initializedTesting) {
                throw new Error("TESTING module could not initialize its required HTML elements.");
            }

            testingModule = module;
            testingModuleLoadError = null;

            if (state.chart.lastData) {
                testingModule.handleTestingMessage(state.chart.lastData);
            }

            return true;
        } catch (error) {
            testingModuleLoadError = error;
            testingModule = null;
            console.error("TESTING module could not be loaded:", error);
            setStatus("TESTING module is unavailable. The backend must allow the testing.js frontend module.");
            return false;
        } finally {
            testingModuleLoadPromise = null;
        }
    })();

    return testingModuleLoadPromise;
}

// ============================================================================
// EXPORT MODULE INITIALIZATION
// ============================================================================

async function initializeExportModule() {
    if (exportModule) {
        return true;
    }

    if (exportModuleLoadPromise) {
        return exportModuleLoadPromise;
    }

    exportModuleLoadPromise = (async () => {
        try {
            const module = await import("./export.js");

            const initializedExport = module.initializeExport({
                getMarket: () => (
                    elements.marketSelect?.value ||
                    state.chart.lastData?.symbol ||
                    state.testing?.market ||
                    ""
                ),

                onViewChange: () => {
                    requestOverlayRender();
                }
            });

            if (!initializedExport) {
                throw new Error(
                    "EXPORT module could not initialize its required HTML elements."
                );
            }

            exportModule = module;
            exportModuleLoadError = null;

            if (state.chart.lastData) {
                exportModule.handleExportMessage(state.chart.lastData);
            }

            return true;

        } catch (error) {
            exportModuleLoadError = error;
            exportModule = null;

            console.error(
                "EXPORT module could not be loaded:",
                error
            );

            setStatus(
                "EXPORT is unavailable. Check export.js and the EXPORT HTML elements."
            );

            return false;

        } finally {
            exportModuleLoadPromise = null;
        }
    })();

    return exportModuleLoadPromise;
}


// ============================================================================
// MODULE INITIALIZATION
// ============================================================================

function initializeChartModule() {
    const chart = initializeChart({
        overlay: elements.overlay,
        onViewChange: requestOverlayRender,
        onViewportChange: range => {
            sendSocketAction("viewport", range);
        }
    });

    // Synchronize the slider whenever the chart moves.
    if (
        chart &&
        !chartNavigationSyncBound
    ) {
        chart.timeScale().subscribeVisibleLogicalRangeChange(() => {
            syncChartNavigationFromChart();
        });

        chartNavigationSyncBound = true;
    }

    // Set the initial slider position.
    syncChartNavigationFromChart();
}

function initializeResultsModule() {
    initializeResults({
        overlay: elements.overlay
    });
}

function initializeGeometryModule() {
    initializeGeometry({
        overlay: elements.overlay,
        onGeometryChange: () => {
            renderLearningGeometry();
            updateLearningGeometrySummary();
            requestOverlayRender();
        }
    });
}

function initializeLearningModule() {
    initializeLearning({
        onSendAction: payload => sendSocketMessage(payload),
        onEnsureGeometry: trade => ensureLearningTrade(trade),
        onRenderGeometry: () => {
            renderLearningGeometry();
            requestOverlayRender();
        },
        onUpdateGeometrySummary: updateLearningGeometrySummary,
        onSetGeometryTool: (tool, zoneType) => {
            setGeometryTool(tool, zoneType);
        },

        onCancelInteraction: cancelActiveGesture
    });
}

function initializeGesturesModule() {
    initializeGestures({
        container: elements.chart,
        panel: elements["chart-panel"] || elements.chart,
        overlay: elements.overlay,
        onRenderOverlay: requestOverlayRender
    });
}

function initializeSocketModule() {
    initializeSocket({
        launchTicket: state.app.launchTicket,
        handlers: {
            onStatusChange: status => {
                if (exportModule && state.chart.lastData) {
                    exportModule.handleExportMessage(state.chart.lastData);
                }
                if (status === "connected") {
                    const unavailableModules = [];

                if (testingModuleLoadError) {
                    unavailableModules.push("TESTING");
                }

                if (exportModuleLoadError) {
                    unavailableModules.push("EXPORT");
                }

                setStatus(
                    unavailableModules.length
                        ? `Connected. ${unavailableModules.join(" and ")} module initialization failed.`
                        : "Connected"
                );
                    if (testingModule && state.chart.lastData) {
                        testingModule.handleTestingMessage(state.chart.lastData);
                    }
                } else if (status === "connecting") {
                    setStatus("Connecting to backend...");
                } else if (status === "reconnecting") {
                    setStatus("Reconnecting to backend...");
                } else if (status === "disconnected") {
                    setStatus("Disconnected");
                    if (testingModule && state.chart.lastData) {
                        testingModule.handleTestingMessage(state.chart.lastData);
                    }
                } else if (status === "error") {
                    setStatus("Connection error");
                }
            },
            onData: processBackendData,
            onManualAnalysisUpdate: updateManualAnalysisButton,
            onAnalysisFinished: handleAnalysisFinished,

            onLearningTrades: trades => {

                const updated = setLearningTrades(trades);

                if (updated) {
                    learningTradesInitialized = true;
                    requestOverlayRender();
                }
            },
            onLearningDataRefresh: data => {
                processBackendData(data);
            },
            onProtocolError: error => {
                console.error("WebSocket protocol error:", error);
            }
        }
    });
}

export async function initializeApp() {
    if (initialized) {
        return true;
    }

    if (initializationPromise) {
        return initializationPromise;
    }

    initializationPromise = (async () => {
        try {
            if (!cacheElements()) {
                console.error('Application initialization failed: required "#chart" or "#overlay" element is missing.');
                return false;
            }

            // Initialize the shared display toolbar relocation.
            initializeDisplayFiltersRelocation();

            readLaunchTicket();

            initializeChartModule();
            initializeResultsModule();
            initializeGeometryModule();
            initializeLearningModule();
            initializeGesturesModule();
            initializeUIEvents();

            await initializeTestingModule();
            await initializeExportModule();

            await loadWebMode();
            initializeSocketModule();

            initialized = true;
            return true;
        } catch (error) {
            console.error("Application initialization failed:", error);
            destroyApp();
            return false;
        } finally {
            initializationPromise = null;
        }
    })();

    return initializationPromise;
}


// ============================================================================
// MODULE CLEANUP
// ============================================================================

export function destroyApp() {
    if (displayFiltersObserver) {
        displayFiltersObserver.disconnect();
        displayFiltersObserver = null;
    }

    // Always restore the toolbar before destroying the application.
    restoreDisplayFiltersHome();

    updateDataRequestPending = false;
    updateDataRequestId = null;
    updateDataLastTerminalRequestId = null;

    if (elements.updateDataButton) {
        elements.updateDataButton.disabled = false;
        elements.updateDataButton.textContent = "UPDATE DATA";
    }

    if (uiController) {
        uiController.abort();
        uiController = null;
    }

    if (overlayFrame !== null) {
        cancelAnimationFrame(overlayFrame);
        overlayFrame = null;
    }

    updateDataRequestPending = false;

    if (elements.updateDataButton) {
        elements.updateDataButton.disabled = false;
    }

    cancelActiveGesture();
    destroyGestures();
    destroyLearning();
    destroyGeometry();

    if (exportModule && typeof exportModule.destroyExport === "function") {
        exportModule.destroyExport();
    }

    exportModule = null;
    exportModuleLoadPromise = null;
    exportModuleLoadError = null;
    
    if (testingModule && typeof testingModule.destroyTesting === "function") {
        testingModule.destroyTesting();
    }
    testingModule = null;
    testingModuleLoadPromise = null;
    testingModuleLoadError = null;
    destroySocket();

    learningTradesInitialized = false;
    initialized = false;
    return true;
}


// ============================================================================
// APPLICATION STARTUP
// ============================================================================

function startApplication() {
    initializeApp();
}

if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", startApplication, { once: true });
} else {
    startApplication();
}

import { state } from "./state.js";
import { priceCoord } from "./chart.js";


// ============================================================================
// MODULE STATE
// ============================================================================

const elements = {
    overlay: null,
    resultsContext: null,
    startingBalance: null,
    finalBalance: null,
    totalReturn: null,
    blockedTrades: null,
    winningTrades: null,
    losingTrades: null,
    maxWinStreak: null,
    maxLossStreak: null,
    winningPercentage: null,
    losingPercentage: null
};


// ============================================================================
// INTERNAL HELPERS
// ============================================================================

function getElement(id) {
    return document.getElementById(id);
}

function getOverlay() {
    if (!elements.overlay) {
        elements.overlay = getElement("overlay");
    }

    return elements.overlay;
}

function setText(element, value) {
    if (element) {
        element.textContent = String(value);
    }
}

function toFiniteNumber(value, fallback = null) {
    if (
        value === null ||
        value === undefined ||
        value === ""
    ) {
        return fallback;
    }

    const number = Number(value);

    return Number.isFinite(number)
        ? number
        : fallback;
}

function firstFiniteValue(...values) {
    for (const value of values) {
        const number = toFiniteNumber(value);

        if (number !== null) {
            return number;
        }
    }

    return null;
}

function normalizeTradeResult(trade = {}) {
    const rawResult = String(trade.result ?? trade.status ?? "")
        .trim()
        .toUpperCase();
    const rawOutcome = String(trade.actual_outcome ?? trade.exit_reason ?? "")
        .trim()
        .toUpperCase();
    const realizedR = toFiniteNumber(trade.realized_r);

    if (["WIN", "LOSS", "AMBIGUOUS", "BREAKEVEN"].includes(rawResult)) {
        return rawResult;
    }

    if (["BE", "BREAK_EVEN", "BREAK EVEN"].includes(rawResult)) {
        return "BREAKEVEN";
    }

    if (rawOutcome === "TP") {
        return "WIN";
    }

    if (rawOutcome === "SL") {
        return "LOSS";
    }

    if (rawOutcome === "AMBIGUOUS") {
        return "AMBIGUOUS";
    }

    if (rawOutcome === "BE" || rawOutcome === "BREAKEVEN") {
        return "BREAKEVEN";
    }

    if (rawOutcome === "PROTECTED_SL" && realizedR !== null) {
        if (realizedR > 1e-12) return "WIN";
        if (realizedR < -1e-12) return "LOSS";
        return "BREAKEVEN";
    }

    return null;
}

function hasCompletedAt(trade = {}) {
    return firstFiniteValue(
        trade.closed_at,
        trade.end_time,
        trade.exit_time,
        trade.trade_geometry?.end_time,
        trade.setup_snapshot?.trade_geometry?.end_time
    ) !== null;
}

function filterCompletedAiTrades(trades = []) {
    if (!Array.isArray(trades)) {
        return [];
    }

    return trades.filter(trade => {
        if (!trade || typeof trade !== "object") {
            return false;
        }

        const result = normalizeTradeResult(trade);
        return (result === "WIN" || result === "LOSS") && hasCompletedAt(trade);
    });
}

function clearLegacyTradeOverlays() {
    const overlay = getOverlay();

    if (!overlay) {
        return;
    }

    overlay.querySelectorAll(
        ".trade-box, .setup-line, .setup-point, .setup-label, .setup-level-highlight"
    ).forEach(element => element.remove());
}

function clearLegacyTradeDetailPanel() {
    const panel = getElement("tradeDetailPanel");

    if (!panel) {
        return;
    }

    panel.classList.remove("visible");
    panel.innerHTML = "";
}


// ============================================================================
// MODULE INITIALIZATION
// ============================================================================

export function initializeResults({ overlay = null } = {}) {
    elements.overlay = overlay || getElement("overlay");
    elements.resultsContext = getElement("resultsContext");
    elements.startingBalance = getElement("startingBalance");
    elements.finalBalance = getElement("finalBalance");
    elements.totalReturn = getElement("totalReturn");
    elements.blockedTrades = getElement("blockedTrades");
    elements.winningTrades = getElement("winningTrades");
    elements.losingTrades = getElement("losingTrades");
    elements.maxWinStreak = getElement("maxWinStreak");
    elements.maxLossStreak = getElement("maxLossStreak");
    elements.winningPercentage = getElement("winningPercentage");
    elements.losingPercentage = getElement("losingPercentage");

    return Boolean(elements.overlay);
}


// ============================================================================
// RESULTS AND STATISTICS
// ============================================================================

function normalizeDisplaySource(value) {
    const source = String(value ?? "").trim().toLowerCase();

    if (source === "manual") return "manual";
    if (["ai", "testing", "test", "model"].includes(source)) return "ai";

    return null;
}

function getActiveDisplaySource(data = {}) {
    return (
        normalizeDisplaySource(data.trade_display_source) ||
        normalizeDisplaySource(state.tradeDisplay?.source) ||
        normalizeDisplaySource(data.results_source) ||
        "ai"
    );
}

function getSourceResultSnapshot(data = {}, source = "ai") {
    if (source === "manual") {
        if (Object.prototype.hasOwnProperty.call(data, "manual_analysis_results")) {
            return data.manual_analysis_results && typeof data.manual_analysis_results === "object"
                ? data.manual_analysis_results
                : {};
        }

        return state.tradeDisplay?.manualResults && typeof state.tradeDisplay.manualResults === "object"
            ? state.tradeDisplay.manualResults
            : {};
    }

    if (Object.prototype.hasOwnProperty.call(data, "testing_analysis_results")) {
        return data.testing_analysis_results && typeof data.testing_analysis_results === "object"
            ? data.testing_analysis_results
            : {};
    }

    if (Object.prototype.hasOwnProperty.call(data, "ai_analysis_results")) {
        return data.ai_analysis_results && typeof data.ai_analysis_results === "object"
            ? data.ai_analysis_results
            : {};
    }

    return state.tradeDisplay?.aiResults && typeof state.tradeDisplay.aiResults === "object"
        ? state.tradeDisplay.aiResults
        : {};
}

function normalizeModelFilename(value) {
    return String(value ?? "")
        .replace(/\\/g, "/")
        .split("/")
        .pop()
        .trim()
        .toLowerCase();
}

function resultSnapshotMatchesContext(summary, data = {}, source = "ai") {
    if (!summary || typeof summary !== "object") {
        return false;
    }

    const currentSymbol = String(data.symbol ?? "").trim().toUpperCase();
    const summarySymbol = String(summary.symbol ?? summary.market ?? "").trim().toUpperCase();

    if (currentSymbol && summarySymbol && currentSymbol !== summarySymbol) {
        return false;
    }

    const currentTimeframe = String(data.timeframe ?? "").trim().toUpperCase();
    const summaryTimeframe = String(summary.timeframe ?? "").trim().toUpperCase();

    if (currentTimeframe && summaryTimeframe && currentTimeframe !== summaryTimeframe) {
        return false;
    }

    if (source === "ai") {
        const expectedModel = normalizeModelFilename(
            data.selected_model_filename ??
            data.active_model_filename ??
            state.testing?.selectedModelFilename ??
            state.tradeDisplay?.activeModelFilename
        );
        const resultModel = normalizeModelFilename(summary.model_filename);

        if (expectedModel && resultModel !== expectedModel) {
            return false;
        }

        const expectedRunId = String(
            data.testing_run_id ?? state.testing?.runId ?? ""
        ).trim();
        const resultRunId = String(summary.run_id ?? "").trim();

        if (expectedRunId && expectedRunId !== resultRunId) {
            return false;
        }
    }

    return true;
}

function sortTradesChronologically(trades) {
    return trades
        .map((trade, index) => ({ trade, index }))
        .sort((left, right) => {
            const leftTime = firstFiniteValue(
                left.trade?.closed_at,
                left.trade?.end_time,
                left.trade?.opened_at,
                left.trade?.entry_time
            );
            const rightTime = firstFiniteValue(
                right.trade?.closed_at,
                right.trade?.end_time,
                right.trade?.opened_at,
                right.trade?.entry_time
            );

            if (leftTime === null || rightTime === null || leftTime === rightTime) {
                return left.index - right.index;
            }

            return leftTime - rightTime;
        })
        .map(item => item.trade);
}

export function updateTradeStats(trades = [], summary = {}, {
    source = "manual",
    hasTradeList = true
} = {}) {
    const safeTrades = Array.isArray(trades) ? trades : [];
    const orderedTrades = sortTradesChronologically(safeTrades);

    const computed = {
        winning: 0,
        losing: 0,
        breakeven: 0,
        ambiguous: 0,
        open: 0
    };

    let maxWinStreak = 0;
    let maxLossStreak = 0;
    let winStreak = 0;
    let lossStreak = 0;

    for (const rawTrade of orderedTrades) {
        const result = normalizeTradeResult(rawTrade || {});

        if (result === "WIN") {
            computed.winning++;
            winStreak++;
            lossStreak = 0;
            maxWinStreak = Math.max(maxWinStreak, winStreak);
        } else if (result === "LOSS") {
            computed.losing++;
            lossStreak++;
            winStreak = 0;
            maxLossStreak = Math.max(maxLossStreak, lossStreak);
        } else if (result === "BREAKEVEN") {
            computed.breakeven++;
            winStreak = 0;
            lossStreak = 0;
        } else if (result === "AMBIGUOUS") {
            computed.ambiguous++;
            winStreak = 0;
            lossStreak = 0;
        } else {
            computed.open++;
        }
    }

    const summaryNumber = (key, fallback) => {
        const value = toFiniteNumber(summary?.[key]);
        return value === null ? fallback : Math.max(0, value);
    };

    const isAiSource = source === "ai";
    const canUseSummaryCounts = !isAiSource || !hasTradeList;

    const winning = canUseSummaryCounts
        ? summaryNumber("winning_trades", computed.winning)
        : computed.winning;
    const losing = canUseSummaryCounts
        ? summaryNumber("losing_trades", computed.losing)
        : computed.losing;
    const breakeven = isAiSource
        ? 0
        : summaryNumber("breakeven_trades", computed.breakeven);
    const total = winning + losing + breakeven;

    const winningPercentageValue = toFiniteNumber(summary?.winning_percentage);
    const losingPercentageValue = toFiniteNumber(summary?.losing_percentage);

    const winningPercentage = winningPercentageValue === null || isAiSource
        ? (total > 0 ? (winning / total) * 100 : 0)
        : Math.max(0, Math.min(100, winningPercentageValue));

    const losingPercentage = losingPercentageValue === null || isAiSource
        ? (total > 0 ? (losing / total) * 100 : 0)
        : Math.max(0, Math.min(100, losingPercentageValue));

    setText(elements.winningTrades, winning);
    setText(elements.losingTrades, losing);
    setText(elements.maxWinStreak, maxWinStreak);
    setText(elements.maxLossStreak, maxLossStreak);
    setText(elements.winningPercentage, `${winningPercentage.toFixed(2)}%`);
    setText(elements.losingPercentage, `${losingPercentage.toFixed(2)}%`);

    return {
        winning,
        losing,
        breakeven,
        ambiguous: isAiSource ? 0 : summaryNumber("ambiguous_trades", computed.ambiguous),
        open: isAiSource ? 0 : summaryNumber("open_trades", computed.open),
        total,
        maxWinStreak,
        maxLossStreak,
        winningPercentage,
        losingPercentage
    };
}

export function updateResultsContext(data = {}) {
    if (!elements.resultsContext) {
        elements.resultsContext = getElement("resultsContext");
    }

    if (!elements.resultsContext) {
        return;
    }

    const symbol = String(data?.symbol || "").toUpperCase();
    const timeframe = String(data?.timeframe || "").toUpperCase();
    const source = getActiveDisplaySource(data);
    const resultType = source === "manual" ? "MANUAL" : "TESTING";

    elements.resultsContext.textContent = `${symbol}, ${timeframe}, ${resultType}`;
}

export function updateResultSummary(data = {}) {
    const source = getActiveDisplaySource(data);
    let resultSnapshot = getSourceResultSnapshot(data, source);
    const resultSnapshotMatches = resultSnapshotMatchesContext(
        resultSnapshot,
        data,
        source
    );

    if (!resultSnapshotMatches) {
        resultSnapshot = {};
    }

    const resultSource = String(data?.results_source ?? "").trim().toLowerCase();
    const hasSelectedTopLevelFallback = resultSnapshotMatches && (
        (source === "manual" && resultSource === "manual") ||
        (source === "ai" && ["testing", "ai"].includes(resultSource))
    );

    const startingBalance = toFiniteNumber(
        resultSnapshot.starting_balance,
        hasSelectedTopLevelFallback
            ? toFiniteNumber(data.starting_balance, 100000)
            : 100000
    );

    const finalBalance = toFiniteNumber(
        resultSnapshot.final_balance,
        hasSelectedTopLevelFallback
            ? toFiniteNumber(data.final_balance, startingBalance)
            : startingBalance
    );

    const totalReturnValue = toFiniteNumber(
        resultSnapshot.total_return,
        hasSelectedTopLevelFallback
            ? toFiniteNumber(data.total_return, 0)
            : null
    );
    const totalReturn = totalReturnValue === null
        ? (startingBalance > 0
            ? ((finalBalance - startingBalance) / startingBalance) * 100
            : 0)
        : totalReturnValue;

    const blockedTrades = source === "manual"
        ? toFiniteNumber(
            resultSnapshot.blocked_trades,
            hasSelectedTopLevelFallback ? toFiniteNumber(data.blocked_trades, 0) : 0
        )
        : 0;

    const hasTradeList = Array.isArray(resultSnapshot.trades) || (
        !Object.prototype.hasOwnProperty.call(resultSnapshot, "trades") &&
        hasSelectedTopLevelFallback &&
        Array.isArray(data.trades)
    );

    let resultTrades = Array.isArray(resultSnapshot.trades)
        ? resultSnapshot.trades
        : [];

    if (!Object.prototype.hasOwnProperty.call(resultSnapshot, "trades") && hasSelectedTopLevelFallback) {
        resultTrades = Array.isArray(data.trades) ? data.trades : [];
    }

    if (source === "ai") {
        resultTrades = filterCompletedAiTrades(resultTrades);
    }

    setText(
        elements.startingBalance,
        `${startingBalance.toLocaleString("sk-SK", { maximumFractionDigits: 2 })} €`
    );

    setText(
        elements.finalBalance,
        `${finalBalance.toLocaleString("sk-SK", { maximumFractionDigits: 2 })} €`
    );

    setText(
        elements.totalReturn,
        `${totalReturn >= 0 ? "+" : ""}${totalReturn.toFixed(2)}%`
    );

    setText(elements.blockedTrades, blockedTrades);

    updateTradeStats(resultTrades, resultSnapshot, {
        source,
        hasTradeList
    });

    return resultTrades;
}


// ============================================================================
// LEGACY TRADE DETAIL COMPATIBILITY
// ============================================================================

export function setTradeDetailRequestHandler() {
    return false;
}

export function renderTradeDetailPanel() {
    clearLegacyTradeDetailPanel();
    return false;
}

export function setSelectedTradeDetail() {
    if (state.results) {
        state.results.selectedTradeId = null;
        state.results.selectedTradeDetail = null;
    }

    clearLegacyTradeDetailPanel();
    clearLegacyTradeOverlays();
    return false;
}

export function renderSelectedTradeSetup() {
    clearLegacyTradeOverlays();
    return false;
}

export function closeTradeDetail() {
    if (state.results) {
        state.results.selectedTradeId = null;
        state.results.selectedTradeDetail = null;
    }

    clearLegacyTradeDetailPanel();
    clearLegacyTradeOverlays();
}


// ============================================================================
// RESULTS OVERLAY
// ============================================================================

function addMarketLevel(zone) {
    if (
        !zone ||
        zone.low === null ||
        zone.low === undefined ||
        zone.high === null ||
        zone.high === undefined
    ) {
        return;
    }

    const overlay = getOverlay();

    if (!overlay) {
        return;
    }

    const low = toFiniteNumber(zone.low);
    const high = toFiniteNumber(zone.high);

    if (low === null || high === null) {
        return;
    }

    const levelPrice = (low + high) / 2;
    const y = priceCoord(levelPrice);

    if (y === null) {
        return;
    }

    const element = document.createElement("div");
    element.className = "sr-zone";
    element.style.top = `${y}px`;
    element.style.height = "1px";

    const label = document.createElement("div");
    label.className = "sr-label";
    label.textContent = `S/R ${levelPrice.toFixed(5)} | ${zone.touches ?? 0} touches`;

    element.appendChild(label);
    overlay.appendChild(element);
}

export function renderResultsOverlay(data = state.chart.lastData, {
    showLevels = false
} = {}) {
    const overlay = getOverlay();

    if (!overlay) {
        return false;
    }

    clearLegacyTradeOverlays();
    overlay.querySelectorAll(".sr-zone").forEach(element => element.remove());

    if (!data?.ready) {
        return false;
    }

    if (showLevels && Array.isArray(data.levels)) {
        data.levels.forEach(addMarketLevel);
    }

    return true;
}

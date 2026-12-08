
// ============================================================================
// IMPORTS
// ============================================================================

import { state } from "./state.js";


// ============================================================================
// MODULE CONFIGURATION
// ============================================================================

const DEFAULT_RECONNECT_DELAY_MS = 1500;
const DEFAULT_SOCKET_PATH = "/ws";

const COMPLETED_ANALYSIS_PHASES = new Set([
    "training_completed",
    "training_completed_draft",
    "testing_completed",
    "training_error",
    "testing_error",
    "manual_analysis_completed",
    "manual_analysis_error"
]);

const LEARNING_ACTIONS = new Set([
    "loaded",
    "saved",
    "deleted"
]);

const DEFAULT_CALLBACKS = Object.freeze({
    onStatusChange: null,
    onOpen: null,
    onClose: null,
    onError: null,
    onReconnectScheduled: null,
    onMessage: null,
    onData: null,
    onManualAnalysisUpdate: null,
    onAnalysisFinished: null,
    onTradeDetail: null,
    onTradeDetailError: null,
    onLearningTrades: null,
    onLearningDataRefresh: null,
    onTestingUpdate: null,
    onTradeDisplayUpdate: null,
    onProtocolError: null
});


// ============================================================================
// MODULE STATE
// ============================================================================

let socketOptions = {
    url: null,
    baseUrl: null,
    path: DEFAULT_SOCKET_PATH,
    launchTicket: null,
    reconnectDelayMs: DEFAULT_RECONNECT_DELAY_MS,
    autoConnect: true
};

let callbacks = { ...DEFAULT_CALLBACKS };

let reconnectTimer = null;
let reconnectAttempts = 0;
let connectionGeneration = 0;
let reconnectEnabled = false;
let connectionStatus = "idle";


// ============================================================================
// INTERNAL HELPERS
// ============================================================================

function isFunction(value) {
    return typeof value === "function";
}

function invokeCallback(name, ...args) {
    const callback = callbacks[name];

    if (!isFunction(callback)) {
        return undefined;
    }

    try {
        return callback(...args);
    } catch (error) {
        console.error(`Socket callback "${name}" failed:`, error);
        return undefined;
    }
}

function setConnectionStatus(status, details = null) {
    connectionStatus = status;
    invokeCallback("onStatusChange", status, details);
}

function clearReconnectTimer() {
    if (reconnectTimer !== null) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
    }
}

function getLaunchTicket() {
    if (
        socketOptions.launchTicket !== null &&
        socketOptions.launchTicket !== undefined
    ) {
        return String(socketOptions.launchTicket);
    }

    if (
        state.app?.launchTicket !== null &&
        state.app?.launchTicket !== undefined
    ) {
        return String(state.app.launchTicket);
    }

    if (typeof window !== "undefined") {
        try {
            return new URLSearchParams(
                window.location.hash.slice(1)
            ).get("ticket") || "";
        } catch (error) {
            console.warn("Launch ticket could not be read:", error);
        }
    }

    return "";
}

function normalizeWebSocketProtocol(url) {
    if (url.protocol === "https:") {
        url.protocol = "wss:";
    } else if (url.protocol === "http:") {
        url.protocol = "ws:";
    }

    if (url.protocol !== "ws:" && url.protocol !== "wss:") {
        throw new Error(`Unsupported WebSocket protocol: ${url.protocol}`);
    }

    return url;
}

function buildSocketUrl() {
    if (typeof window === "undefined" || !window.location) {
        throw new Error("WebSocket connection requires a browser location.");
    }

    let socketUrl;

    if (socketOptions.url) {
        socketUrl = new URL(
            socketOptions.url,
            window.location.href
        );
    } else {
        let backendBase = socketOptions.baseUrl;

        if (!backendBase) {
            backendBase = window.location.protocol === "file:"
                ? "http://127.0.0.1:8000"
                : `${window.location.protocol}//${window.location.host}`;
        }

        socketUrl = new URL(backendBase, window.location.href);
        normalizeWebSocketProtocol(socketUrl);

        socketUrl.pathname = socketOptions.path.startsWith("/")
            ? socketOptions.path
            : `/${socketOptions.path}`;
    }

    normalizeWebSocketProtocol(socketUrl);
    socketUrl.searchParams.set("ticket", getLaunchTicket());

    return socketUrl.toString();
}

function isCurrentConnection(socket, generation) {
    return (
        state.connection.socket === socket &&
        connectionGeneration === generation
    );
}

function isAnalysisFinished(data, testingFinished = false) {
    if (testingFinished) {
        return true;
    }

    const phase = String(data?.analysis_phase || "").toLowerCase();
    const testingPhase = String(data?.testing_analysis_phase || "").toLowerCase();

    return (
        COMPLETED_ANALYSIS_PHASES.has(phase) ||
        COMPLETED_ANALYSIS_PHASES.has(testingPhase)
    );
}

function isLearningTradesMessage(data) {
    return (
        LEARNING_ACTIONS.has(String(data?.learning_action || "")) &&
        Array.isArray(data?.learning_trades)
    );
}

function hasOwn(object, key) {
    return Object.prototype.hasOwnProperty.call(object, key);
}

function isPlainObject(value) {
    return Boolean(
        value &&
        typeof value === "object" &&
        !Array.isArray(value)
    );
}

function clampProgress(value) {
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) {
        return 0;
    }
    return Math.max(0, Math.min(100, Math.round(numeric)));
}

function normalizeTradeDisplaySource(value) {
    const source = String(value || "").trim().toLowerCase();
    if (source === "manual") {
        return "manual";
    }
    if (source === "ai" || source === "testing") {
        return "ai";
    }
    return null;
}


// ============================================================================
// TESTING STATE SYNCHRONIZATION
// ============================================================================

function syncTestingState(data) {
    const testing = state.testing;

    if (!testing || !isPlainObject(data)) {
        return { updated: false, finished: false };
    }

    const previousStatus = String(testing.analysisStatus || "idle").toLowerCase();
    const previousCompleted = Boolean(testing.analysisCompleted);
    let updated = false;

    const modelList = Array.isArray(data.testing_models)
        ? data.testing_models
        : Array.isArray(data.available_models)
            ? data.available_models
            : null;

    if (modelList !== null) {
        testing.models = modelList.slice();
        testing.modelsLoading = false;
        testing.modelsError = null;
        if (hasOwn(data, "symbol")) {
            testing.modelsMarket = String(data.symbol || "").trim() || null;
        } else if (hasOwn(data, "testing_market")) {
            testing.modelsMarket = String(data.testing_market || "").trim() || null;
        }
        updated = true;
    }

    if (hasOwn(data, "selected_model_filename")) {
        testing.selectedModelFilename =
            typeof data.selected_model_filename === "string" && data.selected_model_filename.trim()
                ? data.selected_model_filename.trim()
                : null;
        updated = true;
    }

    if (hasOwn(data, "testing_model_version")) {
        testing.modelVersion = data.testing_model_version || null;
        updated = true;
    }

    if (hasOwn(data, "testing_analysis_status")) {
        testing.analysisStatus = String(data.testing_analysis_status || "idle").toLowerCase();
        updated = true;
    } else if (String(data.analysis_status || "").toLowerCase() === "testing") {
        testing.analysisStatus = "running";
        updated = true;
    }

    if (hasOwn(data, "testing_analysis_started")) {
        testing.analysisStarted = Boolean(data.testing_analysis_started);
        updated = true;
    }

    if (hasOwn(data, "testing_analysis_completed")) {
        testing.analysisCompleted = Boolean(data.testing_analysis_completed);
        updated = true;
    }

    if (hasOwn(data, "testing_analysis_phase")) {
        testing.analysisPhase = String(data.testing_analysis_phase || "idle").toLowerCase();
        updated = true;
    }

    if (hasOwn(data, "testing_analysis_progress")) {
        testing.progress = clampProgress(data.testing_analysis_progress);
        updated = true;
    } else if (hasOwn(data, "testing_progress")) {
        testing.progress = clampProgress(data.testing_progress);
        updated = true;
    }

    if (hasOwn(data, "testing_current_index")) {
        testing.currentIndex = Math.max(0, Number(data.testing_current_index) || 0);
        updated = true;
    }

    if (hasOwn(data, "testing_total_candles")) {
        testing.totalCandles = Math.max(0, Number(data.testing_total_candles) || 0);
        updated = true;
    }

    if (hasOwn(data, "testing_processed_candles")) {
        testing.processedCandles = Math.max(0, Number(data.testing_processed_candles) || 0);
        updated = true;
    }

    if (hasOwn(data, "testing_analysis_message")) {
        testing.message = String(data.testing_analysis_message || "");
        updated = true;
    }

    if (hasOwn(data, "testing_analysis_error")) {
        testing.error = data.testing_analysis_error
            ? String(data.testing_analysis_error)
            : null;
        updated = true;
    }

    if (hasOwn(data, "testing_run_id")) {
        testing.runId = data.testing_run_id || null;
        updated = true;
    }

    if (hasOwn(data, "testing_started_at")) {
        testing.startedAt = data.testing_started_at ?? null;
        updated = true;
    }

    if (hasOwn(data, "testing_completed_at")) {
        testing.completedAt = data.testing_completed_at ?? null;
        updated = true;
    }

    if (hasOwn(data, "testing_prediction_count")) {
        testing.predictionCount = Math.max(0, Number(data.testing_prediction_count) || 0);
        updated = true;
    }

    if (hasOwn(data, "testing_current_trades")) {
        testing.currentTrades = Array.isArray(data.testing_current_trades)
            ? data.testing_current_trades
            : [];
        updated = true;
    }

    const results = hasOwn(data, "testing_analysis_results")
        ? data.testing_analysis_results
        : hasOwn(data, "ai_analysis_results")
            ? data.ai_analysis_results
            : undefined;

    if (results !== undefined) {
        testing.results = isPlainObject(results) ? results : null;
        updated = true;
    }

    if (testing.analysisCompleted) {
        testing.progress = 100;
    }

    const nextStatus = String(testing.analysisStatus || "idle").toLowerCase();
    const isTerminal = (
        testing.analysisCompleted ||
        ["completed", "error", "paused", "cancelled", "canceled"].includes(nextStatus)
    );
    const wasTerminal = (
        previousCompleted ||
        ["completed", "error", "paused", "cancelled", "canceled"].includes(previousStatus)
    );

    return {
        updated,
        finished: Boolean(updated && isTerminal && !wasTerminal)
    };
}


// ============================================================================
// TRADE DISPLAY DATA
// ============================================================================

function syncTradeDisplayState(data) {
    const tradeDisplay = state.tradeDisplay;

    if (!tradeDisplay || !isPlainObject(data)) {
        return false;
    }

    let updated = false;

    // MANUAL SETUP trades
    if (Array.isArray(data.manual_trades)) {
        tradeDisplay.manualTrades = data.manual_trades;
        updated = true;
    } else if (Array.isArray(data.learning_trades)) {
        tradeDisplay.manualTrades = data.learning_trades;
        updated = true;
    }

    // AI SETUP trades
    if (Array.isArray(data.ai_trades)) {
        tradeDisplay.aiTrades = data.ai_trades;
        updated = true;
    }

    // Keep result-bar data isolated by trade source.
    if (hasOwn(data, "manual_analysis_results")) {
        tradeDisplay.manualResults = isPlainObject(data.manual_analysis_results)
            ? data.manual_analysis_results
            : null;
        updated = true;
    }

    const aiResults = hasOwn(data, "testing_analysis_results")
        ? data.testing_analysis_results
        : hasOwn(data, "ai_analysis_results")
            ? data.ai_analysis_results
            : undefined;

    if (aiResults !== undefined) {
        tradeDisplay.aiResults = isPlainObject(aiResults) ? aiResults : null;
        updated = true;
    }

    if (hasOwn(data, "trade_display_source")) {
        const source = normalizeTradeDisplaySource(data.trade_display_source);
        if (source) {
            tradeDisplay.source = source;
            updated = true;
        }
    }

    // Active AI model
    if (hasOwn(data, "active_model_filename")) {
        tradeDisplay.activeModelFilename =
            typeof data.active_model_filename === "string"
                ? data.active_model_filename
                : null;
        updated = true;
    }

    // Current chart data session
    if (hasOwn(data, "session_id")) {
        tradeDisplay.dataSessionId = data.session_id;
        updated = true;
    }

    return updated;
}


function handleTradeDetailMessage(data) {
    if (!data.success) {
        const error = data.error || "The backend could not load trade details.";

        console.error("Trade detail error:", error);
        invokeCallback("onTradeDetailError", data, error);
        return;
    }

    invokeCallback("onTradeDetail", data);
}

function handleLearningTradesMessage(data) {
    invokeCallback(
        "onLearningTrades",
        data.learning_trades,
        data
    );

    if (
        data.ready === true &&
        Array.isArray(data.h1) &&
        Array.isArray(data.line)
    ) {
        state.chart.lastData = data;
        invokeCallback("onLearningDataRefresh", data);
    }
}

function handleIncomingMessage(event) {
    let data;

    try {
        data = typeof event.data === "string"
            ? JSON.parse(event.data)
            : event.data;
    } catch (error) {
        console.error("Invalid JSON received from backend:", error);
        invokeCallback("onProtocolError", error, event);
        return;
    }

    if (!data || typeof data !== "object" || Array.isArray(data)) {
        const error = new Error("Backend message must be a JSON object.");
        invokeCallback("onProtocolError", error, event);
        return;
    }

    // Synchronize testing and trade-display state before frontend callbacks.
    const testingSync = syncTestingState(data);
    const tradeDisplayUpdated = syncTradeDisplayState(data);

    invokeCallback("onMessage", data, event);

    if (testingSync.updated) {
        invokeCallback("onTestingUpdate", state.testing, data, event);
    }

    if (tradeDisplayUpdated) {
        invokeCallback("onTradeDisplayUpdate", state.tradeDisplay, data, event);
    }

    invokeCallback("onManualAnalysisUpdate", data);

    if (isAnalysisFinished(data, testingSync.finished)) {
        invokeCallback("onAnalysisFinished", data);
    }

    if (data.type === "trade_detail") {
        handleTradeDetailMessage(data);
        return;
    }

    if (isLearningTradesMessage(data)) {
        handleLearningTradesMessage(data);
        return;
    }

    invokeCallback("onData", data);
}

function scheduleReconnect() {
    if (!reconnectEnabled || reconnectTimer !== null) {
        return;
    }

    const delay = Math.max(
        250,
        Number(socketOptions.reconnectDelayMs) || DEFAULT_RECONNECT_DELAY_MS
    );

    reconnectAttempts++;
    setConnectionStatus("reconnecting", {
        delay,
        attempt: reconnectAttempts
    });

    invokeCallback("onReconnectScheduled", {
        delay,
        attempt: reconnectAttempts
    });

    reconnectTimer = setTimeout(() => {
        reconnectTimer = null;

        if (reconnectEnabled) {
            connectSocket();
        }
    }, delay);
}

function closeCurrentSocket({ code = 1000, reason = "Client disconnect" } = {}) {
    const currentSocket = state.connection.socket;

    if (!currentSocket) {
        return;
    }

    state.connection.socket = null;
    connectionGeneration++;

    try {
        if (
            currentSocket.readyState === WebSocket.CONNECTING ||
            currentSocket.readyState === WebSocket.OPEN
        ) {
            currentSocket.close(code, reason);
        }
    } catch (error) {
        console.warn("WebSocket close failed:", error);
    }
}


// ============================================================================
// CONNECTION LIFECYCLE
// ============================================================================

export function initializeSocket({
    url = null,
    baseUrl = null,
    path = DEFAULT_SOCKET_PATH,
    launchTicket = null,
    reconnectDelayMs = DEFAULT_RECONNECT_DELAY_MS,
    autoConnect = true,
    handlers = {}
} = {}) {
    destroySocket();

    socketOptions = {
        url,
        baseUrl,
        path: String(path || DEFAULT_SOCKET_PATH),
        launchTicket,
        reconnectDelayMs: Number(reconnectDelayMs) || DEFAULT_RECONNECT_DELAY_MS,
        autoConnect: Boolean(autoConnect)
    };

    const validHandlers = handlers && typeof handlers === "object"
        ? Object.fromEntries(
            Object.entries(handlers).filter(([, handler]) => isFunction(handler))
        )
        : {};

    callbacks = {
        ...DEFAULT_CALLBACKS,
        ...validHandlers
    };

    reconnectEnabled = socketOptions.autoConnect;
    reconnectAttempts = 0;
    setConnectionStatus("idle");

    if (!socketOptions.autoConnect) {
        return null;
    }

    return connectSocket();
}

export function connectSocket() {
    if (typeof WebSocket === "undefined") {
        const error = new Error("WebSocket is not supported in this environment.");
        setConnectionStatus("error", error);
        invokeCallback("onError", error);
        return null;
    }

    const existingSocket = state.connection.socket;

    if (
        existingSocket &&
        (
            existingSocket.readyState === WebSocket.CONNECTING ||
            existingSocket.readyState === WebSocket.OPEN
        )
    ) {
        return existingSocket;
    }

    clearReconnectTimer();
    reconnectEnabled = true;

    let socketUrl;

    try {
        socketUrl = buildSocketUrl();
    } catch (error) {
        console.error("WebSocket URL could not be created:", error);
        setConnectionStatus("error", error);
        invokeCallback("onError", error);
        scheduleReconnect();
        return null;
    }

    let socket;

    try {
        socket = new WebSocket(socketUrl);
    } catch (error) {
        console.error("WebSocket connection could not be created:", error);
        setConnectionStatus("error", error);
        invokeCallback("onError", error);
        scheduleReconnect();
        return null;
    }

    const generation = ++connectionGeneration;
    state.connection.socket = socket;

    setConnectionStatus("connecting", {
        url: socketUrl,
        attempt: reconnectAttempts + 1
    });

    socket.addEventListener("open", event => {
        if (!isCurrentConnection(socket, generation)) {
            return;
        }

        reconnectAttempts = 0;
        setConnectionStatus("connected", event);
        invokeCallback("onOpen", event, socket);
    });

    socket.addEventListener("message", event => {
        if (!isCurrentConnection(socket, generation)) {
            return;
        }

        handleIncomingMessage(event);
    });

    socket.addEventListener("close", event => {
        if (!isCurrentConnection(socket, generation)) {
            return;
        }

        state.connection.socket = null;
        setConnectionStatus("disconnected", event);
        invokeCallback("onClose", event);

        if (reconnectEnabled) {
            scheduleReconnect();
        }
    });

    socket.addEventListener("error", event => {
        if (!isCurrentConnection(socket, generation)) {
            return;
        }

        setConnectionStatus("error", event);
        invokeCallback("onError", event, socket);
    });

    return socket;
}

export function disconnectSocket({
    reconnect = false,
    code = 1000,
    reason = "Client disconnect"
} = {}) {
    reconnectEnabled = Boolean(reconnect);
    clearReconnectTimer();
    closeCurrentSocket({ code, reason });

    if (!reconnectEnabled) {
        setConnectionStatus("disconnected", {
            intentional: true,
            reason
        });
        return true;
    }

    scheduleReconnect();
    return true;
}

export function destroySocket() {
    reconnectEnabled = false;
    clearReconnectTimer();
    closeCurrentSocket({
        code: 1000,
        reason: "Socket module destroyed"
    });

    reconnectAttempts = 0;
    setConnectionStatus("idle");

    return true;
}


// ============================================================================
// MESSAGE SENDING
// ============================================================================

export function isSocketConnected() {
    return Boolean(
        typeof WebSocket !== "undefined" &&
        state.connection.socket &&
        state.connection.socket.readyState === WebSocket.OPEN
    );
}

export function getSocket() {
    return state.connection.socket;
}

export function getSocketStatus() {
    return connectionStatus;
}

export function sendSocketMessage(message) {
    const socket = state.connection.socket;

    if (
        typeof WebSocket === "undefined" ||
        !socket ||
        socket.readyState !== WebSocket.OPEN
    ) {
        return false;
    }

    let serializedMessage;

    try {
        serializedMessage = typeof message === "string"
            ? message
            : JSON.stringify(message);
    } catch (error) {
        console.error("Socket message could not be serialized:", error);
        return false;
    }

    if (typeof serializedMessage !== "string") {
        console.error("Socket message must be a string or a serializable value.");
        return false;
    }

    try {
        socket.send(serializedMessage);
        return true;
    } catch (error) {
        console.error("Socket message could not be sent:", error);
        invokeCallback("onError", error, socket);
        return false;
    }
}

export function sendSocketAction(action, payload = {}) {
    if (typeof action !== "string" || !action.trim()) {
        console.error("A non-empty socket action is required.");
        return false;
    }

    if (
        payload === null ||
        typeof payload !== "object" ||
        Array.isArray(payload)
    ) {
        console.error("Socket action payload must be an object.");
        return false;
    }

    return sendSocketMessage({
        ...payload,
        action: action.trim()
    });
}


// ============================================================================
// CALLBACK MANAGEMENT
// ============================================================================

export function setSocketHandlers(handlers = {}) {
    if (!handlers || typeof handlers !== "object" || Array.isArray(handlers)) {
        return false;
    }

    for (const [name, handler] of Object.entries(handlers)) {
        if (Object.prototype.hasOwnProperty.call(callbacks, name)) {
            callbacks[name] = isFunction(handler) ? handler : null;
        }
    }

    return true;
}

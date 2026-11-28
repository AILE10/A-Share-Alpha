import { useEffect, useRef, useState } from 'react';

export interface WsEvent {
  channel: string;
  timestamp: string;
  payload: any;
}

type EventListener = (evt: WsEvent) => void;
type StatusListener = (connected: boolean) => void;

// Process-wide singleton WebSocket EventBus (strictly 1 WS connection per browser tab)
let sharedWs: WebSocket | null = null;
let isConnected = false;
let pingTimer: number | null = null;
let reconnectTimer: number | null = null;
let idleCloseTimer: number | null = null;
let reconnectAttempts = 0;

const eventListeners = new Set<EventListener>();
const statusListeners = new Set<StatusListener>();

function notifyStatus(connected: boolean) {
  if (isConnected === connected) return;
  isConnected = connected;
  Array.from(statusListeners).forEach((fn) => {
    try {
      fn(connected);
    } catch {
      // ignore listener errors
    }
  });
}

function clearTimers() {
  if (pingTimer !== null) {
    window.clearInterval(pingTimer);
    pingTimer = null;
  }
  if (reconnectTimer !== null) {
    window.clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
}

function hasActiveSubscribers(): boolean {
  return eventListeners.size > 0 || statusListeners.size > 0;
}

function connectSharedWs() {
  if (!hasActiveSubscribers()) return;
  if (
    sharedWs &&
    (sharedWs.readyState === WebSocket.OPEN || sharedWs.readyState === WebSocket.CONNECTING)
  ) {
    return;
  }
  if (reconnectTimer !== null) {
    window.clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }

  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const url = `${proto}//${window.location.host}/api/v1/ws/stream`;
  const ws = new WebSocket(url);
  sharedWs = ws;

  ws.onopen = () => {
    if (sharedWs !== ws) return;
    reconnectAttempts = 0;
    notifyStatus(true);
    if (pingTimer !== null) window.clearInterval(pingTimer);
    pingTimer = window.setInterval(() => {
      if (sharedWs === ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: 'ping' }));
      }
    }, 25_000);
  };

  ws.onmessage = (ev) => {
    if (sharedWs !== ws) return;
    try {
      const data = JSON.parse(ev.data);
      if (data.type === 'pong') return;
      Array.from(eventListeners).forEach((fn) => {
        try {
          fn(data);
        } catch {
          // isolate per-listener exceptions
        }
      });
    } catch {
      // ignore non-JSON heartbeat frames
    }
  };

  ws.onclose = () => {
    if (sharedWs !== ws) return;
    sharedWs = null;
    if (pingTimer !== null) {
      window.clearInterval(pingTimer);
      pingTimer = null;
    }
    notifyStatus(false);
    if (hasActiveSubscribers()) {
      if (reconnectTimer !== null) {
        window.clearTimeout(reconnectTimer);
      }
      const backoff = Math.min(15_000, Math.round(1500 * Math.pow(2, reconnectAttempts) + Math.random() * 400));
      reconnectAttempts = Math.min(reconnectAttempts + 1, 6);
      reconnectTimer = window.setTimeout(connectSharedWs, backoff);
    }
  };

  ws.onerror = () => {
    try {
      ws.close();
    } catch {
      // ignore
    }
  };
}

function scheduleIdleCloseIfUnused() {
  if (hasActiveSubscribers()) return;
  if (idleCloseTimer !== null) window.clearTimeout(idleCloseTimer);
  // Grace period avoids tearing down & reopening WS across rapid React route transitions
  idleCloseTimer = window.setTimeout(() => {
    idleCloseTimer = null;
    if (!hasActiveSubscribers()) {
      clearTimers();
      const ws = sharedWs;
      sharedWs = null;
      notifyStatus(false);
      try {
        ws?.close();
      } catch {
        // ignore
      }
    }
  }, 3000);
}

/** Low-level imperative subscription for non-React singletons (e.g. global TaskStore). */
export function subscribeWsEvents(listener: EventListener): () => void {
  if (idleCloseTimer !== null) {
    window.clearTimeout(idleCloseTimer);
    idleCloseTimer = null;
  }
  eventListeners.add(listener);
  connectSharedWs();
  return () => {
    eventListeners.delete(listener);
    scheduleIdleCloseIfUnused();
  };
}

/**
 * Subscribe to the shared process-wide WebSocket EventBus.
 * Does NOT store lastEvent in React state, avoiding redundant tree re-renders on unrelated frames.
 */
export function useAlphaWebSocket(onEvent?: EventListener) {
  const [connected, setConnected] = useState<boolean>(isConnected);
  const cbRef = useRef<EventListener | undefined>(onEvent);
  cbRef.current = onEvent;

  useEffect(() => {
    if (idleCloseTimer !== null) {
      window.clearTimeout(idleCloseTimer);
      idleCloseTimer = null;
    }

    const handleStatus: StatusListener = (c) => setConnected(c);
    const handleEvent: EventListener = (evt) => cbRef.current?.(evt);

    statusListeners.add(handleStatus);
    eventListeners.add(handleEvent);
    setConnected(isConnected);
    connectSharedWs();

    return () => {
      statusListeners.delete(handleStatus);
      eventListeners.delete(handleEvent);
      scheduleIdleCloseIfUnused();
    };
  }, []);

  return { connected };
}

import { useEffect, useRef, useState } from 'react';
import { api } from '../services/api';
import { subscribeWsEvents } from '../services/ws';

export interface AsyncTaskState {
  taskId: string;
  kind: string;
  title: string;
  status: 'RUNNING' | 'DONE' | 'FAILED';
  stage: string;
  pct: number; // 0..100
  elapsedSec: number;
  error?: string;
}

interface UseAsyncTaskOptions {
  /** Task kind(s) this hook watches & recovers on mount */
  kinds: string[];
  onDone?: (task: AsyncTaskState, result: any) => void;
  onError?: (task: AsyncTaskState, errMsg: string) => void;
}

interface TerminalRecord {
  state: AsyncTaskState;
  result: any;
  finishedAt: number;
}

type StoreListener = () => void;

const toState = (raw: any): AsyncTaskState => ({
  taskId: raw.task_id,
  kind: raw.kind,
  title: raw.title || '后台任务执行中',
  status: raw.status || 'RUNNING',
  stage: raw.stage || '正在执行...',
  pct: Math.min(100, Math.max(0, Math.round((Number(raw.pct) || 0) * 100))),
  elapsedSec: Number(raw.elapsed_sec || 0),
  error: raw.error || '',
});

/**
 * Process-wide singleton TaskStore:
 * - Tracks multiple concurrent background tasks in a Map keyed by taskId (no cross-kind clobbering)
 * - Runs at most ONE 1.2s fallback poller per running taskId across all mounted hooks
 * - Deduplicates initial active-task recovery HTTP requests across simultaneous mounts
 * - Clears stale tasks cleanly on HTTP 404 (e.g. after backend restart)
 */
class GlobalTaskStore {
  private running = new Map<string, AsyncTaskState>();
  private terminal = new Map<string, TerminalRecord>();
  private pollers = new Map<string, number>();
  private finalizing = new Set<string>();
  private listeners = new Set<StoreListener>();
  private wsUnsub: (() => void) | null = null;
  private ticker: number | null = null;
  private lastRecoveryAt = 0;
  private recoveryInFlight: Promise<void> | null = null;

  subscribe(fn: StoreListener): () => void {
    this.listeners.add(fn);
    this.ensureWs();
    // Re-attach pollers/ticker if tasks were already running before an idle teardown
    if (this.running.size > 0) {
      this.running.forEach((_, tid) => this.ensurePoller(tid));
      this.ensureTicker();
    }
    this.recoverActiveTasks();
    return () => {
      this.listeners.delete(fn);
      if (this.listeners.size === 0) {
        this.teardownIdle();
      }
    };
  }

  private emit() {
    Array.from(this.listeners).forEach((fn) => {
      try {
        fn();
      } catch {
        // isolate subscriber errors
      }
    });
  }

  private ensureWs() {
    if (this.wsUnsub) return;
    this.wsUnsub = subscribeWsEvents((evt) => {
      if (evt.channel !== 'action_task' || !evt.payload?.task_id) return;
      this.ingestRaw(evt.payload);
    });
  }

  private teardownIdle() {
    if (this.ticker !== null) {
      window.clearInterval(this.ticker);
      this.ticker = null;
    }
    this.pollers.forEach((id) => window.clearInterval(id));
    this.pollers.clear();
    if (this.wsUnsub) {
      this.wsUnsub();
      this.wsUnsub = null;
    }
  }

  private ensureTicker() {
    if (this.running.size === 0) {
      if (this.ticker !== null) {
        window.clearInterval(this.ticker);
        this.ticker = null;
      }
      return;
    }
    if (this.ticker !== null) return;
    this.ticker = window.setInterval(() => {
      if (this.running.size === 0) {
        if (this.ticker !== null) {
          window.clearInterval(this.ticker);
          this.ticker = null;
        }
        return;
      }
      this.running.forEach((st, tid) => {
        if (st.status === 'RUNNING') {
          this.running.set(tid, { ...st, elapsedSec: +(st.elapsedSec + 0.5).toFixed(1) });
        }
      });
      this.emit();
    }, 500);
  }

  private stopPoller(tid: string) {
    const pid = this.pollers.get(tid);
    if (pid !== undefined) {
      window.clearInterval(pid);
      this.pollers.delete(tid);
    }
  }

  private ensurePoller(tid: string) {
    if (this.pollers.has(tid)) return;
    const pid = window.setInterval(async () => {
      if (!this.running.has(tid)) {
        this.stopPoller(tid);
        return;
      }
      try {
        const st = await api.getActionTask(tid);
        this.ingestRaw(st);
      } catch (err: any) {
        if (err?.response?.status === 404) {
          // Backend restarted or task evicted -> clear stuck RUNNING banner cleanly
          this.running.delete(tid);
          this.stopPoller(tid);
          this.ensureTicker();
          this.emit();
        }
      }
    }, 1200);
    this.pollers.set(tid, pid);
  }

  recoverActiveTasks(force = false) {
    const now = Date.now();
    if (!force && (this.recoveryInFlight || now - this.lastRecoveryAt < 2500)) {
      return;
    }
    this.lastRecoveryAt = now;
    // Snapshot ONLY tasks already known before the request (never drop tasks launched mid-flight!)
    const preExistingIds = new Set(this.running.keys());
    this.recoveryInFlight = api
      .listActionTasks(true)
      .then((list: any[]) => {
        const activeIds = new Set<string>();
        (list || []).forEach((raw) => {
          if (raw?.task_id && raw.status === 'RUNNING') {
            activeIds.add(raw.task_id);
            this.ingestRaw(raw);
          }
        });
        // For pre-existing tasks no longer listed as active, verify terminal status (DONE/FAILED) instead of dropping onDone!
        preExistingIds.forEach((tid) => {
          if (!activeIds.has(tid) && this.running.has(tid)) {
            api
              .getActionTask(tid)
              .then((st) => this.ingestRaw(st))
              .catch((err: any) => {
                if (err?.response?.status === 404) {
                  this.running.delete(tid);
                  this.stopPoller(tid);
                  this.ensureTicker();
                  this.emit();
                }
              });
          }
        });
      })
      .catch(() => {})
      .finally(() => {
        this.recoveryInFlight = null;
      });
  }

  ingestRaw(raw: any) {
    const tid = raw?.task_id;
    if (!tid) return;
    const st = toState(raw);
    if (st.status === 'DONE' || st.status === 'FAILED') {
      void this.finalize(raw);
      return;
    }
    if (this.terminal.has(tid)) return;
    this.running.set(tid, st);
    this.ensurePoller(tid);
    this.ensureTicker();
    this.emit();
  }

  private async finalize(raw: any) {
    const tid = raw?.task_id;
    if (!tid || this.terminal.has(tid) || this.finalizing.has(tid)) return;
    this.finalizing.add(tid);
    this.stopPoller(tid);
    const st = toState(raw);
    let fullResult = raw.result;
    if (st.status === 'DONE' && fullResult === undefined) {
      try {
        const detail = await api.getActionTask(tid);
        fullResult = detail?.result;
      } catch {
        // ignore
      }
    }
    this.running.delete(tid);
    this.terminal.set(tid, { state: st, result: fullResult, finishedAt: Date.now() });
    this.finalizing.delete(tid);
    // Keep terminal cache bounded
    if (this.terminal.size > 40) {
      const oldest = Array.from(this.terminal.entries()).sort((a, b) => a[1].finishedAt - b[1].finishedAt)[0];
      if (oldest) this.terminal.delete(oldest[0]);
    }
    this.ensureTicker();
    this.emit();
  }

  getRunningForKinds(watched: Set<string>, ownedIds: Set<string>): AsyncTaskState[] {
    const out: AsyncTaskState[] = [];
    this.running.forEach((st) => {
      if (watched.has(st.kind) || ownedIds.has(st.taskId)) {
        out.push(st);
      }
    });
    return out;
  }

  getTerminalsForKinds(watched: Set<string>, ownedIds: Set<string>): TerminalRecord[] {
    const out: TerminalRecord[] = [];
    this.terminal.forEach((rec) => {
      if (watched.has(rec.state.kind) || ownedIds.has(rec.state.taskId)) {
        out.push(rec);
      }
    });
    return out;
  }

  clearTask(tid: string) {
    this.running.delete(tid);
    this.stopPoller(tid);
    this.ensureTicker();
    this.emit();
  }
}

const taskStore = new GlobalTaskStore();

/**
 * Reusable live-progress hook backed by the shared GlobalTaskStore + singleton WebSocket (`action_task`)
 * + deduplicated 1.2s per-task polling fallback + automatic active-task recovery.
 */
export function useAsyncTask({ kinds, onDone, onError }: UseAsyncTaskOptions) {
  const kindsKey = kinds.join(',');
  const [activeTasks, setActiveTasks] = useState<AsyncTaskState[]>([]);
  const mountedRef = useRef(true);
  const ownedIdsRef = useRef<Set<string>>(new Set());
  const notifiedIdsRef = useRef<Set<string>>(new Set());
  const mountedAtRef = useRef<number>(Date.now());
  const onDoneRef = useRef(onDone);
  const onErrorRef = useRef(onError);
  onDoneRef.current = onDone;
  onErrorRef.current = onError;

  useEffect(() => {
    mountedRef.current = true;
    const watched = new Set(kindsKey.split(',').filter(Boolean));

    const syncFromStore = () => {
      if (!mountedRef.current) return;
      const list = taskStore.getRunningForKinds(watched, ownedIdsRef.current);
      setActiveTasks(list);

      const terminals = taskStore.getTerminalsForKinds(watched, ownedIdsRef.current);
      terminals.forEach((rec) => {
        const tid = rec.state.taskId;
        if (notifiedIdsRef.current.has(tid)) return;
        // Only notify completions that happened after this hook mounted (or that this hook launched)
        if (rec.finishedAt < mountedAtRef.current && !ownedIdsRef.current.has(tid)) {
          notifiedIdsRef.current.add(tid);
          return;
        }
        notifiedIdsRef.current.add(tid);
        if (rec.state.status === 'DONE') {
          onDoneRef.current?.(rec.state, rec.result);
        } else if (rec.state.status === 'FAILED') {
          onErrorRef.current?.(rec.state, rec.state.error || rec.state.stage || '后台任务执行失败');
        }
      });
    };

    const unsub = taskStore.subscribe(syncFromStore);
    syncFromStore();

    return () => {
      mountedRef.current = false;
      unsub();
    };
  }, [kindsKey]);

  const startTask = async (launcher: () => Promise<any>) => {
    const init = await launcher();
    if (init?.task_id) {
      ownedIdsRef.current.add(init.task_id);
      taskStore.ingestRaw(init);
    }
    return init;
  };

  const activeTask = activeTasks[0] || null;

  return {
    activeTask,
    activeTasks,
    isRunning: activeTasks.length > 0,
    runningKind: activeTask?.status === 'RUNNING' ? activeTask.kind : '',
    startTask,
    clearTask: () => {
      if (activeTask?.taskId) {
        taskStore.clearTask(activeTask.taskId);
      }
    },
  };
}

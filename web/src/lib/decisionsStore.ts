/// The user's keep/drop decisions, per run, backed by the server.
///
/// Decisions live server-side (keyed by file content, so they survive
/// re-scans and browser switches). This store holds each run's map in
/// memory, applies changes optimistically, sends them to the server in
/// order, and keeps an undo/redo history of the user's edits.
///
/// It's an external store (subscribe + snapshot) rather than React state so
/// the review page, the run dialog and the keyboard handlers all read the
/// same map without prop-drilling setters, and so the history survives the
/// review page unmounting.

import { useEffect, useSyncExternalStore } from "react";
import { api, ApiError } from "./api";
import { clearOverrides, loadOverrides } from "./overridesStore";
import { overridesToDecisions } from "./selection";
import type { CompositionPickView, Decisions, Verdict } from "./types";

export interface DecisionChange {
  id: string;
  before: Verdict | undefined;
  after: Verdict | undefined;
}

export type SyncStatus =
  /// Not loaded yet.
  | "idle"
  | "loading"
  /// In sync with the server (or a save is in flight).
  | "ready"
  /// The server can't store decisions (no data directory) or couldn't be
  /// reached when loading: decisions live in this tab only.
  | "local"
  /// A save failed; the change is kept here and retried with the next one.
  | "error";

export interface RunDecisions {
  decisions: Decisions;
  status: SyncStatus;
  canUndo: boolean;
  canRedo: boolean;
}

interface Entry {
  map: Map<string, Verdict>;
  status: SyncStatus;
  undo: DecisionChange[][];
  redo: DecisionChange[][];
  /// Changes not yet confirmed by the server (photo id → value to send).
  pending: Map<string, Verdict | null>;
  inflight: Promise<void> | null;
  snapshot: RunDecisions;
}

const HISTORY_LIMIT = 200;
const EMPTY: RunDecisions = {
  decisions: new Map(),
  status: "idle",
  canUndo: false,
  canRedo: false,
};

class DecisionStore {
  private runs = new Map<string, Entry>();
  private listeners = new Set<() => void>();

  subscribe = (l: () => void) => {
    this.listeners.add(l);
    return () => {
      this.listeners.delete(l);
    };
  };

  get(runId: string | null): RunDecisions {
    if (!runId) return EMPTY;
    return this.runs.get(runId)?.snapshot ?? EMPTY;
  }

  /// Load a run's decisions once. `picks` lets the first load fold in
  /// verdict flips saved by older versions in localStorage.
  ensureLoaded(runId: string, picks: CompositionPickView[] | undefined): void {
    const e = this.entry(runId);
    if (e.status !== "idle") return;
    e.status = "loading";
    this.publish(runId);
    api
      .getDecisions(runId)
      .then((server) => {
        // Changes the user made while loading win over the loaded state.
        const merged = new Map(Object.entries(server));
        for (const [id, v] of e.pending) {
          if (v === null) merged.delete(id);
          else merged.set(id, v);
        }
        e.map = merged;
        e.status = "ready";
        this.migrateLegacy(runId, picks);
        this.publish(runId);
        this.flush(runId);
      })
      .catch((err) => {
        e.status = "local";
        if (!(err instanceof ApiError) || err.status !== 503) {
          console.error("load decisions", runId, err);
        }
        this.publish(runId);
      });
  }

  /// Apply a change set. `null` clears a decision (back to the algorithm's
  /// verdict). Recorded in the undo history unless `record` is false.
  set(runId: string, changes: Record<string, Verdict | null>, record = true): void {
    const e = this.entry(runId);
    const step: DecisionChange[] = [];
    const next = new Map(e.map);
    for (const [id, v] of Object.entries(changes)) {
      const before = next.get(id);
      const after = v ?? undefined;
      if (before === after) continue;
      if (after === undefined) next.delete(id);
      else next.set(id, after);
      step.push({ id, before, after });
      e.pending.set(id, v);
    }
    if (step.length === 0) return;
    e.map = next;
    if (record) {
      e.undo.push(step);
      if (e.undo.length > HISTORY_LIMIT) e.undo.shift();
      e.redo = [];
    }
    this.publish(runId);
    this.flush(runId);
  }

  undo(runId: string): DecisionChange[] | null {
    return this.travel(runId, "undo");
  }

  redo(runId: string): DecisionChange[] | null {
    return this.travel(runId, "redo");
  }

  /// Forget decisions on files that no longer exist (after Apply).
  forget(runId: string, ids: readonly string[]): void {
    const e = this.runs.get(runId);
    if (!e || ids.length === 0) return;
    const next = new Map(e.map);
    let touched = false;
    for (const id of ids) touched = next.delete(id) || touched;
    if (!touched) return;
    e.map = next;
    // The files are gone: their history entries can't be replayed.
    const gone = new Set(ids);
    e.undo = e.undo.map((s) => s.filter((c) => !gone.has(c.id))).filter((s) => s.length > 0);
    e.redo = e.redo.map((s) => s.filter((c) => !gone.has(c.id))).filter((s) => s.length > 0);
    this.publish(runId);
  }

  private travel(runId: string, dir: "undo" | "redo"): DecisionChange[] | null {
    const e = this.runs.get(runId);
    const from = dir === "undo" ? e?.undo : e?.redo;
    const step = from?.pop();
    if (!e || !step) return null;
    const next = new Map(e.map);
    for (const c of step) {
      const v = dir === "undo" ? c.before : c.after;
      if (v === undefined) next.delete(c.id);
      else next.set(c.id, v);
      e.pending.set(c.id, v ?? null);
    }
    e.map = next;
    (dir === "undo" ? e.redo : e.undo).push(step);
    this.publish(runId);
    this.flush(runId);
    return step;
  }

  /// Send pending changes, one request at a time per run so the server
  /// applies them in the order the user made them.
  private flush(runId: string): void {
    const e = this.runs.get(runId);
    if (!e || e.inflight || e.pending.size === 0) return;
    if (e.status === "loading" || e.status === "local" || e.status === "idle") return;
    const batch = Object.fromEntries(e.pending);
    e.pending = new Map();
    e.inflight = api
      .putDecisions(runId, batch)
      .then(() => {
        if (e.status === "error") {
          e.status = "ready";
          this.publish(runId);
        }
      })
      .catch((err) => {
        console.error("save decisions", runId, err);
        // Put the batch back under anything newer, to retry with the next change.
        for (const [id, v] of Object.entries(batch)) {
          if (!e.pending.has(id)) e.pending.set(id, v);
        }
        e.status = err instanceof ApiError && err.status === 503 ? "local" : "error";
        this.publish(runId);
      })
      .finally(() => {
        e.inflight = null;
        if (e.status === "ready") this.flush(runId);
      });
  }

  /// Retry saving after an error.
  retry(runId: string): void {
    const e = this.runs.get(runId);
    if (!e || e.status !== "error") return;
    e.status = "ready";
    this.publish(runId);
    this.flush(runId);
  }

  private migrateLegacy(runId: string, picks: CompositionPickView[] | undefined): void {
    const legacy = loadOverrides(runId);
    if (legacy.size === 0 || !picks) return;
    const converted = overridesToDecisions(picks, legacy);
    const changes: Record<string, Verdict> = {};
    for (const [id, v] of Object.entries(converted)) {
      if (!this.runs.get(runId)?.map.has(id)) changes[id] = v;
    }
    clearOverrides(runId);
    if (Object.keys(changes).length > 0) this.set(runId, changes, false);
  }

  private entry(runId: string): Entry {
    let e = this.runs.get(runId);
    if (!e) {
      e = {
        map: new Map(),
        status: "idle",
        undo: [],
        redo: [],
        pending: new Map(),
        inflight: null,
        snapshot: EMPTY,
      };
      this.runs.set(runId, e);
    }
    return e;
  }

  private publish(runId: string): void {
    const e = this.runs.get(runId);
    if (!e) return;
    e.snapshot = {
      decisions: e.map,
      status: e.status,
      canUndo: e.undo.length > 0,
      canRedo: e.redo.length > 0,
    };
    for (const l of this.listeners) l();
  }
}

export const decisionStore = new DecisionStore();

/// Subscribe a component to one run's decisions, loading them on first use.
export function useRunDecisions(
  runId: string | null,
  picks: CompositionPickView[] | undefined
): RunDecisions {
  const snap = useSyncExternalStore(decisionStore.subscribe, () => decisionStore.get(runId));
  const ready = !!picks && picks.length > 0;
  useEffect(() => {
    if (runId && ready) decisionStore.ensureLoaded(runId, picks);
  }, [runId, ready, picks]);
  return snap;
}

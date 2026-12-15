import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  CloudOff,
  Keyboard,
  LayoutGrid,
  Loader2,
  Redo2,
  Undo2,
} from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { decisionStore, useRunDecisions, type DecisionChange } from "@/lib/decisionsStore";
import { useM } from "@/lib/i18n";
import { isTyping, modalOpen } from "@/lib/keys";
import {
  confirmGroup,
  groupOrder,
  groupSize,
  isReviewed,
  reviewReasons,
  type GroupFilter,
  type GroupSort,
} from "@/lib/selection";
import type { Decisions, ExplanationRecord, PhotoTag, RunRecord, VlmSettings } from "@/lib/types";
import { loadReviewQueue, saveReviewQueue } from "@/lib/uiPrefs";
import { GroupOverview } from "./GroupOverview";
import { GroupReview, type GroupNav } from "./GroupReview";

interface Props {
  run: RunRecord;
  /// Index into the run's composition picks; null = the group overview.
  group: number | null;
  onRoute: (group: number | null) => void;
  onExit: () => void;
  tags: Map<string, PhotoTag>;
  onSetTag: (photoId: string, tag: PhotoTag) => void;
  vlmSettings: VlmSettings;
  onOpenSettings: () => void;
  onOpenShortcuts: () => void;
}

/// Full-page review of one run: a group overview (filterable review queue)
/// and a per-group page, both keyboard-driven. Decisions go straight to the
/// server-backed decision store; undo/redo work across groups.
export function ReviewView({
  run,
  group,
  onRoute,
  onExit,
  tags,
  onSetTag,
  vlmSettings,
  onOpenSettings,
  onOpenShortcuts,
}: Props) {
  const m = useM();
  const picks = useMemo(() => run.composition_picks ?? [], [run.composition_picks]);
  const { decisions, status, canUndo, canRedo } = useRunDecisions(run.id, picks);
  const [prefs, setPrefs] = useState(loadReviewQueue);
  const [localExplanations, setLocalExplanations] = useState<Record<number, ExplanationRecord>>({});
  const explanations = useMemo(
    () => ({ ...run.explanations, ...localExplanations }) as Record<number, ExplanationRecord | undefined>,
    [run.explanations, localExplanations]
  );
  const [viewerOpen, setViewerOpen] = useState(false);

  // The queue is computed from a snapshot of the decisions, refreshed on
  // purpose (filter change, back to the overview, decisions loaded), so a
  // group doesn't jump out of the queue the moment it's confirmed.
  const [basis, setBasis] = useState<Decisions>(decisions);
  const [basisStatus, setBasisStatus] = useState(status);
  if (status !== basisStatus) {
    setBasisStatus(status);
    setBasis(decisions);
  }
  const order = useMemo(
    () => groupOrder(picks, basis, explanations, prefs.filter, prefs.sort),
    [picks, basis, explanations, prefs]
  );

  // Overview cursor: follows the open group, so G / Esc land back on it.
  const [cursor, setCursor] = useState<number>(group ?? order[0] ?? 0);
  if (group !== null && group !== cursor) setCursor(group);

  const pickOf = useMemo(() => {
    const map = new Map<string, number>();
    picks.forEach((p, i) => {
      for (const ph of [...p.kept, ...p.rejected, ...(p.burst_rejected ?? [])]) map.set(ph.photo_id, i);
    });
    return map;
  }, [picks]);

  const progress = useMemo(() => {
    let contested = 0;
    let done = 0;
    let needs = 0;
    picks.forEach((p) => {
      if (groupSize(p) < 2) return;
      contested++;
      if (isReviewed(p, decisions)) done++;
      else if (reviewReasons(p, explanations[p.index]).length > 0) needs++;
    });
    return { contested, done, needs };
  }, [picks, decisions, explanations]);

  // The page covers the app; stop the page behind it from scrolling.
  useEffect(() => {
    const prev = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.body.style.overflow = prev;
    };
  }, []);

  function refreshQueue() {
    setBasis(decisionStore.get(run.id).decisions);
  }

  function updatePrefs(next: Partial<typeof prefs>) {
    const merged = { ...prefs, ...next };
    setPrefs(merged);
    saveReviewQueue(merged);
    refreshQueue();
  }

  function toOverview() {
    setViewerOpen(false);
    refreshQueue();
    onRoute(null);
  }

  function neighbor(delta: 1 | -1): number | null {
    if (group === null) return null;
    const pos = order.indexOf(group);
    if (pos >= 0) return order[pos + delta] ?? null;
    if (delta > 0) return order.find((i) => i > group) ?? null;
    for (let j = order.length - 1; j >= 0; j--) if (order[j] < group) return order[j];
    return null;
  }

  function confirmNext() {
    if (group === null) return;
    const pick = picks[group];
    if (pick) {
      const fill = confirmGroup(pick, decisionStore.get(run.id).decisions);
      if (Object.keys(fill).length > 0) decisionStore.set(run.id, fill);
    }
    const fresh = decisionStore.get(run.id).decisions;
    const pos = order.indexOf(group);
    const after = pos >= 0 ? order.slice(pos + 1) : order.filter((i) => i > group);
    const before = pos >= 0 ? order.slice(0, pos) : order.filter((i) => i < group);
    const next = [...after, ...before].find((i) => i !== group && !isReviewed(picks[i], fresh));
    if (next !== undefined) {
      onRoute(next);
    } else {
      toast.success(m.review.queueDone);
      toOverview();
    }
  }

  function travel(dir: "undo" | "redo") {
    const step: DecisionChange[] | null =
      dir === "undo" ? decisionStore.undo(run.id) : decisionStore.redo(run.id);
    if (!step) return;
    toast(dir === "undo" ? m.review.undone(step.length) : m.review.redone(step.length), { duration: 1500 });
    // Show where the change happened.
    const idx = pickOf.get(step[0].id);
    if (group !== null && idx !== undefined && idx !== group) onRoute(idx);
  }

  // Page-wide keys: undo/redo everywhere; in the overview, G reopens the
  // last group and Esc leaves the page (the group page handles its own).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || isTyping(e)) return;
      const k = e.key.toLowerCase();
      if ((e.ctrlKey || e.metaKey) && (k === "z" || k === "y")) {
        e.preventDefault();
        travel(k === "y" || e.shiftKey ? "redo" : "undo");
        return;
      }
      if (group !== null || e.ctrlKey || e.metaKey || e.altKey) return;
      if (modalOpen()) return;
      if (e.key === "Escape") {
        e.preventDefault();
        onExit();
      } else if (k === "g" && picks[cursor] && groupSize(picks[cursor]) > 0) {
        e.preventDefault();
        onRoute(cursor);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const pick = group !== null ? picks[group] : undefined;
  const prevIdx = neighbor(-1);
  const nextIdx = neighbor(1);
  const pos = group !== null ? order.indexOf(group) : -1;
  const nav: GroupNav = {
    position: pos >= 0 ? pos + 1 : null,
    queueLength: order.length,
    prev: prevIdx !== null ? () => onRoute(prevIdx) : null,
    next: nextIdx !== null ? () => onRoute(nextIdx) : null,
    confirmNext,
    overview: toOverview,
  };
  const pct = progress.contested > 0 ? (progress.done / progress.contested) * 100 : 100;

  return (
    <div className="fixed inset-0 z-40 bg-background flex flex-col">
      <header className="flex items-center gap-3 px-3 py-2 border-b flex-wrap">
        <Button variant="ghost" size="sm" onClick={onExit} title={`${m.review.back} (Esc)`}>
          <ArrowLeft className="h-4 w-4" />
          {m.review.back}
        </Button>
        <span className="text-xs font-mono text-muted-foreground truncate max-w-[28ch]" title={run.root}>
          {run.root}
        </span>
        <div className="flex items-center gap-2 min-w-[12rem]">
          <div className="h-1.5 w-28 rounded-full bg-muted overflow-hidden">
            <div className="h-full bg-[var(--success)] transition-[width]" style={{ width: `${pct}%` }} />
          </div>
          <span className="text-xs tabular-nums">{m.review.progress(progress.done, progress.contested)}</span>
          {progress.needs > 0 && (
            <span className="text-xs tabular-nums text-amber-700 dark:text-amber-400">
              · {m.review.needsCount(progress.needs)}
            </span>
          )}
        </div>
        <div className="ml-auto flex items-center gap-1">
          {status === "loading" && <Loader2 className="h-4 w-4 animate-spin text-muted-foreground" />}
          {status === "local" && (
            <span
              className="inline-flex items-center gap-1 rounded bg-amber-500/15 text-amber-700 dark:text-amber-400 px-2 py-0.5 text-[0.7rem]"
              title={m.review.syncLocal}
            >
              <CloudOff className="h-3.5 w-3.5" />
              {m.review.syncLocalShort}
            </span>
          )}
          {status === "error" && (
            <span className="inline-flex items-center gap-1 rounded bg-destructive/15 text-destructive px-2 py-0.5 text-[0.7rem]">
              <AlertTriangle className="h-3.5 w-3.5" />
              {m.review.syncError}
              <button type="button" className="underline ml-1" onClick={() => decisionStore.retry(run.id)}>
                {m.review.retry}
              </button>
            </span>
          )}
          <Button
            variant={group === null ? "default" : "outline"}
            size="sm"
            onClick={() => (group === null ? picks[cursor] && onRoute(cursor) : toOverview())}
            title={m.review.groupsHint}
          >
            <LayoutGrid className="h-4 w-4" />
            {m.review.groups}
          </Button>
          <Button variant="ghost" size="icon" className="h-8 w-8" disabled={!canUndo} onClick={() => travel("undo")} title={m.review.undo} aria-label={m.review.undo}>
            <Undo2 className="h-4 w-4" />
          </Button>
          <Button variant="ghost" size="icon" className="h-8 w-8" disabled={!canRedo} onClick={() => travel("redo")} title={m.review.redo} aria-label={m.review.redo}>
            <Redo2 className="h-4 w-4" />
          </Button>
          <Button variant="ghost" size="icon" className="h-8 w-8" onClick={onOpenShortcuts} title="?" aria-label={m.shortcuts.title}>
            <Keyboard className="h-4 w-4" />
          </Button>
        </div>
      </header>

      {group === null ? (
        <GroupOverview
          runId={run.id}
          picks={picks}
          order={order}
          decisions={decisions}
          explanations={explanations}
          current={cursor}
          filter={prefs.filter}
          sort={prefs.sort}
          tile={prefs.tile}
          onFilter={(filter: GroupFilter) => updatePrefs({ filter })}
          onSort={(sort: GroupSort) => updatePrefs({ sort })}
          onTile={(tile) => {
            // Only the look changes: keep the queue as it is.
            const merged = { ...prefs, tile };
            setPrefs(merged);
            saveReviewQueue(merged);
          }}
          onFocus={setCursor}
          onOpen={(idx) => onRoute(idx)}
          tags={tags}
          onSetTag={onSetTag}
        />
      ) : pick && groupSize(pick) > 0 ? (
        <GroupReview
          key={group}
          runId={run.id}
          pick={pick}
          decisions={decisions}
          explanation={explanations[pick.index]}
          onExplanation={(idx, rec) => setLocalExplanations((prev) => ({ ...prev, [idx]: rec }))}
          tags={tags}
          onSetTag={onSetTag}
          vlmSettings={vlmSettings}
          onOpenSettings={onOpenSettings}
          nav={nav}
          viewerOpen={viewerOpen}
          setViewerOpen={setViewerOpen}
        />
      ) : (
        <div className="flex-1 grid place-items-center text-sm text-muted-foreground">
          {m.detail.groupUnavailable}
        </div>
      )}
    </div>
  );
}

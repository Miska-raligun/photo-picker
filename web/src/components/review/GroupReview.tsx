import { useEffect, useMemo, useRef, useState } from "react";
import {
  CheckCheck,
  ChevronLeft,
  ChevronRight,
  Columns2,
  Loader2,
  Maximize2,
  Settings as SettingsIcon,
  Sparkles,
  Wand2,
} from "lucide-react";
import { toast } from "sonner";
import { Lightbox } from "@/components/Lightbox";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { api } from "@/lib/api";
import { decisionStore } from "@/lib/decisionsStore";
import { useI18n, useM } from "@/lib/i18n";
import { isTyping, modalOpen } from "@/lib/keys";
import {
  adoptAiRanking,
  effectiveVerdict,
  groupPhotos,
  isOverridden,
  isReviewed,
  keepOnly,
  reviewReasons,
  type GroupPhoto,
  type Section,
} from "@/lib/selection";
import { loadCardSize, saveCardSize, type CardSize } from "@/lib/uiPrefs";
import type {
  AiRankEntry,
  CompositionPickView,
  Decisions,
  ExplanationRecord,
  PhotoTag,
  SimilarPhoto,
  Verdict,
  VlmSettings,
} from "@/lib/types";
import { cn } from "@/lib/utils";
import { CompareView } from "./CompareView";
import { ReasonChips } from "./GroupOverview";
import { ReviewPhotoCard } from "./ReviewPhotoCard";

type SortMode = "algo" | "score" | "time" | "ai";
type FilterMode = "all" | "keep" | "drop" | "changed" | "flagged";

export interface GroupNav {
  /// 1-based position of this group in the review queue, or null when the
  /// group isn't in it.
  position: number | null;
  queueLength: number;
  prev: (() => void) | null;
  next: (() => void) | null;
  confirmNext: () => void;
  overview: () => void;
}

interface Props {
  runId: string;
  pick: CompositionPickView;
  decisions: Decisions;
  explanation: ExplanationRecord | undefined;
  onExplanation: (pickIndex: number, rec: ExplanationRecord) => void;
  tags: Map<string, PhotoTag>;
  onSetTag: (photoId: string, tag: PhotoTag) => void;
  vlmSettings: VlmSettings;
  onOpenSettings: () => void;
  nav: GroupNav;
  /// The full-screen viewer stays open across groups, so it lives upstream.
  viewerOpen: boolean;
  setViewerOpen: (open: boolean) => void;
}

/// One composition group on the review page: every photo (burst rejects
/// included) as cards, keyboard-first marking, compare and the AI panel.
/// Remounted per group (keyed upstream), so per-group state starts fresh.
export function GroupReview({
  runId,
  pick,
  decisions,
  explanation,
  onExplanation,
  tags,
  onSetTag,
  vlmSettings,
  onOpenSettings,
  nav,
  viewerOpen,
  setViewerOpen,
}: Props) {
  const m = useM();
  const { lang } = useI18n();
  const all = useMemo(() => groupPhotos(pick), [pick]);
  const [sortMode, setSortMode] = useState<SortMode>("algo");
  const [filterMode, setFilterMode] = useState<FilterMode>("all");
  const [cardSize, setCardSize] = useState<CardSize>(() => loadCardSize());
  const [focusId, setFocusId] = useState<string | null>(all[0]?.photo.photo_id ?? null);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const anchorRef = useRef<string | null>(null);
  const [compareIds, setCompareIds] = useState<string[] | null>(null);
  const [envProvider, setEnvProvider] = useState<"openai" | "anthropic">("openai");
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);
  const [showRaw, setShowRaw] = useState(false);
  const [similar, setSimilar] = useState<{ id: string; list: SimilarPhoto[] } | null>(null);
  const [similarLoading, setSimilarLoading] = useState(false);
  const [similarError, setSimilarError] = useState<string | null>(null);
  const gridRef = useRef<HTMLDivElement>(null);

  const aiById = useMemo(() => {
    const map = new Map<string, AiRankEntry>();
    for (const r of explanation?.ranking ?? []) map.set(r.photo_id, r);
    return map;
  }, [explanation]);

  const verdictOf = (g: GroupPhoto) => ({
    verdict: effectiveVerdict(g.algo, g.photo.photo_id, decisions),
    decided: decisions.has(g.photo.photo_id),
  });

  const display = useMemo(() => {
    const filtered = all.filter((g) => {
      const v = effectiveVerdict(g.algo, g.photo.photo_id, decisions);
      switch (filterMode) {
        case "keep":
          return v === "keep";
        case "drop":
          return v === "drop";
        case "changed":
          return isOverridden(g.algo, g.photo.photo_id, decisions);
        case "flagged":
          return !!tags.get(g.photo.photo_id)?.flag;
        default:
          return true;
      }
    });
    if (sortMode === "algo") return filtered;
    const key = (g: GroupPhoto): number => {
      switch (sortMode) {
        case "score":
          // Burst scores aren't comparable with composition scores; list
          // burst rejects after the composition contestants.
          return -((g.photo.final_score?.value ?? 0) + (g.section === "burst" ? 0 : 10));
        case "time":
          return g.photo.captured_at ? Date.parse(g.photo.captured_at) : Number.MAX_SAFE_INTEGER;
        case "ai":
          return aiById.get(g.photo.photo_id)?.rank ?? Number.MAX_SAFE_INTEGER;
        default:
          return 0;
      }
    };
    return [...filtered].sort((a, b) => key(a) - key(b));
  }, [all, decisions, filterMode, sortMode, tags, aiById]);

  const focusIndex = display.findIndex((g) => g.photo.photo_id === focusId);
  const focused = focusIndex >= 0 ? display[focusIndex] : undefined;
  const reviewed = isReviewed(pick, decisions);
  const reasons = reviewed ? [] : reviewReasons(pick, explanation);
  const keptCount = all.filter((g) => verdictOf(g).verdict === "keep").length;
  const sectioned = sortMode === "algo" && filterMode === "all";

  // Keep the focused card on screen.
  useEffect(() => {
    if (!focusId) return;
    gridRef.current
      ?.querySelector(`[data-photo-id="${focusId}"]`)
      ?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [focusId]);

  function set(changes: Record<string, Verdict | null>) {
    decisionStore.set(runId, changes);
  }

  function targets(): string[] {
    if (selected.size > 0) return display.filter((g) => selected.has(g.photo.photo_id)).map((g) => g.photo.photo_id);
    return focusId ? [focusId] : [];
  }

  function mark(v: Verdict | null) {
    const ids = targets();
    if (ids.length === 0) return;
    set(Object.fromEntries(ids.map((id) => [id, v])));
    // Single-photo marking walks on, so a burst can be culled with P/X alone.
    if (selected.size === 0 && v !== null && focusIndex >= 0 && focusIndex < display.length - 1) {
      setFocusId(display[focusIndex + 1].photo.photo_id);
    }
  }

  function keepOnlyIds(ids: string[]) {
    if (ids.length === 0) return;
    set(keepOnly(all, new Set(ids)));
  }

  function moveFocus(delta: number) {
    if (display.length === 0) return;
    const i = focusIndex < 0 ? 0 : Math.max(0, Math.min(display.length - 1, focusIndex + delta));
    setFocusId(display[i].photo.photo_id);
  }

  function toggleFlag(id: string) {
    const cur = tags.get(id) ?? {};
    onSetTag(id, { ...cur, flag: !cur.flag });
  }

  function openCompare() {
    let ids = display.filter((g) => selected.has(g.photo.photo_id)).map((g) => g.photo.photo_id);
    if (ids.length < 2) {
      if (all.length < 2) {
        toast.info(m.review.compareNeedTwo);
        return;
      }
      const first = focusId ?? all[0].photo.photo_id;
      const other = all.find((g) => g.photo.photo_id !== first)!.photo.photo_id;
      ids = [first, other];
    }
    setCompareIds(ids.slice(0, 4));
  }

  async function askAi() {
    if (aiLoading) return;
    setAiLoading(true);
    setAiError(null);
    try {
      const provider = vlmSettings.mode === "custom" ? vlmSettings.config.provider : envProvider;
      const override = vlmSettings.mode === "custom" ? vlmSettings.config : undefined;
      const rec = await api.explain(runId, pick.index, provider, override, lang);
      onExplanation(pick.index, rec);
    } catch (e) {
      setAiError(e instanceof Error ? e.message : String(e));
    } finally {
      setAiLoading(false);
    }
  }

  function adoptAi() {
    if (!explanation?.ranking?.length) return;
    set(adoptAiRanking(explanation, Math.max(1, pick.kept.length)));
  }

  function findSimilar(photoId: string) {
    setSimilarLoading(true);
    setSimilarError(null);
    api
      .similar(runId, photoId)
      .then((r) => setSimilar({ id: photoId, list: r.similar }))
      .catch((e) => setSimilarError(e instanceof Error ? e.message : String(e)))
      .finally(() => setSimilarLoading(false));
  }

  function onCardClick(e: React.MouseEvent, id: string) {
    if (e.shiftKey && anchorRef.current) {
      const a = display.findIndex((g) => g.photo.photo_id === anchorRef.current);
      const b = display.findIndex((g) => g.photo.photo_id === id);
      if (a >= 0 && b >= 0) {
        const [lo, hi] = a < b ? [a, b] : [b, a];
        setSelected((prev) => {
          const next = new Set(prev);
          for (const g of display.slice(lo, hi + 1)) next.add(g.photo.photo_id);
          return next;
        });
      }
    } else if (e.ctrlKey || e.metaKey) {
      setSelected((prev) => {
        const next = new Set(prev);
        if (next.has(id)) next.delete(id);
        else next.add(id);
        return next;
      });
      anchorRef.current = id;
    } else {
      anchorRef.current = id;
    }
    setFocusId(id);
  }

  // Group-page keyboard. Yields to text fields, open dialogs (the viewer
  // handles its own keys) and the compare overlay.
  useEffect(() => {
    if (compareIds) return;
    const onKey = (e: KeyboardEvent) => {
      // defaultPrevented: a dialog (e.g. the viewer closing on Esc) already
      // handled this key.
      if (e.defaultPrevented || isTyping(e) || modalOpen()) return;
      const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
      if ((e.ctrlKey || e.metaKey) && k === "a") {
        e.preventDefault();
        setSelected(new Set(display.map((g) => g.photo.photo_id)));
        return;
      }
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      let handled = true;
      switch (k) {
        case "ArrowRight":
        case "l":
          moveFocus(1);
          break;
        case "ArrowLeft":
        case "h":
          moveFocus(-1);
          break;
        case "Home":
          moveFocus(-display.length);
          break;
        case "End":
          moveFocus(display.length);
          break;
        case "p":
          mark("keep");
          break;
        case "x":
        case "Delete":
          mark("drop");
          break;
        case "u":
          mark(null);
          break;
        case " ":
          if (focused) set({ [focused.photo.photo_id]: verdictOf(focused).verdict === "keep" ? "drop" : "keep" });
          break;
        case "o":
          keepOnlyIds(targets());
          break;
        case "Enter":
          nav.confirmNext();
          break;
        case "j":
        case "PageDown":
          nav.next?.();
          break;
        case "k":
        case "PageUp":
          nav.prev?.();
          break;
        case "z":
          if (focused) setViewerOpen(true);
          break;
        case "c":
          openCompare();
          break;
        case "a":
          if (e.shiftKey) adoptAi();
          else void askAi();
          break;
        case "f":
          if (focused) toggleFlag(focused.photo.photo_id);
          break;
        case "g":
          nav.overview();
          break;
        case "Escape":
          if (selected.size > 0) setSelected(new Set());
          else nav.overview();
          break;
        default:
          handled = false;
      }
      if (handled) e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const sections: { key: Section; label: string }[] = [
    { key: "kept", label: m.review.sectionKept },
    { key: "rejected", label: m.review.sectionRejected },
    { key: "burst", label: m.review.sectionBurst },
  ];

  const renderCard = (g: GroupPhoto) => {
    const id = g.photo.photo_id;
    const { verdict, decided } = verdictOf(g);
    return (
      <ReviewPhotoCard
        key={id}
        runId={runId}
        item={g}
        verdict={verdict}
        decided={decided}
        overridden={isOverridden(g.algo, id, decisions)}
        focused={id === focusId}
        selected={selected.has(id)}
        widthClass="w-full"
        tag={tags.get(id)}
        ai={aiById.get(id)}
        onClick={(e) => onCardClick(e, id)}
        onOpen={() => {
          setFocusId(id);
          setViewerOpen(true);
        }}
        onSet={(v) => set({ [id]: v })}
        onKeepOnly={() => keepOnlyIds([id])}
        onToggleFlag={() => toggleFlag(id)}
      />
    );
  };

  const gridCols: Record<CardSize, string> = {
    s: "grid-cols-[repeat(auto-fill,minmax(11rem,1fr))]",
    m: "grid-cols-[repeat(auto-fill,minmax(15rem,1fr))]",
    l: "grid-cols-[repeat(auto-fill,minmax(21rem,1fr))]",
  };

  const viewerItem = viewerOpen ? focused : undefined;
  const hasAiRanking = (explanation?.ranking?.length ?? 0) > 0;

  return (
    <div className="flex flex-col min-h-0 flex-1">
      {/* Group header */}
      <div className="px-4 pt-2.5 pb-2 border-b flex items-center gap-2 flex-wrap">
        <div className="flex items-center">
          <Button variant="ghost" size="icon" className="h-8 w-8" disabled={!nav.prev} onClick={() => nav.prev?.()} title="K / PgUp" aria-label={m.detail.prevGroup}>
            <ChevronLeft className="h-4 w-4" />
          </Button>
          <Button variant="ghost" size="icon" className="h-8 w-8" disabled={!nav.next} onClick={() => nav.next?.()} title="J / PgDn" aria-label={m.detail.nextGroup}>
            <ChevronRight className="h-4 w-4" />
          </Button>
        </div>
        <span className="font-semibold tabular-nums">{m.review.group(pick.index + 1)}</span>
        <span className="text-xs text-muted-foreground tabular-nums">
          {nav.position != null ? m.review.position(nav.position, nav.queueLength) : m.review.notInQueue}
        </span>
        <Badge variant="outline" className="text-[0.65rem] font-normal">{pick.scene}</Badge>
        <Badge variant="secondary" className="text-[0.7rem] font-mono">
          {m.review.photoCount(all.length, keptCount)}
        </Badge>
        {reviewed && all.length > 1 && (
          <Badge className="text-[0.65rem] bg-[var(--success)] text-white gap-1">
            <CheckCheck className="h-3 w-3" />
            {m.review.reviewed}
          </Badge>
        )}
        {reasons.length > 0 && <ReasonChips reasons={reasons} />}
        <div className="ml-auto flex items-center gap-1.5 flex-wrap">
          <Button variant="outline" size="sm" onClick={() => focused && setViewerOpen(true)} disabled={!focused} title={m.review.viewHint}>
            <Maximize2 className="h-4 w-4" />
            {m.review.view}
          </Button>
          <Button variant="outline" size="sm" onClick={openCompare} disabled={all.length < 2} title={m.review.compareHint}>
            <Columns2 className="h-4 w-4" />
            {m.review.compare}
          </Button>
          {vlmSettings.mode === "env" ? (
            <Select value={envProvider} onValueChange={(v) => setEnvProvider(v as "openai" | "anthropic")}>
              <SelectTrigger className="h-8 w-28 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="openai">OpenAI</SelectItem>
                <SelectItem value="anthropic">Anthropic</SelectItem>
              </SelectContent>
            </Select>
          ) : (
            <span className="text-[0.7rem] text-muted-foreground font-mono px-2 py-1 rounded bg-muted max-w-40 truncate">
              {vlmSettings.config.model}
            </span>
          )}
          <Button variant="outline" size="sm" onClick={() => void askAi()} disabled={aiLoading} title={m.review.askAiHint}>
            {aiLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
            {m.review.askAi}
          </Button>
          {hasAiRanking && (
            <Button variant="outline" size="sm" onClick={adoptAi} title={m.review.adoptAiHint}>
              <Wand2 className="h-4 w-4" />
              {m.review.adoptAi}
            </Button>
          )}
          <Button variant="ghost" size="sm" onClick={onOpenSettings} title={m.common.settings} aria-label={m.common.settings}>
            <SettingsIcon className="h-4 w-4" />
          </Button>
          <Button size="sm" onClick={nav.confirmNext} title={m.review.confirmNextHint}>
            <CheckCheck className="h-4 w-4" />
            {m.review.confirmNext}
            <kbd className="ml-1 text-[0.6rem] font-mono opacity-70">Enter</kbd>
          </Button>
        </div>
      </div>

      {/* Toolbar */}
      <div className="px-4 py-1.5 border-b flex items-center gap-2 flex-wrap text-xs text-muted-foreground">
        <span className="font-mono uppercase tracking-wider text-[0.65rem]">{m.detail.sortBy}</span>
        <Select value={sortMode} onValueChange={(v) => setSortMode(v as SortMode)}>
          <SelectTrigger className="h-7 w-32 text-xs">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="algo">{m.detail.sortAlgo}</SelectItem>
            <SelectItem value="score">{m.detail.sortScore}</SelectItem>
            <SelectItem value="time">{m.detail.sortTime}</SelectItem>
            <SelectItem value="ai" disabled={!hasAiRanking}>{m.detail.sortAi}</SelectItem>
          </SelectContent>
        </Select>
        <span className="font-mono uppercase tracking-wider text-[0.65rem] ml-2">{m.detail.filter}</span>
        {(
          [
            ["all", m.detail.filterAll],
            ["keep", m.detail.filterKept],
            ["drop", m.detail.filterRejected],
            ["changed", m.detail.filterOverridden],
            ["flagged", m.detail.filterFlagged],
          ] as [FilterMode, string][]
        ).map(([key, label]) => (
          <Button
            key={key}
            variant={filterMode === key ? "default" : "outline"}
            size="sm"
            className="h-7 text-xs px-2"
            onClick={() => setFilterMode(key)}
          >
            {label}
          </Button>
        ))}
        <div className="flex items-center gap-0.5 ml-2">
          {(["s", "m", "l"] as const).map((sz) => (
            <Button
              key={sz}
              variant={cardSize === sz ? "default" : "outline"}
              size="sm"
              className="h-7 w-7 p-0 text-[0.65rem] font-mono"
              onClick={() => {
                setCardSize(sz);
                saveCardSize(sz);
              }}
              title={m.detail.cardSize}
              aria-pressed={cardSize === sz}
            >
              {sz.toUpperCase()}
            </Button>
          ))}
        </div>
        {selected.size > 0 && (
          <div className="ml-auto flex items-center gap-1 px-2 py-0.5 rounded-md bg-sky-50 dark:bg-sky-950/30 border border-sky-200/60 dark:border-sky-800/60">
            <span className="font-mono text-sky-900 dark:text-sky-200">{m.review.selected(selected.size)}</span>
            <Button size="sm" variant="ghost" className="h-6 text-xs px-2" onClick={() => mark("keep")}>{m.review.keep}</Button>
            <Button size="sm" variant="ghost" className="h-6 text-xs px-2" onClick={() => mark("drop")}>{m.review.drop}</Button>
            <Button size="sm" variant="ghost" className="h-6 text-xs px-2" onClick={() => keepOnlyIds(targets())}>{m.review.keepOnly}</Button>
            <Button size="sm" variant="ghost" className="h-6 text-xs px-2" onClick={() => mark(null)}>{m.detail.bulkReset}</Button>
            <Button size="sm" variant="ghost" className="h-6 text-xs px-1.5" onClick={() => setSelected(new Set())} title={m.review.clearSelection} aria-label={m.review.clearSelection}>
              ×
            </Button>
          </div>
        )}
      </div>

      {/* AI panel */}
      {(explanation || aiError) && (
        <div className="px-4 py-2 border-b bg-muted/30 text-xs space-y-1">
          {explanation && (
            <div className="flex items-start gap-2">
              <Sparkles className="h-3.5 w-3.5 text-primary mt-0.5 shrink-0" />
              <div className="min-w-0 flex-1 space-y-1">
                <div className="text-muted-foreground font-mono text-[0.65rem]">
                  {explanation.provider} / {explanation.model}
                  {explanation.images_sent ? ` · ${m.review.aiImagesSent(explanation.images_sent)}` : ""}
                </div>
                {explanation.summary && <p className="leading-snug">{explanation.summary}</p>}
                {!hasAiRanking && <p className="text-muted-foreground">{m.review.aiUnparsed}</p>}
                {(showRaw || !hasAiRanking) ? (
                  <pre className="whitespace-pre-wrap font-sans max-h-40 overflow-y-auto text-foreground/80">{explanation.text}</pre>
                ) : (
                  <button type="button" className="text-primary hover:underline" onClick={() => setShowRaw(true)}>
                    {m.review.aiShowRaw}
                  </button>
                )}
              </div>
            </div>
          )}
          {aiError && (
            <div className="text-destructive font-mono whitespace-pre-wrap max-h-32 overflow-y-auto">
              {m.detail.failed}: {aiError}
            </div>
          )}
        </div>
      )}

      {/* Photos */}
      <div className="flex-1 min-h-0 overflow-y-auto px-4 py-3" ref={gridRef}>
        {display.length === 0 ? (
          <div className="text-sm text-muted-foreground py-6">{m.detail.filterEmpty}</div>
        ) : sectioned ? (
          sections.map(({ key, label }) => {
            const items = display.filter((g) => g.section === key);
            if (items.length === 0) return null;
            return (
              <section key={key} className="mb-4">
                <h3 className="text-[0.7rem] font-semibold uppercase tracking-wider text-muted-foreground mb-2">
                  {label} <span className="font-mono">({items.length})</span>
                </h3>
                <div className={cn("grid gap-3", gridCols[cardSize])}>{items.map(renderCard)}</div>
              </section>
            );
          })
        ) : (
          <div className={cn("grid gap-3", gridCols[cardSize])}>{display.map(renderCard)}</div>
        )}
      </div>

      <div className="px-4 py-1.5 border-t text-[0.68rem] text-muted-foreground font-mono truncate">
        {m.review.hintBar}
      </div>

      <Lightbox
        open={!!viewerItem}
        onOpenChange={(v) => !v && setViewerOpen(false)}
        previewUrl={viewerItem ? api.previewUrl(runId, viewerItem.photo.photo_id) : null}
        thumbUrl={viewerItem ? api.thumbUrl(runId, viewerItem.photo.photo_id) : null}
        filename={viewerItem?.photo.filename ?? viewerItem?.photo.photo_id ?? null}
        position={viewerItem ? { index: focusIndex, total: display.length } : undefined}
        onPrev={viewerItem && focusIndex > 0 ? () => moveFocus(-1) : undefined}
        onNext={viewerItem && focusIndex < display.length - 1 ? () => moveFocus(1) : undefined}
        onFirst={viewerItem && focusIndex > 0 ? () => moveFocus(-display.length) : undefined}
        onLast={viewerItem && focusIndex < display.length - 1 ? () => moveFocus(display.length) : undefined}
        onPrevGroup={viewerItem && nav.prev ? nav.prev : undefined}
        onNextGroup={viewerItem && nav.next ? nav.next : undefined}
        details={
          viewerItem && viewerItem.photo.final_score
            ? {
                kept: viewerItem.algo === "keep",
                overridden: isOverridden(viewerItem.algo, viewerItem.photo.photo_id, decisions),
                algoRank: all.indexOf(viewerItem) + 1,
                finalScore: viewerItem.photo.final_score,
                aiRank: aiById.get(viewerItem.photo.photo_id)?.rank,
                aiReason: aiById.get(viewerItem.photo.photo_id)?.reason,
              }
            : null
        }
        inPlace
        onToggleVerdict={
          viewerItem
            ? () =>
                set({
                  [viewerItem.photo.photo_id]: verdictOf(viewerItem).verdict === "keep" ? "drop" : "keep",
                })
            : undefined
        }
        onSetVerdict={viewerItem ? (v) => set({ [viewerItem.photo.photo_id]: v }) : undefined}
        tag={viewerItem ? tags.get(viewerItem.photo.photo_id) ?? null : null}
        onSetTag={viewerItem ? (t) => onSetTag(viewerItem.photo.photo_id, t) : undefined}
        similar={viewerItem && similar?.id === viewerItem.photo.photo_id ? similar.list : null}
        similarLoading={similarLoading}
        similarError={similarError}
        onFindSimilar={viewerItem ? () => findSimilar(viewerItem.photo.photo_id) : undefined}
        similarThumbUrl={(pid: string) => api.thumbUrl(runId, pid)}
      />

      {compareIds && (
        <CompareView
          runId={runId}
          items={compareIds
            .map((id) => all.find((g) => g.photo.photo_id === id))
            .filter((g): g is GroupPhoto => !!g)}
          verdictOf={verdictOf}
          ai={aiById}
          onSet={(id, v) => set({ [id]: v })}
          onKeepOnly={(id) => keepOnlyIds([id])}
          onClose={() => setCompareIds(null)}
        />
      )}
    </div>
  );
}

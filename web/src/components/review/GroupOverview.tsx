import { memo, useEffect, useMemo, useRef, useState } from "react";
import { Check, CheckCircle2, Trash2, Undo2 } from "lucide-react";
import { toast } from "sonner";
import { Lightbox } from "@/components/Lightbox";
import { Thumb } from "@/components/Thumb";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api";
import { decisionStore } from "@/lib/decisionsStore";
import { useM } from "@/lib/i18n";
import {
  effectiveVerdict,
  groupPhotos,
  groupSize,
  isOverridden,
  isReviewed,
  markSingles,
  reviewReasons,
  singlePhoto,
  type GroupFilter,
  type GroupSort,
  type ReviewReason,
} from "@/lib/selection";
import type { CardSize } from "@/lib/uiPrefs";
import type { CompositionPickView, Decisions, ExplanationRecord, PhotoTag, Verdict } from "@/lib/types";
import { columnCount, isTyping, modalOpen } from "@/lib/keys";
import { cn } from "@/lib/utils";

interface Props {
  runId: string;
  picks: CompositionPickView[];
  order: number[];
  decisions: Decisions;
  explanations: Readonly<Record<number, ExplanationRecord | undefined>>;
  current: number;
  filter: GroupFilter;
  sort: GroupSort;
  tile: CardSize;
  onFilter: (f: GroupFilter) => void;
  onSort: (s: GroupSort) => void;
  onTile: (t: CardSize) => void;
  onFocus: (idx: number) => void;
  onOpen: (idx: number) => void;
  tags: Map<string, PhotoTag>;
  onSetTag: (photoId: string, tag: PhotoTag) => void;
}

type Mark = Verdict | null | "flip";

const GRID_COLS: Record<CardSize, string> = {
  s: "grid-cols-[repeat(auto-fill,minmax(11rem,1fr))]",
  m: "grid-cols-[repeat(auto-fill,minmax(16rem,1fr))]",
  l: "grid-cols-[repeat(auto-fill,minmax(24rem,1fr))]",
};

/// The run's groups as a tile grid: the review queue. A single-photo group
/// holds no choice, so its tile *is* the photo and can be marked right here
/// (P/X/U/Space, hover buttons, a selection, or the full-screen viewer)
/// instead of opening a group page per photo.
export function GroupOverview({
  runId,
  picks,
  order,
  decisions,
  explanations,
  current,
  filter,
  sort,
  tile,
  onFilter,
  onSort,
  onTile,
  onFocus,
  onOpen,
  tags,
  onSetTag,
}: Props) {
  const m = useM();
  const gridRef = useRef<HTMLDivElement>(null);
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const anchorRef = useRef<number | null>(null);
  const [viewerOpen, setViewerOpen] = useState(false);

  // Single-photo groups in queue order: what the viewer steps through.
  const singles = useMemo(() => order.filter((i) => singlePhoto(picks[i])), [order, picks]);
  const counts = useMemo(() => {
    let single = 0;
    let multi = 0;
    for (const p of picks) {
      const n = groupSize(p);
      if (n === 1) single++;
      else if (n > 1) multi++;
    }
    return { single, multi, live: single + multi };
  }, [picks]);

  // Keep the cursor tile on screen as the keyboard (or the viewer) moves it.
  useEffect(() => {
    gridRef.current
      ?.querySelector(`[data-group="${current}"]`)
      ?.scrollIntoView({ block: "nearest" });
  }, [current]);

  function mark(v: Mark, idxs?: number[]) {
    const targets = idxs ?? (selected.size > 0 ? order.filter((i) => selected.has(i)) : [current]);
    const { changes, skipped } = markSingles(picks, targets, decisionStore.get(runId).decisions, v);
    const n = Object.keys(changes).length;
    if (n > 0) decisionStore.set(runId, changes);
    const bulk = targets.length > 1;
    if (n === 0 && skipped > 0) {
      toast.info(m.review.singlesOnly);
    } else if (bulk) {
      toast(m.review.marked(n, v), {
        description: skipped > 0 ? m.review.skippedMulti(skipped) : undefined,
        duration: 2500,
      });
    }
    // Marking the photo under the cursor walks on, so a run of single photos
    // can be culled with P/X alone.
    if (!idxs && selected.size === 0 && n > 0 && v !== null && v !== "flip") {
      const pos = order.indexOf(current);
      if (pos >= 0 && pos < order.length - 1) onFocus(order[pos + 1]);
    }
  }

  function onTileClick(e: React.MouseEvent, idx: number) {
    if (e.shiftKey && anchorRef.current !== null) {
      const a = order.indexOf(anchorRef.current);
      const b = order.indexOf(idx);
      if (a >= 0 && b >= 0) {
        const [lo, hi] = a < b ? [a, b] : [b, a];
        setSelected((prev) => new Set([...prev, ...order.slice(lo, hi + 1)]));
      }
    } else if (e.ctrlKey || e.metaKey) {
      setSelected((prev) => {
        const next = new Set(prev);
        if (next.has(idx)) next.delete(idx);
        else next.add(idx);
        return next;
      });
      anchorRef.current = idx;
    } else {
      anchorRef.current = idx;
    }
    onFocus(idx);
  }

  function openTile(idx: number) {
    onFocus(idx);
    if (singlePhoto(picks[idx])) setViewerOpen(true);
    else onOpen(idx);
  }

  // Overview keys. Registered on every render so handlers see fresh state,
  // in the capture phase so they run before the page-level handler (Esc to
  // exit, G, undo), which skips keys handled here — Esc first clears a
  // selection. An open dialog (the viewer) still gets its keys: modalOpen().
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || isTyping(e) || modalOpen() || e.altKey) return;
      const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
      if ((e.ctrlKey || e.metaKey) && k === "a") {
        e.preventDefault();
        setSelected(new Set(order));
        return;
      }
      if (e.ctrlKey || e.metaKey) return;
      if (k === "Escape") {
        if (selected.size > 0) {
          e.preventDefault();
          setSelected(new Set());
        }
        return;
      }
      if (order.length === 0) return;
      const pos = Math.max(0, order.indexOf(current));
      const cols = columnCount(gridRef.current);
      let next: number | null = null;
      let handled = true;
      switch (k) {
        case "ArrowRight":
        case "j":
          next = pos + 1;
          break;
        case "ArrowLeft":
        case "k":
          next = pos - 1;
          break;
        case "ArrowDown":
          next = pos + cols;
          break;
        case "ArrowUp":
          next = pos - cols;
          break;
        case "Home":
          next = 0;
          break;
        case "End":
          next = order.length - 1;
          break;
        case "Enter":
          onOpen(order.includes(current) ? current : order[0]);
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
          mark("flip");
          break;
        case "z":
          openTile(order.includes(current) ? current : order[0]);
          break;
        default:
          handled = false;
      }
      if (!handled) return;
      e.preventDefault();
      if (next !== null) onFocus(order[Math.max(0, Math.min(order.length - 1, next))]);
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  });

  const filters: [GroupFilter, string][] = [
    ["needs", m.review.filterNeeds],
    ["unreviewed", m.review.filterUnreviewed],
    ["multi", `${m.review.filterMulti} · ${counts.multi}`],
    ["single", `${m.review.filterSingle} · ${counts.single}`],
    ["all", m.review.filterAll],
  ];

  // Full-screen viewer over the single photos, following the cursor.
  const viewerItem = viewerOpen ? singlePhoto(picks[current]) : undefined;
  const viewerPos = singles.indexOf(current);
  const step = (to: number) => {
    const i = Math.max(0, Math.min(singles.length - 1, to));
    if (singles[i] !== undefined) onFocus(singles[i]);
  };

  return (
    <div className="flex flex-col min-h-0 flex-1">
      <div className="px-4 py-2 flex items-center gap-1.5 flex-wrap border-b text-xs">
        {filters.map(([f, label]) => (
          <button
            key={f}
            type="button"
            onClick={() => onFilter(f)}
            className={cn(
              "rounded-full border px-3 py-1 transition-colors",
              filter === f ? "bg-primary text-primary-foreground border-primary" : "hover:bg-muted"
            )}
          >
            {label}
          </button>
        ))}
        <div className="ml-3 inline-flex rounded-md border bg-muted/50 p-0.5">
          {(
            [
              ["priority", m.review.sortPriority],
              ["time", m.review.sortTime],
            ] as [GroupSort, string][]
          ).map(([s, label]) => (
            <button
              key={s}
              type="button"
              onClick={() => onSort(s)}
              className={cn(
                "rounded px-2.5 py-0.5",
                sort === s ? "bg-background shadow-sm" : "text-muted-foreground hover:text-foreground"
              )}
            >
              {label}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-0.5 ml-2">
          {(["s", "m", "l"] as const).map((sz) => (
            <Button
              key={sz}
              variant={tile === sz ? "default" : "outline"}
              size="sm"
              className="h-6 w-6 p-0 text-[0.62rem] font-mono"
              onClick={() => onTile(sz)}
              title={m.review.tileSize}
              aria-pressed={tile === sz}
            >
              {sz.toUpperCase()}
            </Button>
          ))}
        </div>
        {selected.size > 0 ? (
          <div className="ml-auto flex items-center gap-1 px-2 py-0.5 rounded-md bg-sky-50 dark:bg-sky-950/30 border border-sky-200/60 dark:border-sky-800/60">
            <span className="font-mono text-sky-900 dark:text-sky-200">{m.review.selectedGroups(selected.size)}</span>
            <Button size="sm" variant="ghost" className="h-6 text-xs px-2" onClick={() => mark("keep")}>
              {m.review.keepKey}
            </Button>
            <Button size="sm" variant="ghost" className="h-6 text-xs px-2" onClick={() => mark("drop")}>
              {m.review.dropKey}
            </Button>
            <Button size="sm" variant="ghost" className="h-6 text-xs px-2" onClick={() => mark(null)}>
              {m.review.resetKey}
            </Button>
            <Button
              size="sm"
              variant="ghost"
              className="h-6 text-xs px-2"
              onClick={() => setSelected(new Set())}
              title={m.review.clearSelection}
            >
              ✕
            </Button>
          </div>
        ) : (
          <span className="ml-auto font-mono tabular-nums text-muted-foreground">
            {order.length}/{counts.live}
          </span>
        )}
      </div>
      <div className="flex-1 min-h-0 overflow-y-auto p-4">
        {order.length === 0 ? (
          <div className="py-16 text-center text-sm text-muted-foreground">
            {filter === "all" || filter === "single" || filter === "multi"
              ? m.review.queueEmpty
              : m.review.queueDone}
          </div>
        ) : (
          <div ref={gridRef} className={cn("grid gap-3", GRID_COLS[tile])}>
            {order.map((idx) => (
              <GroupTile
                key={idx}
                runId={runId}
                pick={picks[idx]}
                decisions={decisions}
                explanation={explanations[picks[idx].index]}
                current={idx === current}
                selected={selected.has(idx)}
                idx={idx}
                onClick={onTileClick}
                onOpen={openTile}
                onMark={mark}
              />
            ))}
          </div>
        )}
      </div>
      <div className="px-4 py-1.5 border-t text-[0.68rem] text-muted-foreground font-mono truncate">
        {m.review.overviewHint}
      </div>

      <Lightbox
        open={!!viewerItem}
        onOpenChange={(v) => !v && setViewerOpen(false)}
        previewUrl={viewerItem ? api.previewUrl(runId, viewerItem.photo.photo_id) : null}
        thumbUrl={viewerItem ? api.thumbUrl(runId, viewerItem.photo.photo_id) : null}
        filename={viewerItem?.photo.filename ?? viewerItem?.photo.photo_id ?? null}
        position={viewerItem && viewerPos >= 0 ? { index: viewerPos, total: singles.length } : undefined}
        onPrev={viewerItem && viewerPos > 0 ? () => step(viewerPos - 1) : undefined}
        onNext={viewerItem && viewerPos < singles.length - 1 ? () => step(viewerPos + 1) : undefined}
        onFirst={viewerItem && viewerPos > 0 ? () => step(0) : undefined}
        onLast={viewerItem && viewerPos < singles.length - 1 ? () => step(singles.length - 1) : undefined}
        details={
          viewerItem && viewerItem.photo.final_score
            ? {
                kept: viewerItem.algo === "keep",
                overridden: isOverridden(viewerItem.algo, viewerItem.photo.photo_id, decisions),
                algoRank: 1,
                finalScore: viewerItem.photo.final_score,
              }
            : null
        }
        inPlace
        onToggleVerdict={viewerItem ? () => mark("flip", [current]) : undefined}
        onSetVerdict={
          viewerItem
            ? (v) => {
                mark(v, [current]);
                // Walk on to the next single photo, as on the grid.
                if (v !== null && viewerPos >= 0 && viewerPos < singles.length - 1) step(viewerPos + 1);
              }
            : undefined
        }
        tag={viewerItem ? tags.get(viewerItem.photo.photo_id) ?? null : null}
        onSetTag={viewerItem ? (t) => onSetTag(viewerItem.photo.photo_id, t) : undefined}
      />
    </div>
  );
}

const GroupTile = memo(function GroupTile({
  runId,
  pick,
  decisions,
  explanation,
  current,
  selected,
  idx,
  onClick,
  onOpen,
  onMark,
}: {
  runId: string;
  pick: CompositionPickView;
  decisions: Decisions;
  explanation?: ExplanationRecord;
  current: boolean;
  selected: boolean;
  idx: number;
  onClick: (e: React.MouseEvent, idx: number) => void;
  onOpen: (idx: number) => void;
  onMark: (v: Mark, idxs?: number[]) => void;
}) {
  const m = useM();
  const photos = groupPhotos(pick);
  const kept = photos.filter((g) => effectiveVerdict(g.algo, g.photo.photo_id, decisions) === "keep");
  const cover = kept[0] ?? photos[0];
  const single = photos.length === 1 ? photos[0] : undefined;
  const singleDropped = !!single && kept.length === 0;
  const singleDecided = !!single && decisions.has(single.photo.photo_id);
  const reviewed = photos.length > 1 && isReviewed(pick, decisions);
  const reasons = reviewed ? [] : reviewReasons(pick, explanation);
  // Quick actions never bubble to the tile (which would move the cursor).
  const quick = (v: Mark) => (e: React.MouseEvent) => {
    e.stopPropagation();
    onMark(v, [idx]);
  };
  return (
    <div
      role="button"
      tabIndex={-1}
      data-group={idx}
      onClick={(e) => onClick(e, idx)}
      onDoubleClick={() => onOpen(idx)}
      className={cn(
        "group/tile relative text-left rounded-lg border bg-card overflow-hidden transition-shadow cursor-pointer select-none [content-visibility:auto] [contain-intrinsic-size:auto_14rem]",
        current ? "ring-2 ring-primary ring-offset-2 ring-offset-background" : "hover:shadow-md",
        selected && "border-sky-500 bg-sky-50 dark:bg-sky-950/30",
        reviewed && !current && !selected && "opacity-75"
      )}
    >
      <div className="relative aspect-[4/3] bg-muted">
        {cover && (
          <div className={cn("absolute inset-0 transition", singleDropped && "opacity-40 grayscale")}>
            <Thumb src={api.thumbUrl(runId, cover.photo.photo_id)} alt={cover.photo.filename ?? ""} />
          </div>
        )}
        {!single && (
          <span className="absolute top-1.5 right-1.5 rounded-full bg-foreground/80 text-background text-[0.65rem] font-mono font-semibold px-1.5 py-0.5 tabular-nums">
            {photos.length}
          </span>
        )}
        {single ? (
          <span
            className={cn(
              "absolute bottom-1.5 left-1.5 inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[0.62rem] font-semibold text-white",
              singleDropped ? "bg-destructive" : "bg-[var(--success)]"
            )}
          >
            {singleDropped ? <Trash2 className="h-3 w-3" /> : <Check className="h-3 w-3" />}
            {singleDropped ? m.review.drop : m.review.keep}
            {singleDecided && <span className="font-normal opacity-90">· {m.review.yours}</span>}
          </span>
        ) : (
          <span
            className={cn(
              "absolute bottom-1.5 left-1.5 rounded px-1.5 py-0.5 text-[0.62rem] font-semibold text-white",
              kept.length > 0 ? "bg-[var(--success)]" : "bg-foreground/60"
            )}
          >
            {kept.length} {m.groupCard.keptSuffix}
          </span>
        )}
        {selected ? (
          <CheckCircle2
            className="absolute top-1.5 left-1.5 h-5 w-5 text-white drop-shadow fill-sky-500"
            aria-label={m.review.selected(1)}
          />
        ) : (
          reviewed && (
            <CheckCircle2
              className="absolute top-1.5 left-1.5 h-5 w-5 text-white drop-shadow fill-[var(--success)]"
              aria-label={m.review.reviewed}
            />
          )
        )}
        {/* Second-best frame peeks in the corner so near-duplicates read at a glance. */}
        {photos.length > 1 && photos[1] && photos[1] !== cover && (
          <div className="absolute bottom-1.5 right-1.5 h-10 w-14 rounded border border-white/70 overflow-hidden shadow">
            <Thumb src={api.thumbUrl(runId, photos[1].photo.photo_id)} alt="" />
          </div>
        )}
        {/* A single photo is marked right on its tile. */}
        {single && (
          <div
            className={cn(
              "absolute top-1.5 right-1.5 flex gap-1 transition-opacity",
              current ? "opacity-100" : "opacity-0 group-hover/tile:opacity-100"
            )}
          >
            <TileAction
              title={m.review.keepKey}
              active={!singleDropped}
              tone="keep"
              onClick={quick("keep")}
            >
              <Check className="h-3.5 w-3.5" />
            </TileAction>
            <TileAction
              title={m.review.dropKey}
              active={singleDropped}
              tone="drop"
              onClick={quick("drop")}
            >
              <Trash2 className="h-3.5 w-3.5" />
            </TileAction>
            {singleDecided && (
              <TileAction title={m.review.resetKey} onClick={quick(null)}>
                <Undo2 className="h-3.5 w-3.5" />
              </TileAction>
            )}
          </div>
        )}
      </div>
      <div className="px-2 py-1.5 space-y-1">
        <div className="text-[0.7rem] font-mono text-muted-foreground truncate">
          #{pick.index + 1} · {single ? (single.photo.filename ?? pick.scene) : pick.scene}
        </div>
        {reasons.length > 0 && <ReasonChips reasons={reasons} />}
      </div>
    </div>
  );
});

function TileAction({
  title,
  active,
  tone,
  onClick,
  children,
}: {
  title: string;
  active?: boolean;
  tone?: "keep" | "drop";
  onClick: (e: React.MouseEvent) => void;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      title={title}
      aria-label={title}
      onClick={onClick}
      onDoubleClick={(e) => e.stopPropagation()}
      className={cn(
        "grid place-items-center h-6 w-6 rounded-full shadow ring-1 ring-black/10 transition-colors",
        active && tone === "keep"
          ? "bg-[var(--success)] text-white"
          : active && tone === "drop"
            ? "bg-destructive text-white"
            : "bg-background/90 text-foreground hover:bg-background"
      )}
    >
      {children}
    </button>
  );
}

export function ReasonChips({ reasons }: { reasons: ReviewReason[] }) {
  const m = useM();
  return (
    <div className="flex flex-wrap gap-1">
      {reasons.map((r) => (
        <span
          key={r}
          title={m.review.reasonHint[r]}
          className={cn(
            "rounded px-1.5 py-0.5 text-[0.6rem] font-medium",
            r === "eyes" && "bg-amber-500/15 text-amber-700 dark:text-amber-400",
            r === "ai" && "bg-primary/15 text-primary",
            r === "close" && "bg-sky-500/15 text-sky-700 dark:text-sky-400",
            r === "large" && "bg-muted text-muted-foreground"
          )}
        >
          {m.review.reason[r]}
        </span>
      ))}
    </div>
  );
}

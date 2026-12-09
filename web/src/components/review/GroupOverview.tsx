import { memo, useEffect, useRef } from "react";
import { CheckCircle2 } from "lucide-react";
import { Thumb } from "@/components/Thumb";
import { api } from "@/lib/api";
import { useM } from "@/lib/i18n";
import {
  effectiveVerdict,
  groupPhotos,
  isReviewed,
  reviewReasons,
  type GroupFilter,
  type GroupSort,
  type ReviewReason,
} from "@/lib/selection";
import type { CompositionPickView, Decisions, ExplanationRecord } from "@/lib/types";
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
  onFilter: (f: GroupFilter) => void;
  onSort: (s: GroupSort) => void;
  onFocus: (idx: number) => void;
  onOpen: (idx: number) => void;
}

export function GroupOverview({
  runId,
  picks,
  order,
  decisions,
  explanations,
  current,
  filter,
  sort,
  onFilter,
  onSort,
  onFocus,
  onOpen,
}: Props) {
  const m = useM();
  const gridRef = useRef<HTMLDivElement>(null);

  // Keep the cursor tile on screen as the keyboard moves it.
  useEffect(() => {
    gridRef.current
      ?.querySelector(`[data-group="${current}"]`)
      ?.scrollIntoView({ block: "nearest" });
  }, [current]);

  // ←/→ move the cursor, ↑/↓ by a row, Enter opens.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || isTyping(e) || modalOpen() || e.ctrlKey || e.metaKey || e.altKey) return;
      if (order.length === 0) return;
      const pos = Math.max(0, order.indexOf(current));
      const cols = columnCount(gridRef.current);
      let next: number | null = null;
      if (e.key === "ArrowRight" || e.key.toLowerCase() === "j") next = pos + 1;
      else if (e.key === "ArrowLeft" || e.key.toLowerCase() === "k") next = pos - 1;
      else if (e.key === "ArrowDown") next = pos + cols;
      else if (e.key === "ArrowUp") next = pos - cols;
      else if (e.key === "Home") next = 0;
      else if (e.key === "End") next = order.length - 1;
      else if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        onOpen(order.includes(current) ? current : order[0]);
        return;
      }
      if (next === null) return;
      e.preventDefault();
      onFocus(order[Math.max(0, Math.min(order.length - 1, next))]);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [order, current, onFocus, onOpen]);

  const filters: [GroupFilter, string][] = [
    ["needs", m.review.filterNeeds],
    ["unreviewed", m.review.filterUnreviewed],
    ["multi", m.review.filterMulti],
    ["all", m.review.filterAll],
  ];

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
        <span className="ml-auto font-mono tabular-nums text-muted-foreground">
          {order.length}/{picks.length}
        </span>
      </div>
      <div className="flex-1 min-h-0 overflow-y-auto p-4">
        {order.length === 0 ? (
          <div className="py-16 text-center text-sm text-muted-foreground">
            {filter === "all" ? m.review.queueEmpty : m.review.queueDone}
          </div>
        ) : (
          <div
            ref={gridRef}
            className="grid gap-3 grid-cols-[repeat(auto-fill,minmax(11rem,1fr))]"
          >
            {order.map((idx) => (
              <GroupTile
                key={idx}
                runId={runId}
                pick={picks[idx]}
                decisions={decisions}
                explanation={explanations[picks[idx].index]}
                current={idx === current}
                onOpen={onOpen}
                onFocus={onFocus}
                idx={idx}
              />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

const GroupTile = memo(function GroupTile({
  runId,
  pick,
  decisions,
  explanation,
  current,
  idx,
  onOpen,
  onFocus,
}: {
  runId: string;
  pick: CompositionPickView;
  decisions: Decisions;
  explanation?: ExplanationRecord;
  current: boolean;
  idx: number;
  onOpen: (idx: number) => void;
  onFocus: (idx: number) => void;
}) {
  const m = useM();
  const photos = groupPhotos(pick);
  const kept = photos.filter((g) => effectiveVerdict(g.algo, g.photo.photo_id, decisions) === "keep");
  const cover = kept[0] ?? photos[0];
  const reviewed = photos.length > 1 && isReviewed(pick, decisions);
  const reasons = reviewed ? [] : reviewReasons(pick, explanation);
  return (
    <button
      type="button"
      data-group={idx}
      onClick={() => onFocus(idx)}
      onDoubleClick={() => onOpen(idx)}
      onKeyDown={(e) => e.key === "Enter" && e.stopPropagation()}
      className={cn(
        "text-left rounded-lg border bg-card overflow-hidden transition-shadow [content-visibility:auto] [contain-intrinsic-size:auto_14rem]",
        current ? "ring-2 ring-primary ring-offset-2 ring-offset-background" : "hover:shadow-md",
        reviewed && !current && "opacity-75"
      )}
    >
      <div className="relative aspect-[4/3] bg-muted">
        {cover && <Thumb src={api.thumbUrl(runId, cover.photo.photo_id)} alt={cover.photo.filename ?? ""} />}
        <span className="absolute top-1.5 right-1.5 rounded-full bg-foreground/80 text-background text-[0.65rem] font-mono font-semibold px-1.5 py-0.5 tabular-nums">
          {photos.length}
        </span>
        <span
          className={cn(
            "absolute bottom-1.5 left-1.5 rounded px-1.5 py-0.5 text-[0.62rem] font-semibold text-white",
            kept.length > 0 ? "bg-[var(--success)]" : "bg-foreground/60"
          )}
        >
          {kept.length} {m.groupCard.keptSuffix}
        </span>
        {reviewed && (
          <CheckCircle2
            className="absolute top-1.5 left-1.5 h-5 w-5 text-white drop-shadow fill-[var(--success)]"
            aria-label={m.review.reviewed}
          />
        )}
        {/* Second-best frame peeks in the corner so near-duplicates read at a glance. */}
        {photos.length > 1 && photos[1] && photos[1] !== cover && (
          <div className="absolute bottom-1.5 right-1.5 h-10 w-14 rounded border border-white/70 overflow-hidden shadow">
            <Thumb src={api.thumbUrl(runId, photos[1].photo.photo_id)} alt="" />
          </div>
        )}
      </div>
      <div className="px-2 py-1.5 space-y-1">
        <div className="text-[0.7rem] font-mono text-muted-foreground">
          #{pick.index + 1} · {pick.scene}
        </div>
        {reasons.length > 0 && <ReasonChips reasons={reasons} />}
      </div>
    </button>
  );
});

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

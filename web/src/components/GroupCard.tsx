import { memo } from "react";
import { CheckCircle2 } from "lucide-react";
import { cn } from "@/lib/utils";
import { effectiveVerdict, groupPhotos, isOverridden, isReviewed } from "@/lib/selection";
import type { CompositionPickView, Decisions } from "@/lib/types";
import { api } from "@/lib/api";
import { useM } from "@/lib/i18n";
import { Thumb } from "./Thumb";

interface Props {
  runId: string;
  pick: CompositionPickView;
  decisions: Decisions;
  onClick: () => void;
}

function GroupCardImpl({ runId, pick, decisions, onClick }: Props) {
  const m = useM();
  const photos = groupPhotos(pick);
  const total = photos.length;
  const keptCount = photos.filter(
    (g) => effectiveVerdict(g.algo, g.photo.photo_id, decisions) === "keep"
  ).length;
  const rep = pick.kept[0] || pick.rejected[0];
  const thumb = rep ? api.thumbUrl(runId, rep.photo_id) : "";
  // Photos whose verdict the user changed (both directions).
  const overrideCount = photos.filter((g) => isOverridden(g.algo, g.photo.photo_id, decisions)).length;
  const reviewed = total > 1 && isReviewed(pick, decisions);

  return (
    <button
      onClick={onClick}
      className="group shrink-0 w-44 cursor-pointer text-left transition-transform hover:-translate-y-1"
    >
      <div className="relative h-32 w-40 mx-auto">
        {total >= 3 && (
          // Use --muted (dark-mode-aware) instead of a hardcoded light oklch
          // so the back layer stays visible against dark backgrounds.
          <div className="absolute inset-0 rounded-lg border border-border bg-muted shadow-sm rotate-[-1.8deg] translate-x-[11px] translate-y-[9px]" />
        )}
        {total >= 2 && (
          <div className="absolute inset-0 rounded-lg border border-border bg-card shadow-sm rotate-[2.5deg] translate-x-[6px] translate-y-[5px]" />
        )}
        <div className="absolute inset-0 rounded-lg border border-border overflow-hidden bg-muted shadow-md z-10">
          {thumb && (
            <Thumb
              src={thumb}
              alt={
                rep?.filename
                  ? `${rep.filename} — ${pick.scene} group #${pick.index + 1}`
                  : `${pick.scene} group #${pick.index + 1}`
              }
            />
          )}
        </div>
        <span className="absolute z-20 top-2 right-2 bg-foreground/80 text-background text-[0.7rem] font-semibold font-mono px-2 py-0.5 rounded-full tabular-nums">
          {total}
        </span>
        <span
          className={cn(
            "absolute z-20 bottom-2 left-2 text-[0.65rem] font-semibold uppercase tracking-wider px-2 py-0.5 rounded text-white",
            keptCount > 0 ? "bg-[var(--success)]" : "bg-foreground/60"
          )}
        >
          {keptCount} {m.groupCard.keptSuffix}
        </span>
        {reviewed && (
          <CheckCircle2 className="absolute z-20 top-2 left-2 h-5 w-5 text-white drop-shadow fill-[var(--success)]" />
        )}
        {overrideCount > 0 && (
          <span className="absolute z-20 bottom-2 right-2 bg-primary text-primary-foreground text-[0.65rem] font-semibold uppercase tracking-wider px-2 py-0.5 rounded">
            +{overrideCount}
          </span>
        )}
      </div>
      <div className="mt-4 text-center space-y-0.5">
        <div className="text-xs font-mono text-muted-foreground">
          #{pick.index + 1} · {pick.scene}
        </div>
        <div
          className="text-xs text-foreground truncate px-1"
          title={rep?.filename ?? undefined}
        >
          {rep?.filename ?? "(empty)"}
        </div>
      </div>
    </button>
  );
}

/// Memoized: this card lives in a virtualized strip; without memo every
/// unrelated parent re-render (e.g. an override flip on a different group)
/// re-renders all visible cards. Cheap equality on `pick` (stable ref from
/// the report) + `decisions` (a Map replaced only when a decision changes).
export const GroupCard = memo(GroupCardImpl);

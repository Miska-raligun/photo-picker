import { memo } from "react";
import { Check, EyeOff, Flag, Maximize2, Star, Trash2, Undo2 } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Thumb } from "@/components/Thumb";
import { api } from "@/lib/api";
import { useM } from "@/lib/i18n";
import type { GroupPhoto } from "@/lib/selection";
import type { AiRankEntry, PhotoTag, Verdict } from "@/lib/types";
import { cn } from "@/lib/utils";
import { ScoreBreakdown } from "./ScoreBreakdown";

interface Props {
  runId: string;
  item: GroupPhoto;
  /// The verdict that will be applied: the user's decision, else the algorithm's.
  verdict: Verdict;
  /// The user has decided on this photo (agreeing or not).
  decided: boolean;
  /// The user's decision differs from the algorithm's.
  overridden: boolean;
  focused: boolean;
  selected: boolean;
  widthClass: string;
  tag?: PhotoTag;
  ai?: AiRankEntry;
  onClick: (e: React.MouseEvent) => void;
  onOpen: () => void;
  onSet: (v: Verdict | null) => void;
  onKeepOnly: () => void;
  onToggleFlag: () => void;
}

function ReviewPhotoCardImpl({
  runId,
  item,
  verdict,
  decided,
  overridden,
  focused,
  selected,
  widthClass,
  tag,
  ai,
  onClick,
  onOpen,
  onSet,
  onKeepOnly,
  onToggleFlag,
}: Props) {
  const m = useM();
  const { photo } = item;
  const fs = photo.final_score;
  const keep = verdict === "keep";
  const closed = fs?.closed_eyes ?? 0;

  // Quick actions never bubble to the card (which would move focus/selection).
  const quick = (fn: () => void) => (e: React.MouseEvent) => {
    e.stopPropagation();
    fn();
  };

  return (
    <div
      data-photo-id={photo.photo_id}
      onClick={onClick}
      onDoubleClick={onOpen}
      className={cn(
        "group relative shrink-0 rounded-lg border-2 bg-card overflow-hidden flex flex-col transition-[opacity,box-shadow,border-color] select-none cursor-pointer",
        widthClass,
        keep ? "border-[var(--success)]" : "border-transparent",
        !keep && !focused && !selected && "opacity-60 hover:opacity-90",
        selected && "border-sky-500 ring-2 ring-sky-300/60",
        focused && "ring-2 ring-primary ring-offset-2 ring-offset-background opacity-100"
      )}
    >
      <div className="relative aspect-[4/3] bg-muted">
        <Thumb
          src={api.thumbUrl(runId, photo.photo_id)}
          alt={photo.filename ?? photo.photo_id}
          imgClassName="object-contain bg-black/5"
        />
        <Badge
          className={cn(
            "absolute top-2 right-2 text-[0.62rem] font-semibold uppercase tracking-wider gap-1",
            keep ? "bg-[var(--success)] text-white" : "bg-destructive text-white"
          )}
          title={decided ? m.review.yours : undefined}
        >
          {keep ? m.review.keep : m.review.drop}
          {decided && (
            <span
              aria-label={m.review.yours}
              className={cn("h-1.5 w-1.5 rounded-full", overridden ? "bg-amber-300" : "bg-white/80")}
            />
          )}
        </Badge>
        <div className="absolute top-2 left-2 flex flex-col items-start gap-1">
          {ai && (
            <Badge className="text-[0.62rem] font-semibold bg-primary text-primary-foreground">
              {m.review.aiRank(ai.rank)}
            </Badge>
          )}
          {photo.burst && photo.burst.size > 1 && (
            <Badge variant="secondary" className="text-[0.6rem] font-mono bg-black/55 text-white border-0">
              {m.review.burstBadge(photo.burst.rank, photo.burst.size)}
            </Badge>
          )}
        </div>
        {tag?.flag && (
          <span className="absolute bottom-2 left-2 rounded-md bg-amber-500/90 text-white p-1">
            <Flag className="h-3.5 w-3.5 fill-current" />
          </span>
        )}
        {/* Hover / focus quick actions. */}
        <div
          className={cn(
            "absolute bottom-2 right-2 flex gap-1 transition-opacity",
            focused ? "opacity-100" : "opacity-0 group-hover:opacity-100"
          )}
        >
          <QuickButton label={m.review.keepKey} onClick={quick(() => onSet("keep"))} active={keep}>
            <Check className="h-3.5 w-3.5" />
          </QuickButton>
          <QuickButton label={m.review.dropKey} onClick={quick(() => onSet("drop"))} active={!keep}>
            <Trash2 className="h-3.5 w-3.5" />
          </QuickButton>
          <QuickButton label={m.review.keepOnlyKey} onClick={quick(onKeepOnly)}>
            <Star className="h-3.5 w-3.5" />
          </QuickButton>
          {decided && (
            <QuickButton label={m.review.resetKey} onClick={quick(() => onSet(null))}>
              <Undo2 className="h-3.5 w-3.5" />
            </QuickButton>
          )}
          <QuickButton label={tag?.flag ? m.detail.unflag : m.detail.flag} onClick={quick(onToggleFlag)}>
            <Flag className={cn("h-3.5 w-3.5", tag?.flag && "fill-current")} />
          </QuickButton>
          <QuickButton label={m.review.viewHint} onClick={quick(onOpen)}>
            <Maximize2 className="h-3.5 w-3.5" />
          </QuickButton>
        </div>
      </div>
      <div className="p-2.5 space-y-1.5 flex flex-col flex-1">
        <div className="flex items-center gap-1.5 min-w-0">
          <span
            className="text-xs font-medium truncate leading-tight flex-1 min-w-0"
            title={photo.filename ?? photo.photo_id}
          >
            {photo.filename ?? photo.photo_id.slice(0, 8)}
          </span>
          {closed > 0 && (
            <span
              className="inline-flex items-center gap-0.5 text-[0.62rem] text-amber-700 dark:text-amber-400 shrink-0"
              title={m.review.closedEyes(closed)}
            >
              <EyeOff className="h-3 w-3" />
              {closed}
            </span>
          )}
        </div>
        {fs && (
          <div title={fs.profile === "burst" ? m.review.burstScoreHint : undefined}>
            <ScoreBreakdown fs={fs} />
          </div>
        )}
        {ai?.reason && (
          <div className="border-l-2 border-primary bg-primary/5 rounded-r px-2 py-1 text-[0.7rem] leading-snug text-foreground/80">
            {ai.reason}
          </div>
        )}
        {tag?.note?.trim() && (
          <div className="border-l-2 border-amber-500 bg-amber-500/5 rounded-r px-2 py-1 text-[0.7rem] leading-snug whitespace-pre-wrap">
            {tag.note}
          </div>
        )}
      </div>
    </div>
  );
}

function QuickButton({
  label,
  onClick,
  active,
  children,
}: {
  label: string;
  onClick: (e: React.MouseEvent) => void;
  active?: boolean;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      title={label}
      aria-label={label}
      onClick={onClick}
      onDoubleClick={(e) => e.stopPropagation()}
      className={cn(
        "rounded-md backdrop-blur-sm p-1.5 text-white transition-colors",
        active ? "bg-black/80" : "bg-black/50 hover:bg-black/75"
      )}
    >
      {children}
    </button>
  );
}

/// Memoized: a group can hold dozens of cards and every decision re-renders
/// the page; only the cards whose props changed need to.
export const ReviewPhotoCard = memo(ReviewPhotoCardImpl);

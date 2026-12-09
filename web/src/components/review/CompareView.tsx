import { useEffect, useRef, useState } from "react";
import { Check, Loader2, Minus, Plus, RotateCcw, Star, Trash2, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api";
import { useM } from "@/lib/i18n";
import type { GroupPhoto } from "@/lib/selection";
import type { AiRankEntry, Verdict } from "@/lib/types";
import { cn } from "@/lib/utils";

const ZOOM_MAX = 10;
const PREVIEW_EDGE = 2560;

interface Props {
  runId: string;
  items: GroupPhoto[];
  verdictOf: (item: GroupPhoto) => { verdict: Verdict; decided: boolean };
  ai: ReadonlyMap<string, AiRankEntry>;
  onSet: (photoId: string, v: Verdict | null) => void;
  onKeepOnly: (photoId: string) => void;
  onClose: () => void;
}

/// 2–4 photos side by side with one shared zoom/pan, so the same spot (an
/// eye, a fingertip) can be checked across a burst at once.
export function CompareView({ runId, items, verdictOf, ai, onSet, onKeepOnly, onClose }: Props) {
  const m = useM();
  const [active, setActive] = useState(0);
  const [scale, setScale] = useState(1);
  const [pos, setPos] = useState({ x: 0, y: 0 });
  const drag = useRef<{ px: number; py: number; x: number; y: number } | null>(null);
  const [dragging, setDragging] = useState(false);
  const activeItem = items[Math.min(active, items.length - 1)];

  function reset() {
    setScale(1);
    setPos({ x: 0, y: 0 });
  }

  /// Zoom by `factor` around an anchor given relative to a pane's centre;
  /// panes are the same size, so the same transform lines them all up.
  function zoomBy(factor: number, ax = 0, ay = 0) {
    const next = Math.max(1, Math.min(ZOOM_MAX, scale * factor));
    if (next === scale) return;
    const k = next / scale;
    setScale(next);
    setPos(next <= 1.001 ? { x: 0, y: 0 } : { x: ax - (ax - pos.x) * k, y: ay - (ay - pos.y) * k });
  }

  function anchorOf(e: React.MouseEvent) {
    const r = (e.currentTarget as HTMLElement).getBoundingClientRect();
    return { x: e.clientX - r.left - r.width / 2, y: e.clientY - r.top - r.height / 2 };
  }

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = (e.target as HTMLElement | null)?.tagName;
      if (t === "INPUT" || t === "TEXTAREA" || t === "SELECT") return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const id = activeItem?.photo.photo_id;
      const k = e.key.toLowerCase();
      let handled = true;
      if (e.key === "Escape") onClose();
      else if (/^[1-4]$/.test(e.key) && Number(e.key) <= items.length) setActive(Number(e.key) - 1);
      else if (e.key === "ArrowRight" || e.key === "Tab") setActive((a) => (a + 1) % items.length);
      else if (e.key === "ArrowLeft") setActive((a) => (a - 1 + items.length) % items.length);
      else if (e.key === "+" || e.key === "=") zoomBy(1.25);
      else if (e.key === "-" || e.key === "_") zoomBy(1 / 1.25);
      else if (e.key === "0") reset();
      else if (id && k === "p") onSet(id, "keep");
      else if (id && k === "x") onSet(id, "drop");
      else if (id && k === "u") onSet(id, null);
      else if (id && k === "o") onKeepOnly(id);
      else if (id && e.key === " ") onSet(id, verdictOf(activeItem).verdict === "keep" ? "drop" : "keep");
      else handled = false;
      if (handled) {
        e.preventDefault();
        e.stopPropagation();
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  });

  const cols = items.length === 3 ? "grid-cols-3" : "grid-cols-2";
  const rows = items.length === 4 ? "grid-rows-2" : "grid-rows-1";

  return (
    <div className="fixed inset-0 z-50 bg-neutral-950 text-white flex flex-col" role="dialog" aria-modal="true">
      <div className="flex items-center gap-3 px-4 py-2 border-b border-white/10 text-sm">
        <span className="font-semibold">{m.review.compareTitle(items.length)}</span>
        <span className="text-xs text-white/50 hidden md:inline">{m.review.compareHintBar}</span>
        <div className="ml-auto flex items-center gap-1">
          <Button variant="ghost" size="sm" className="text-white hover:bg-white/10" onClick={() => zoomBy(1 / 1.25)} aria-label="zoom out">
            <Minus className="h-4 w-4" />
          </Button>
          <span className="font-mono text-xs tabular-nums w-10 text-center">{scale.toFixed(1)}×</span>
          <Button variant="ghost" size="sm" className="text-white hover:bg-white/10" onClick={() => zoomBy(1.25)} aria-label="zoom in">
            <Plus className="h-4 w-4" />
          </Button>
          <Button variant="ghost" size="sm" className="text-white hover:bg-white/10" onClick={reset} aria-label="reset zoom">
            <RotateCcw className="h-4 w-4" />
          </Button>
          <Button variant="ghost" size="sm" className="text-white hover:bg-white/10" onClick={onClose} aria-label={m.review.close}>
            <X className="h-4 w-4" />
          </Button>
        </div>
      </div>
      <div className={cn("grid flex-1 min-h-0 gap-1 p-1", cols, rows)}>
        {items.map((item, i) => {
          const { verdict, decided } = verdictOf(item);
          const keep = verdict === "keep";
          const fs = item.photo.final_score;
          const rank = ai.get(item.photo.photo_id);
          return (
            <div
              key={item.photo.photo_id}
              onMouseDown={() => setActive(i)}
              className={cn(
                "flex flex-col min-h-0 rounded-md border-2 overflow-hidden",
                i === active ? "border-primary" : "border-white/10",
                keep ? "" : "opacity-80"
              )}
            >
              <div className="flex items-center gap-2 px-2 py-1 text-xs bg-white/5">
                <kbd className="font-mono text-[0.65rem] bg-white/10 rounded px-1">{i + 1}</kbd>
                <span className="truncate min-w-0 flex-1 font-mono" title={item.photo.filename ?? ""}>
                  {item.photo.filename ?? item.photo.photo_id.slice(0, 8)}
                </span>
                {fs && <span className="font-mono tabular-nums text-white/70">{Math.round(fs.value * 100)}</span>}
                {rank && <span className="font-mono text-primary">{m.review.aiRank(rank.rank)}</span>}
                <span
                  className={cn(
                    "rounded px-1.5 py-0.5 text-[0.62rem] font-semibold uppercase",
                    keep ? "bg-[var(--success)]" : "bg-destructive"
                  )}
                >
                  {keep ? m.review.keep : m.review.drop}
                  {decided ? " •" : ""}
                </span>
                <button type="button" title={m.review.keepKey} aria-label={m.review.keepKey} onClick={() => onSet(item.photo.photo_id, "keep")} className="p-1 rounded hover:bg-white/10">
                  <Check className="h-3.5 w-3.5" />
                </button>
                <button type="button" title={m.review.dropKey} aria-label={m.review.dropKey} onClick={() => onSet(item.photo.photo_id, "drop")} className="p-1 rounded hover:bg-white/10">
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
                <button type="button" title={m.review.keepOnlyKey} aria-label={m.review.keepOnlyKey} onClick={() => onKeepOnly(item.photo.photo_id)} className="p-1 rounded hover:bg-white/10">
                  <Star className="h-3.5 w-3.5" />
                </button>
              </div>
              <div
                className="relative flex-1 min-h-0 overflow-hidden"
                style={{ cursor: scale > 1 ? (dragging ? "grabbing" : "grab") : "zoom-in" }}
                onWheel={(e) => {
                  const a = anchorOf(e);
                  zoomBy(1 - e.deltaY * 0.0015, a.x, a.y);
                }}
                onDoubleClick={(e) => {
                  if (scale > 1.05) reset();
                  else {
                    const a = anchorOf(e);
                    zoomBy(2.5, a.x, a.y);
                  }
                }}
                onPointerDown={(e) => {
                  if (scale <= 1 || e.button !== 0) return;
                  drag.current = { px: e.clientX, py: e.clientY, x: pos.x, y: pos.y };
                  setDragging(true);
                  e.currentTarget.setPointerCapture(e.pointerId);
                }}
                onPointerMove={(e) => {
                  const d = drag.current;
                  if (d) setPos({ x: d.x + e.clientX - d.px, y: d.y + e.clientY - d.py });
                }}
                onPointerUp={() => {
                  drag.current = null;
                  setDragging(false);
                }}
              >
                <ComparePane
                  thumb={api.thumbUrl(runId, item.photo.photo_id)}
                  src={api.previewUrl(runId, item.photo.photo_id, PREVIEW_EDGE)}
                  alt={item.photo.filename ?? ""}
                  transform={`translate(${pos.x}px, ${pos.y}px) scale(${scale})`}
                  smooth={!dragging}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function ComparePane({
  thumb,
  src,
  alt,
  transform,
  smooth,
}: {
  thumb: string;
  src: string;
  alt: string;
  transform: string;
  smooth: boolean;
}) {
  const [loaded, setLoaded] = useState(false);
  const style: React.CSSProperties = {
    transform,
    transformOrigin: "center center",
    transition: smooth ? "transform 80ms ease-out" : "none",
  };
  return (
    <>
      {!loaded && (
        <>
          <img src={thumb} alt="" draggable={false} className="absolute inset-0 h-full w-full object-contain blur-sm" style={style} />
          <Loader2 className="absolute top-2 right-2 h-4 w-4 animate-spin text-white/60" />
        </>
      )}
      <img
        src={src}
        alt={alt}
        draggable={false}
        onLoad={() => setLoaded(true)}
        className={cn("absolute inset-0 h-full w-full object-contain", loaded ? "opacity-100" : "opacity-0")}
        style={style}
      />
    </>
  );
}

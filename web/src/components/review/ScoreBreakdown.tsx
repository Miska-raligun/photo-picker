import { weightsFor } from "@/lib/constants";
import { useM } from "@/lib/i18n";
import type { FinalScore } from "@/lib/types";
import { cn } from "@/lib/utils";

/// Final score plus its four components. Components that carry no weight
/// for this score are struck through; the one contributing most is
/// highlighted. Weights come from the score itself, so burst scores (which
/// weigh sharpness and eyes) read differently from composition scores.
export function ScoreBreakdown({ fs, compact }: { fs: FinalScore; compact?: boolean }) {
  const m = useM();
  const w = weightsFor(fs);
  const rows = [
    { key: "tech", label: m.detail.scoreTech, value: fs.tech, weight: w.tech },
    { key: "aesthetic", label: m.detail.scoreAesthetic, value: fs.aesthetic, weight: w.aesthetic },
    { key: "composition", label: m.detail.scoreComposition, value: fs.composition, weight: w.composition },
    { key: "face_bonus", label: m.detail.scoreFaceBonus, value: fs.face_bonus, weight: w.face_bonus },
  ];
  let dominant = "";
  let best = -1;
  for (const r of rows) {
    const c = r.value * r.weight;
    if (r.weight > 0 && c > best) {
      best = c;
      dominant = r.key;
    }
  }
  return (
    <div className="space-y-1">
      <div className="flex items-baseline justify-between text-xs">
        <span className="text-muted-foreground font-mono">{m.detail.scoreFinal}</span>
        <span className="text-primary font-mono font-semibold tabular-nums">
          {Math.round(fs.value * 100)}
        </span>
      </div>
      {!compact &&
        rows.map((r) => {
          const off = r.weight === 0;
          return (
            <div
              key={r.key}
              className="flex items-center gap-2 text-[0.68rem] font-mono"
              title={`${r.label}: ${Math.round(r.value * 100)} × ${r.weight.toFixed(2)}`}
            >
              <span
                className={cn(
                  "w-16 shrink-0 truncate",
                  off ? "text-muted-foreground/50 line-through" : "text-muted-foreground"
                )}
              >
                {r.label}
              </span>
              <div className="flex-1 h-1.5 rounded-full bg-muted overflow-hidden">
                <div
                  className={cn(
                    "h-full transition-[width] duration-300",
                    off ? "bg-muted-foreground/20" : r.key === dominant ? "bg-primary" : "bg-foreground/40"
                  )}
                  style={{ width: `${Math.max(0, Math.min(100, r.value * 100))}%` }}
                />
              </div>
              <span className={cn("tabular-nums w-7 text-right", off && "text-muted-foreground/50")}>
                {Math.round(r.value * 100)}
              </span>
            </div>
          );
        })}
    </div>
  );
}

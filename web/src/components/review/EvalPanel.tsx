import { useEffect, useState } from "react";
import { Brain, Gauge, Loader2, RefreshCw, RotateCcw } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api";
import { useI18n, useM } from "@/lib/i18n";
import type { Decisions, LearnedWeights, RunEval, ScoreWeights } from "@/lib/types";

const pct = (v: number | null) => (v == null ? "—" : `${Math.round(v * 100)}%`);

/// How the algorithm's picks compare with the user's decisions on this run.
/// Re-fetched whenever the decision map changes (it's cheap server-side).
export function EvalPanel({ runId, decisions }: { runId: string; decisions: Decisions }) {
  const m = useM();
  const [result, setResult] = useState<{ key: string; data: RunEval | null; error: string | null } | null>(null);
  // The decision map is replaced on every change, so its size + identity is
  // a fine trigger; the fetch itself is debounced to coalesce bursts of P/X.
  const key = `${runId}:${decisions.size}`;
  const [tick, setTick] = useState(0);

  useEffect(() => {
    let cancelled = false;
    const t = setTimeout(() => {
      api
        .runEval(runId)
        .then((data) => !cancelled && setResult({ key, data, error: null }))
        .catch((e) => !cancelled && setResult({ key, data: null, error: e instanceof Error ? e.message : String(e) }));
    }, 400);
    return () => {
      cancelled = true;
      clearTimeout(t);
    };
    // `decisions` changes identity on every edit; re-evaluate then.
  }, [runId, key, decisions, tick]);

  const data = result?.data;
  return (
    <div className="rounded-lg border bg-card/50 px-4 py-3 space-y-2">
      <div className="flex items-center gap-2">
        <Gauge className="h-4 w-4 text-muted-foreground" />
        <span className="text-sm font-medium">{m.review.evalTitle}</span>
        {!result && <Loader2 className="h-3.5 w-3.5 animate-spin text-muted-foreground" />}
        <Button variant="ghost" size="sm" className="h-7 ml-auto text-xs" onClick={() => setTick((t) => t + 1)}>
          <RefreshCw className="h-3 w-3" />
          {m.review.evalRefresh}
        </Button>
      </div>
      {result?.error && <div className="text-xs text-muted-foreground">{result.error}</div>}
      {data && data.reviewed === 0 && <div className="text-xs text-muted-foreground">{m.review.evalEmpty}</div>}
      {data && data.reviewed > 0 && (
        <>
          <div className="text-xs text-muted-foreground">
            {m.review.evalReviewed(data.reviewed, data.groups)} · {m.review.evalChanged(data.changed)}
          </div>
          <div className="grid grid-cols-3 gap-2">
            <Metric label={m.review.evalTop1} value={pct(data.top1_agreement)} />
            <Metric label={m.review.evalPrecision} value={pct(data.precision)} />
            <Metric label={m.review.evalRecall} value={pct(data.recall)} />
          </div>
        </>
      )}
    </div>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-md bg-muted/60 px-3 py-2">
      <div className="text-[0.65rem] uppercase tracking-wider text-muted-foreground">{label}</div>
      <div className="font-mono text-lg tabular-nums">{value}</div>
    </div>
  );
}

const MIN_PAIRS = 12;

/// Fit the score weights to the user's decisions (all runs) and show how
/// well the built-in and learned weights reproduce them.
export function LearningPanel() {
  const m = useM();
  const { lang } = useI18n();
  const [learned, setLearned] = useState<LearnedWeights | null | undefined>(undefined);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let cancelled = false;
    api
      .getLearning()
      .then((r) => !cancelled && setLearned(r.learned))
      .catch(() => !cancelled && setLearned(null));
    return () => {
      cancelled = true;
    };
  }, []);

  async function fit() {
    setBusy(true);
    try {
      const r = await api.fitLearning();
      setLearned(r.learned);
    } catch (e) {
      toast.error(m.review.learnFailed, { description: e instanceof Error ? e.message : String(e) });
    } finally {
      setBusy(false);
    }
  }

  async function reset() {
    setBusy(true);
    try {
      await api.deleteLearning();
      setLearned(null);
    } catch (e) {
      toast.error(m.review.learnFailed, { description: e instanceof Error ? e.message : String(e) });
    } finally {
      setBusy(false);
    }
  }

  const rows = (learned?.stats ?? []).filter((s) => s.pairs > 0);
  const fmtW = (w: ScoreWeights) =>
    [w.tech, w.aesthetic, w.composition, w.face_bonus].map((x) => x.toFixed(2)).join(" / ");

  return (
    <div className="rounded-lg border bg-card/50 px-4 py-3 space-y-2">
      <div className="flex items-center gap-2 flex-wrap">
        <Brain className="h-4 w-4 text-muted-foreground" />
        <span className="text-sm font-medium">{m.review.learnTitle}</span>
        <div className="ml-auto flex gap-1.5">
          {learned && (
            <Button variant="ghost" size="sm" className="h-7 text-xs" onClick={reset} disabled={busy}>
              <RotateCcw className="h-3 w-3" />
              {m.review.learnReset}
            </Button>
          )}
          <Button variant="outline" size="sm" className="h-7 text-xs" onClick={fit} disabled={busy}>
            {busy ? <Loader2 className="h-3 w-3 animate-spin" /> : <Brain className="h-3 w-3" />}
            {m.review.learnFit}
          </Button>
        </div>
      </div>
      <p className="text-xs text-muted-foreground">{m.review.learnDesc}</p>
      {learned === null && <p className="text-xs text-muted-foreground">{m.review.learnNone}</p>}
      {learned && (
        <>
          <p className="text-xs">
            {m.review.learnFitted(learned.decisions, new Date(learned.fitted_at).toLocaleString(lang))}
          </p>
          {rows.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-xs font-mono">
                <thead className="text-muted-foreground text-[0.65rem] uppercase tracking-wider">
                  <tr className="text-left">
                    <th className="py-1 pr-3 font-normal">{m.review.learnColContest}</th>
                    <th className="py-1 pr-3 font-normal text-right">{m.review.learnColPairs}</th>
                    <th className="py-1 pr-3 font-normal">{m.review.learnColAccuracy}</th>
                    <th className="py-1 font-normal">{m.review.learnColWeights}</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((s) => (
                    <tr key={`${s.profile}:${s.scene}`} className="border-t border-border/50">
                      <td className="py-1 pr-3">
                        {m.review.learnProfile[s.profile] ?? s.profile} · {s.scene}
                      </td>
                      <td className="py-1 pr-3 text-right tabular-nums">{s.pairs}</td>
                      <td className="py-1 pr-3 tabular-nums">
                        {s.pairs < MIN_PAIRS
                          ? m.review.learnTooFew(MIN_PAIRS)
                          : `${pct(s.default_accuracy)} → ${pct(s.cv_accuracy)}`}
                      </td>
                      <td className="py-1 tabular-nums text-muted-foreground">{fmtW(s.learned_weights)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </div>
  );
}

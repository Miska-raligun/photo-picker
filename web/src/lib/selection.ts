import type {
  CompositionPickView,
  Decisions,
  ExplanationRecord,
  PhotoView,
  Verdict,
} from "./types";

/// Where a photo sits in its group, as the algorithm decided it.
///   - "kept":     survived both stages — the algorithm keeps it.
///   - "rejected": survived its burst, lost the composition contest.
///   - "burst":    lost to a better frame of its own burst (Stage A).
export type Section = "kept" | "rejected" | "burst";

export interface GroupPhoto {
  photo: PhotoView;
  section: Section;
  /// The algorithm's verdict.
  algo: Verdict;
}

/// Every photo of a group in display order: the algorithm's keeps, the
/// composition rejects, then burst rejects (grouped by burst, best first).
export function groupPhotos(p: CompositionPickView): GroupPhoto[] {
  const burst = [...(p.burst_rejected ?? [])].sort((a, b) => {
    const ba = a.burst?.id ?? "";
    const bb = b.burst?.id ?? "";
    if (ba !== bb) return ba < bb ? -1 : 1;
    return (a.burst?.rank ?? 0) - (b.burst?.rank ?? 0);
  });
  return [
    ...p.kept.map((photo) => ({ photo, section: "kept" as const, algo: "keep" as const })),
    ...p.rejected.map((photo) => ({ photo, section: "rejected" as const, algo: "drop" as const })),
    ...burst.map((photo) => ({ photo, section: "burst" as const, algo: "drop" as const })),
  ];
}

export function groupSize(p: CompositionPickView): number {
  return p.kept.length + p.rejected.length + (p.burst_rejected?.length ?? 0);
}

/// The user's decision when there is one, else the algorithm's.
export function effectiveVerdict(algo: Verdict, id: string, decisions: Decisions): Verdict {
  return decisions.get(id) ?? algo;
}

/// The user's decision differs from the algorithm's.
export function isOverridden(algo: Verdict, id: string, decisions: Decisions): boolean {
  const d = decisions.get(id);
  return d !== undefined && d !== algo;
}

/// Resolve the final keep/drop split across all groups, folding in the
/// user's decisions.
///
/// - `finalKeptIds`  → what survives review (export target).
/// - `finalDropIds`  → what gets deleted in-place (ApplyBar target).
///
/// The two are exact complements over the run's photos (burst rejects
/// included), so they share one walk to stay consistent.
function split(picks: CompositionPickView[], decisions: Decisions): { keep: string[]; drop: string[] } {
  const keep: string[] = [];
  const drop: string[] = [];
  for (const p of picks) {
    for (const g of groupPhotos(p)) {
      const id = g.photo.photo_id;
      (effectiveVerdict(g.algo, id, decisions) === "keep" ? keep : drop).push(id);
    }
  }
  return { keep, drop };
}

export function finalKeptIds(picks: CompositionPickView[], decisions: Decisions): string[] {
  return split(picks, decisions).keep;
}

export function finalDropIds(picks: CompositionPickView[], decisions: Decisions): string[] {
  return split(picks, decisions).drop;
}

/// Convert a legacy flip set (localStorage overrides: "the opposite of the
/// algorithm") into absolute decisions for the photos it names.
export function overridesToDecisions(
  picks: CompositionPickView[],
  overrides: ReadonlySet<string>
): Record<string, Verdict> {
  const out: Record<string, Verdict> = {};
  for (const p of picks) {
    for (const g of groupPhotos(p)) {
      if (overrides.has(g.photo.photo_id)) {
        out[g.photo.photo_id] = g.algo === "keep" ? "drop" : "keep";
      }
    }
  }
  return out;
}

/// A group is reviewed once every photo in it has a decision. Single-photo
/// groups hold no choice and count as reviewed.
export function isReviewed(p: CompositionPickView, decisions: Decisions): boolean {
  const photos = groupPhotos(p);
  return photos.length < 2 || photos.every((g) => decisions.has(g.photo.photo_id));
}

export type ReviewReason = "close" | "eyes" | "ai" | "large";

/// Scores closer than this (on the 0–1 final-score scale) are a coin flip.
export const CLOSE_CALL_MARGIN = 0.03;

/// Why a group deserves a human look, most important first. Empty for
/// groups with nothing to decide.
export function reviewReasons(
  p: CompositionPickView,
  explanation?: ExplanationRecord | null
): ReviewReason[] {
  const total = groupSize(p);
  if (total < 2) return [];
  const out: ReviewReason[] = [];
  const hints = p.review;
  if (hints?.closed_eyes_kept || p.kept.some((k) => (k.final_score?.closed_eyes ?? 0) > 0)) {
    out.push("eyes");
  }
  if (aiDisagrees(p, explanation)) out.push("ai");
  if (hints?.margin != null && hints.margin < CLOSE_CALL_MARGIN) out.push("close");
  if (total >= 8) out.push("large");
  return out;
}

/// The model's favourite photo isn't one the algorithm keeps.
export function aiDisagrees(p: CompositionPickView, explanation?: ExplanationRecord | null): boolean {
  const top = explanation?.ranking?.[0]?.photo_id;
  if (!top) return false;
  return !p.kept.some((k) => k.photo_id === top);
}

const REASON_WEIGHT: Record<ReviewReason, number> = { eyes: 4, ai: 3, close: 2, large: 1 };

/// Priority for the "needs review first" order: unreviewed groups with the
/// most serious reasons first; reviewed and choice-free groups last.
export function reviewPriority(
  p: CompositionPickView,
  decisions: Decisions,
  explanation?: ExplanationRecord | null
): number {
  if (groupSize(p) < 2) return -2;
  if (isReviewed(p, decisions)) return -1;
  return reviewReasons(p, explanation).reduce((s, r) => s + REASON_WEIGHT[r], 0);
}

/// Decisions that keep exactly `keepIds` among `photos` and drop the rest.
export function keepOnly(photos: GroupPhoto[], keepIds: ReadonlySet<string>): Record<string, Verdict> {
  const out: Record<string, Verdict> = {};
  for (const g of photos) out[g.photo.photo_id] = keepIds.has(g.photo.photo_id) ? "keep" : "drop";
  return out;
}

/// Decisions that adopt a model's suggestion for the photos it saw: its
/// `keep` list when it gave one, else its top `fallbackKeep` ranked photos.
/// Photos it didn't see are left alone.
export function adoptAiRanking(
  explanation: ExplanationRecord,
  fallbackKeep: number
): Record<string, Verdict> {
  const ranking = explanation.ranking ?? [];
  const keep = new Set(
    explanation.keep && explanation.keep.length > 0
      ? explanation.keep
      : ranking.slice(0, Math.max(1, fallbackKeep)).map((r) => r.photo_id)
  );
  const out: Record<string, Verdict> = {};
  for (const r of ranking) out[r.photo_id] = keep.has(r.photo_id) ? "keep" : "drop";
  return out;
}

export type GroupFilter = "all" | "needs" | "unreviewed" | "multi" | "single";
export type GroupSort = "time" | "priority";

/// The review queue: indices into `picks` (which arrive in shoot order),
/// filtered and sorted. "needs" keeps unreviewed groups with a reason to
/// look; "priority" puts the most serious reasons first, then shoot order.
/// Groups whose photos have all been deleted are never in it.
export function groupOrder(
  picks: CompositionPickView[],
  decisions: Decisions,
  explanations: Readonly<Record<number, ExplanationRecord | undefined>>,
  filter: GroupFilter,
  sort: GroupSort
): number[] {
  const rows = picks.map((p, i) => ({
    i,
    size: groupSize(p),
    reviewed: isReviewed(p, decisions),
    reasons: reviewReasons(p, explanations[p.index]),
    prio: reviewPriority(p, decisions, explanations[p.index]),
  }));
  const kept = rows.filter((r) => {
    if (r.size === 0) return false;
    switch (filter) {
      case "needs":
        return !r.reviewed && r.reasons.length > 0;
      case "unreviewed":
        return !r.reviewed;
      case "multi":
        return r.size >= 2;
      case "single":
        return r.size === 1;
      default:
        return true;
    }
  });
  if (sort === "priority") kept.sort((a, b) => b.prio - a.prio || a.i - b.i);
  return kept.map((r) => r.i);
}

/// Fill every undecided photo of the group with its current verdict, so the
/// group counts as reviewed and the agreement is recorded for evaluation.
export function confirmGroup(p: CompositionPickView, decisions: Decisions): Record<string, Verdict> {
  const out: Record<string, Verdict> = {};
  for (const g of groupPhotos(p)) {
    if (!decisions.has(g.photo.photo_id)) out[g.photo.photo_id] = g.algo;
  }
  return out;
}

/// The one photo of a single-photo group, else undefined.
export function singlePhoto(p: CompositionPickView | undefined): GroupPhoto | undefined {
  if (!p || groupSize(p) !== 1) return undefined;
  return groupPhotos(p)[0];
}

/// Mark the single-photo groups among `idxs` from the group overview, where
/// a tile is the photo: `v` sets it ("flip" toggles its current verdict,
/// null returns it to the algorithm). Groups with more photos are a choice
/// to make inside the group, so they're left alone and counted in `skipped`.
export function markSingles(
  picks: CompositionPickView[],
  idxs: readonly number[],
  decisions: Decisions,
  v: Verdict | null | "flip"
): { changes: Record<string, Verdict | null>; skipped: number } {
  const changes: Record<string, Verdict | null> = {};
  let skipped = 0;
  for (const i of idxs) {
    const g = singlePhoto(picks[i]);
    if (!g) {
      if (picks[i] && groupSize(picks[i]) > 1) skipped++;
      continue;
    }
    const id = g.photo.photo_id;
    changes[id] =
      v === "flip" ? (effectiveVerdict(g.algo, id, decisions) === "keep" ? "drop" : "keep") : v;
  }
  return { changes, skipped };
}

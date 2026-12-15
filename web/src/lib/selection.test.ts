import { describe, expect, it } from "vitest";
import {
  adoptAiRanking,
  aiDisagrees,
  confirmGroup,
  finalDropIds,
  finalKeptIds,
  groupOrder,
  groupPhotos,
  isReviewed,
  keepOnly,
  markSingles,
  overridesToDecisions,
  reviewPriority,
  reviewReasons,
} from "./selection";
import type { CompositionPickView, ExplanationRecord, PhotoView, Verdict } from "./types";

function photo(id: string, extra: Partial<PhotoView> = {}): PhotoView {
  return { photo_id: id, filename: `${id}.jpg`, captured_at: null, iso: null, final_score: null, ...extra };
}

function pick(
  index: number,
  kept: string[],
  rejected: string[],
  burst: string[] = [],
  margin: number | null = null
): CompositionPickView {
  return {
    index,
    id: `g${index}`,
    scene: "mixed",
    kept: kept.map((id) => photo(id)),
    rejected: rejected.map((id) => photo(id)),
    burst_rejected: burst.map((id, i) => photo(id, { burst: { id: "b", rank: i + 2, size: burst.length + 1 } })),
    review: { total: kept.length + rejected.length + burst.length, margin, closed_eyes_kept: false },
  };
}

const none = new Map<string, Verdict>();

// These functions decide which files the ApplyBar DELETES — the single most
// destructive derivation in the frontend. Their invariant: over the same
// picks + decisions, kept ∪ drop covers every photo exactly once.

describe("finalDropIds / finalKeptIds", () => {
  it("with no decisions, mirrors the algorithm (burst rejects are dropped)", () => {
    const picks = [pick(0, ["a", "b"], ["c"], ["x"]), pick(1, ["d"], ["e", "f"])];
    expect(finalKeptIds(picks, none).sort()).toEqual(["a", "b", "d"]);
    expect(finalDropIds(picks, none).sort()).toEqual(["c", "e", "f", "x"]);
  });

  it("a keep decision rescues a rejected or burst-rejected photo", () => {
    const picks = [pick(0, ["a"], ["b"], ["x"])];
    const d = new Map<string, Verdict>([["b", "keep"], ["x", "keep"]]);
    expect(finalKeptIds(picks, d).sort()).toEqual(["a", "b", "x"]);
    expect(finalDropIds(picks, d)).toEqual([]);
  });

  it("a drop decision on a kept photo drops only that photo", () => {
    const picks = [pick(0, ["a"], ["b"])];
    const d = new Map<string, Verdict>([["a", "drop"]]);
    expect(finalKeptIds(picks, d)).toEqual([]);
    expect(finalDropIds(picks, d).sort()).toEqual(["a", "b"]);
  });

  it("decisions that agree with the algorithm change nothing", () => {
    const picks = [pick(0, ["a"], ["b"])];
    const d = new Map<string, Verdict>([["a", "keep"], ["b", "drop"]]);
    expect(finalKeptIds(picks, d)).toEqual(["a"]);
    expect(finalDropIds(picks, d)).toEqual(["b"]);
  });

  it("kept and drop are exact complements for arbitrary decision mixes", () => {
    const picks = [pick(0, ["a", "b"], ["c", "d"], ["x"]), pick(1, ["e"], ["f"])];
    const all = ["a", "b", "c", "d", "e", "f", "x"];
    const mixes: Map<string, Verdict>[] = [
      none,
      new Map([["a", "drop"], ["d", "keep"]]),
      new Map(all.map((id) => [id, "keep"] as [string, Verdict])),
      new Map([["zz-not-a-photo", "keep"]]),
    ];
    for (const d of mixes) {
      const kept = finalKeptIds(picks, d);
      const drop = finalDropIds(picks, d);
      expect([...kept, ...drop].sort()).toEqual(all);
      expect(kept.filter((k) => drop.includes(k))).toEqual([]);
    }
  });

  it("converts legacy flip overrides into absolute decisions", () => {
    const picks = [pick(0, ["a"], ["b"], ["x"])];
    expect(overridesToDecisions(picks, new Set(["a", "x", "nope"]))).toEqual({ a: "drop", x: "keep" });
  });
});

describe("review state", () => {
  it("orders photos kept → rejected → burst rejects", () => {
    const g = groupPhotos(pick(0, ["a"], ["b"], ["x", "y"]));
    expect(g.map((p) => [p.photo.photo_id, p.section])).toEqual([
      ["a", "kept"],
      ["b", "rejected"],
      ["x", "burst"],
      ["y", "burst"],
    ]);
  });

  it("a group is reviewed once every photo has a decision", () => {
    const p = pick(0, ["a"], ["b"], ["x"]);
    expect(isReviewed(p, new Map([["a", "keep"], ["b", "drop"]]))).toBe(false);
    expect(isReviewed(p, new Map([["a", "keep"], ["b", "drop"], ["x", "drop"]]))).toBe(true);
    expect(isReviewed(pick(1, ["solo"], []), none)).toBe(true);
  });

  it("flags close calls, closed eyes and AI disagreement, and sorts by them", () => {
    const close = pick(0, ["a"], ["b"], [], 0.01);
    const clear = pick(1, ["c"], ["d"], [], 0.2);
    const eyes = pick(2, ["e"], ["f"], [], 0.2);
    eyes.kept[0].final_score = {
      scene: "portrait", tech: 0.5, aesthetic: 0.5, composition: 0.5, face_bonus: 0.2, value: 0.5,
      faces: 2, closed_eyes: 1,
    };
    const ai: ExplanationRecord = {
      provider: "x", model: "m", text: "",
      ranking: [{ photo_id: "d", rank: 1, reason: "" }, { photo_id: "c", rank: 2, reason: "" }],
    };
    expect(reviewReasons(close)).toEqual(["close"]);
    expect(reviewReasons(clear)).toEqual([]);
    expect(reviewReasons(eyes)).toEqual(["eyes"]);
    expect(aiDisagrees(clear, ai)).toBe(true);
    expect(reviewReasons(clear, ai)).toEqual(["ai"]);
    expect(reviewReasons(pick(3, ["solo"], []))).toEqual([]);

    const prio = (p: CompositionPickView, d = none) => reviewPriority(p, d);
    expect(prio(eyes)).toBeGreaterThan(prio(close));
    expect(prio(close)).toBeGreaterThan(prio(clear));
    // Reviewed groups sink below everything unreviewed.
    expect(prio(close, new Map([["a", "keep"], ["b", "drop"]]))).toBeLessThan(prio(clear));
  });

  it("keep-only and adopting the AI ranking produce full decisions", () => {
    const photos = groupPhotos(pick(0, ["a"], ["b"], ["x"]));
    expect(keepOnly(photos, new Set(["x"]))).toEqual({ a: "drop", b: "drop", x: "keep" });

    const ai: ExplanationRecord = {
      provider: "x", model: "m", text: "",
      ranking: [
        { photo_id: "x", rank: 1, reason: "" },
        { photo_id: "a", rank: 2, reason: "" },
        { photo_id: "b", rank: 3, reason: "" },
      ],
    };
    expect(adoptAiRanking({ ...ai, keep: ["x", "b"] }, 1)).toEqual({ x: "keep", a: "drop", b: "keep" });
    expect(adoptAiRanking(ai, 1)).toEqual({ x: "keep", a: "drop", b: "drop" });
  });
});

describe("review queue", () => {
  it("filters and orders groups for review", () => {
    const picks = [
      pick(0, ["a"], ["b"], [], 0.2), // clear call
      pick(1, ["solo"], []), // nothing to decide
      pick(2, ["c"], ["d"], [], 0.01), // close call
      pick(3, ["e"], ["f"], [], 0.02), // close call, reviewed below
    ];
    const d = new Map<string, Verdict>([["e", "keep"], ["f", "drop"]]);
    expect(groupOrder(picks, d, {}, "all", "time")).toEqual([0, 1, 2, 3]);
    expect(groupOrder(picks, d, {}, "multi", "time")).toEqual([0, 2, 3]);
    expect(groupOrder(picks, d, {}, "unreviewed", "time")).toEqual([0, 2]);
    expect(groupOrder(picks, d, {}, "needs", "time")).toEqual([2]);
    expect(groupOrder(picks, d, {}, "all", "priority")).toEqual([2, 0, 3, 1]);
    expect(groupOrder(picks, d, {}, "single", "time")).toEqual([1]);
  });

  it("leaves out groups whose photos were all deleted", () => {
    const picks = [pick(0, ["a"], []), pick(1, [], []), pick(2, ["b"], ["c"])];
    expect(groupOrder(picks, none, {}, "all", "time")).toEqual([0, 2]);
    expect(groupOrder(picks, none, {}, "all", "priority")).toEqual([2, 0]);
  });

  it("marks single-photo groups from the overview and skips the rest", () => {
    const picks = [pick(0, ["a"], []), pick(1, ["b"], ["c"]), pick(2, ["d"], []), pick(3, [], [])];
    const d = new Map<string, Verdict>([["d", "drop"]]);
    expect(markSingles(picks, [0, 1, 2, 3], d, "drop")).toEqual({
      changes: { a: "drop", d: "drop" },
      skipped: 1,
    });
    expect(markSingles(picks, [0, 2], d, "flip").changes).toEqual({ a: "drop", d: "keep" });
    expect(markSingles(picks, [2], d, null).changes).toEqual({ d: null });
  });

  it("confirming a group records the current verdict for undecided photos", () => {
    const p = pick(0, ["a"], ["b"], ["x"]);
    const d = new Map<string, Verdict>([["b", "keep"]]);
    expect(confirmGroup(p, d)).toEqual({ a: "keep", x: "drop" });
    expect(isReviewed(p, new Map([...d, ...Object.entries(confirmGroup(p, d))]))).toBe(true);
  });
});

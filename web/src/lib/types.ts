// Mirrors the Rust types in crates/server/src/{state,handlers}.rs and
// crates/core/src/scoring/mod.rs. Keep in sync when the server schemas change.

export type Scene = "portrait" | "landscape" | "mixed";

export interface ScoreWeights {
  tech: number;
  aesthetic: number;
  composition: number;
  face_bonus: number;
}

/// Which contest a score was computed for: choosing among the frames of one
/// burst, or among the burst survivors of one composition group.
export type ScoreProfile = "burst" | "composition";

export interface FinalScore {
  scene: Scene;
  tech: number;
  aesthetic: number;
  composition: number;
  face_bonus: number;
  value: number;
  /** The blend weights actually used (absent on runs from older servers). */
  weights?: ScoreWeights | null;
  profile?: ScoreProfile;
  faces?: number;
  /** Faces whose eyes were confidently closed. */
  closed_eyes?: number;
}

export interface BurstInfo {
  id: string;
  /** 1 = the burst's best frame. */
  rank: number;
  size: number;
}

export interface PhotoView {
  photo_id: string;
  filename: string | null;
  captured_at: string | null;
  iso: number | null;
  final_score: FinalScore | null;
  /** Present for photos from multi-frame bursts. */
  burst?: BurstInfo;
}

export interface GroupReviewHints {
  total: number;
  /** Smallest score gap of any keep/drop call in the group; null = no contest. */
  margin: number | null;
  closed_eyes_kept: boolean;
}

export interface CompositionPickView {
  index: number;
  id: string;
  scene: Scene;
  kept: PhotoView[];
  rejected: PhotoView[];
  /** Frames that lost to a better frame of their burst (Stage A). */
  burst_rejected?: PhotoView[];
  review?: GroupReviewHints;
}

/// The user's verdict on a photo, stored server-side by file content.
export type Verdict = "keep" | "drop";
export type Decisions = ReadonlyMap<string, Verdict>;

export interface RunEval {
  groups: number;
  reviewed: number;
  decided: number;
  changed: number;
  top1_agreement: number | null;
  precision: number | null;
  recall: number | null;
}

export interface FitStat {
  profile: ScoreProfile;
  scene: Scene;
  pairs: number;
  default_weights: ScoreWeights;
  learned_weights: ScoreWeights;
  default_accuracy: number | null;
  cv_accuracy: number | null;
}

export interface LearnedWeights {
  fitted_at: number;
  decisions: number;
  stats: FitStat[];
}

export interface LearningState {
  learned: LearnedWeights | null;
}

export interface PipelineReport {
  photo_count: number;
  cached_count: number;
  extracted_count: number;
  stage_a_group_count: number;
  stage_b_group_count: number;
  picked_count: number;
  rejected_count: number;
  elapsed: { secs: number; nanos: number };
  /** Photos that couldn't be scanned/decoded/scored — neither kept nor
   *  rejected, left untouched. Exact count; `skipped` is capped server-side.
   *  Optional for runs recorded by older servers. */
  skipped_count?: number;
  skipped?: SkippedPhoto[];
}

export type SkipStage = "scan" | "decode" | "features";

export interface SkippedPhoto {
  path: string;
  stage: SkipStage;
  reason: string;
}

export type RunStatus =
  | { state: "running" }
  | { state: "completed" }
  | { state: "failed"; error: string }
  | { state: "cancelled" };

export interface RunRecord {
  id: string;
  root: string;
  output: string;
  in_place: boolean;
  status: RunStatus;
  report: PipelineReport | null;
  html_report: string | null;
  composition_picks?: CompositionPickView[];
  explanations: Record<number, ExplanationRecord>;
  /** Photos of the run no longer on disk (deleted here or elsewhere); they're
   *  left out of `composition_picks`. Absent on older servers. */
  deleted_count?: number;
}

export interface AiRankEntry {
  photo_id: string;
  /** 1 = best. */
  rank: number;
  reason: string;
}

export interface ExplanationRecord {
  provider: string;
  model: string;
  text: string;
  /** Parsed ranking, best first; null when the reply couldn't be parsed. */
  ranking?: AiRankEntry[] | null;
  /** Photos the model would keep. */
  keep?: string[];
  summary?: string | null;
  images_sent?: number;
}

export interface ScanRequest {
  root?: string;
  files?: string[];
  /// Optional: when omitted the server stores the run's internal artifacts in
  /// a managed per-source dir. Runs never copy photos here — export is deferred.
  output?: string;
  k1?: number;
  k2?: number;
  time_k?: number;
  min_dt?: number;
  max_dt?: number;
  hash_dist?: number;
  // The Rust side reads `min_dt` / `max_dt` as f32 seconds; the form passes them.
  stage_a_clip_threshold?: number;
  stage_b_threshold?: number;
  /// Stage B structural gate — max dHash Hamming distance (0-64) for two
  /// photos to merge on top of the CLIP check. 0 disables the gate.
  stage_b_structural_max?: number;
  enable_clip?: boolean;
  enable_face?: boolean;
  in_place?: boolean;
  adaptive_thresholds?: boolean;
  /** Score with the weights fitted to the user's own decisions. */
  use_learned_weights?: boolean;
  link_mode?: "copy" | "hardlink" | "symlink";
  thumbnail_long_edge?: number;
  execution_provider?: ExecutionProvider;
}

export type ExecutionProvider = "cpu" | "cuda" | "coreml" | "directml";

/// Live progress event delivered over SSE from `/api/runs/:id/events`.
/// `Done` is terminal — the server drops the channel right after.
export type ProgressEvent =
  | { kind: "stage"; stage: string; total: number }
  | { kind: "tick"; stage: string; done: number }
  | { kind: "finish"; stage: string }
  | { kind: "done"; ok: boolean };

/// Client-side derived progress for the currently-running stage. Built from
/// the SSE stream; not part of the server-side `RunRecord` JSON.
export interface RunProgress {
  stage: string;
  done: number;
  total: number;
}

export interface BrowseFile {
  name: string;
  path: string;
  size: number;
  format: string;
}

export interface BrowseEntry {
  name: string;
  path: string;
}

export interface BrowseResponse {
  current: string;
  parent: string | null;
  dirs: BrowseEntry[];
  files: BrowseFile[];
}

export interface VlmConfig {
  provider: "openai" | "anthropic";
  base_url: string;
  api_key: string;
  model: string;
}

export type VlmSettings =
  | { mode: "env" }
  | { mode: "custom"; config: VlmConfig };

export interface ApplyResult {
  requested: number;
  deleted: number;
  failed: ApplyFailure[];
  used_trash: boolean;
  dry_run: boolean;
  would_delete: ApplyTarget[];
  /// Photo ids that were actually deleted on this apply. Subset of the
  /// request's `delete_ids` (excludes anything that hit `failed`). Used by
  /// the UI to clear stale verdict overrides without touching the overrides
  /// on files the apply skipped — those keep their context for a retry.
  deleted_ids: string[];
  /// Path of the on-disk delete manifest (audit trail) when at least one
  /// file was actually deleted. `null` on dry runs and zero-delete results.
  manifest_path: string | null;
}

export interface ApplyTarget {
  photo_id: string;
  path: string;
}

export interface ApplyFailure {
  photo_id: string;
  path: string;
  error: string;
}

export interface ExportResult {
  requested: number;
  exported: number;
  failed: ApplyFailure[];
  target_dir: string;
  /// XMP sidecars written alongside the exported files (0 when not requested).
  xmp_written: number;
  /** Sidecars whose rating came from the aesthetic score. Absent on older servers. */
  xmp_scored?: number;
}

export interface DuplicatePhoto {
  photo_id: string;
  filename: string | null;
  path: string;
}

export interface DuplicateGroup {
  photos: DuplicatePhoto[];
}

export interface DuplicateReport {
  groups: DuplicateGroup[];
  /// Total photos that could be removed keeping one copy of each set.
  redundant_count: number;
}

export interface SimilarPhoto {
  photo_id: string;
  filename: string | null;
  similarity: number;
}

export interface SimilarReport {
  similar: SimilarPhoto[];
}

/// One side of a cross-run keep-set comparison. `run_id` names the run the
/// photo (and its thumb URL) belongs to.
export interface RunDiffEntry {
  run_id: string;
  photo_id: string;
  filename: string | null;
  /// false ⇒ the file isn't in the other run at all (added/removed on disk);
  /// true ⇒ same content present in both, but the verdict differs.
  present_in_other: boolean;
}

export interface RunDiff {
  run_id: string;
  other_id: string;
  kept_here: number;
  kept_there: number;
  added_kept: RunDiffEntry[];
  removed_kept: RunDiffEntry[];
  photos_only_here: number;
  photos_only_there: number;
}

/// User-attached metadata for one photo, stored per-run in localStorage
/// (same lifecycle as verdict overrides).
export interface PhotoTag {
  flag?: boolean;
  note?: string;
}

/** Lightroom develop settings fitted by `/style-preset`. Curves are LR point
 *  curves as `[input, output]` pairs on 0–255. */
export interface StylePreset {
  name: string;
  tone_curve: [number, number][];
  red_curve: [number, number][];
  green_curve: [number, number][];
  blue_curve: [number, number][];
  saturation: number;
  /** HSL / Color Mixer per band: red, orange, yellow, green, aqua, blue,
   *  purple, magenta. Precise (paired) mode only; zeros otherwise. */
  hsl: { hue: number; saturation: number; luminance: number }[];
  color_grade: Record<"shadows" | "midtones" | "highlights", { hue: number; saturation: number }>;
}

/** Export formats for a fitted style; mirrors `StyleFormat` in the core. */
export type StyleFormat = "lr_preset" | "cube_lut";

export interface StyleFile {
  format: StyleFormat;
  file_name: string;
  content: string;
}

export interface StylePresetResponse {
  preset: StylePreset;
  /** One rendered file per requested format. */
  files: StyleFile[];
  /** "paired": references were edits of photos to restyle (precise);
   *  "unpaired": unrelated references (rough approximation). */
  mode: "paired" | "unpaired";
  references_used: number;
  /** Paired references framed like their original (not cropped / rotated),
   *  which HSL and colour grading are learned from. */
  references_aligned: number;
  references_unpaired: string[];
  references_failed: { path: string; reason: string }[];
  /** Photos to restyle that were found, and how many were actually read
   *  (large sets are capped: name-matched originals first, then sampled). */
  targets_total: number;
  targets_read: number;
  baseline_count: number;
  /** Photos to restyle suggested for before/after previews. */
  preview_paths: string[];
}

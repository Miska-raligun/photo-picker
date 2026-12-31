import { authHeaders } from "./tokenStore";
import type {
  ApplyResult,
  BrowseResponse,
  ExecutionProvider,
  ExplanationRecord,
  LearningState,
  RunEval,
  Verdict,
  DuplicateReport,
  ExportResult,
  RunDiff,
  RunRecord,
  ScanRequest,
  SimilarReport,
  VlmConfig,
  StyleFormat,
  StylePreset,
  StylePresetResponse,
} from "./types";

class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function request<T>(input: string, init?: RequestInit): Promise<T> {
  // Every call carries the token when one is configured; servers started
  // without PHOTO_PICK_TOKEN ignore the header.
  const resp = await fetch(input, {
    ...init,
    headers: { ...authHeaders(), ...(init?.headers ?? {}) },
  });
  if (!resp.ok) {
    const text = await resp.text().catch(() => resp.statusText);
    throw new ApiError(resp.status, text || resp.statusText);
  }
  // GET /thumb returns binary; everything else is JSON. Caller picks the
  // right helper.
  return (await resp.json()) as T;
}

export interface Bridge {
  online: boolean;
  cooldown: number;
  events: Array<{ run: string; sent: number | null; opened: number | null; reply: string | null }>;
}

export const api = {
  installModels: () => request<{clip:boolean; face:boolean}>("/api/models/install", {
    method: "POST", headers: { "content-type": "application/json" }, body: "null",
  }),
  modelStatus: () => request<{clip:boolean; face:boolean} | null>("/api/models/status"),
  bridge: () => request<Bridge>("/api/companion"),
  askKagura: (run: string) => request("/api/companion", {
    method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ run }),
  }),
  async scan(req: ScanRequest): Promise<{ run_id: string }> {
    return request("/api/scan", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(req),
    });
  },

  async listRuns(): Promise<RunRecord[]> {
    return request("/api/runs");
  },

  /// Server build info (version + providers + managed data dir). Loaded once
  /// on startup so the UI can show "vX.Y.Z" and ops can grab it for issues.
  async info(): Promise<{
    name: string;
    version: string;
    providers: ExecutionProvider[];
    data_dir: string;
  }> {
    return request("/api/info");
  },

  /// Which ONNX execution providers this server build actually has. The UI
  /// uses the result to hide GPU options that would silently fall back to
  /// CPU. CPU is always present.
  async listProviders(): Promise<{ providers: ExecutionProvider[] }> {
    return request("/api/providers");
  },

  async getRun(id: string): Promise<RunRecord> {
    return request(`/api/runs/${id}`);
  },

  /// The user's keep/drop decisions for a run's photos (stored server-side
  /// by file content, so they carry over between scans of the same files).
  async getDecisions(runId: string): Promise<Record<string, Verdict>> {
    const r = await request<{ decisions: Record<string, Verdict> }>(
      `/api/runs/${runId}/decisions`
    );
    return r.decisions;
  },

  /// Set (`keep` / `drop`) or clear (`null`) decisions; returns the run's
  /// full decision map afterwards.
  async putDecisions(
    runId: string,
    set: Record<string, Verdict | null>
  ): Promise<Record<string, Verdict>> {
    const r = await request<{ decisions: Record<string, Verdict> }>(
      `/api/runs/${runId}/decisions`,
      {
        method: "PUT",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ set }),
      }
    );
    return r.decisions;
  },

  /// How the run's picks compare with the user's decisions.
  async runEval(runId: string): Promise<RunEval> {
    return request(`/api/runs/${runId}/eval`);
  },

  async getLearning(): Promise<LearningState> {
    return request("/api/learning");
  },

  /// Fit scoring weights to every decision so far (saved server-side).
  async fitLearning(): Promise<LearningState> {
    return request("/api/learning/fit", { method: "POST" });
  },

  async deleteLearning(): Promise<void> {
    const resp = await fetch("/api/learning", { method: "DELETE", headers: authHeaders() });
    if (!resp.ok) throw new ApiError(resp.status, await resp.text().catch(() => resp.statusText));
  },

  async browse(path?: string): Promise<BrowseResponse> {
    // `path === ""` is meaningful on Windows (= "This PC" drives view), so
    // pass it through explicitly instead of treating empty as omitted.
    const qs =
      path !== undefined
        ? `?path=${encodeURIComponent(path)}`
        : "";
    return request(`/api/browse${qs}`);
  },

  /// Apply (delete) a set of photos. When `dryRun` is true the server resolves
  /// + safety-checks every path but skips the actual delete and returns the
  /// preview in the result's `would_delete` / `failed` fields. The UI uses
  /// the preview to render a confirm-before-destruction dialog that reflects
  /// real path state (missing files, symlinks pointing outside the run root)
  /// instead of guessing from in-memory state.
  async apply(
    runId: string,
    deleteIds: string[],
    useTrash: boolean,
    dryRun = false
  ): Promise<ApplyResult> {
    return request(`/api/runs/${runId}/apply`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        delete_ids: deleteIds,
        use_trash: useTrash,
        dry_run: dryRun,
      }),
    });
  },

  async export(
    runId: string,
    photoIds: string[],
    targetDir: string,
    linkMode: "copy" | "hardlink" | "symlink" = "copy",
    xmp?: {
      flaggedIds: string[];
      notes: Record<string, string>;
      /** Stars from the aesthetic score, ranked within the run. */
      scoreRatings: boolean;
    }
  ): Promise<ExportResult> {
    return request(`/api/runs/${runId}/export`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        photo_ids: photoIds,
        target_dir: targetDir,
        link_mode: linkMode,
        write_xmp: !!xmp,
        ...(xmp
          ? {
              flagged_ids: xmp.flaggedIds,
              notes: xmp.notes,
              score_ratings: xmp.scoreRatings,
            }
          : {}),
      }),
    });
  },

  /// Byte-identical duplicate sets in this run (grouped by content hash).
  async duplicates(runId: string): Promise<DuplicateReport> {
    return request(`/api/runs/${runId}/duplicates`);
  },

  /// CLIP nearest neighbours of one photo, read from the run's feature cache.
  /// 409 when the run was scanned without CLIP (no embeddings to compare).
  async similar(runId: string, photoId: string, k = 12): Promise<SimilarReport> {
    return request(`/api/runs/${runId}/similar/${photoId}?k=${k}`);
  },

  async explain(
    runId: string,
    compositionIndex: number,
    provider: "openai" | "anthropic",
    vlmOverride?: VlmConfig,
    language?: "en" | "zh"
  ): Promise<ExplanationRecord> {
    return request(`/api/runs/${runId}/explain`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        composition_index: compositionIndex,
        provider,
        ...(vlmOverride ? { vlm: vlmOverride } : {}),
        ...(language ? { language } : {}),
      }),
    });
  },

  /// Standalone style extraction: learn a look from reference photos, fit
  /// against the photos to restyle (a folder and/or files), and render it in
  /// the requested formats. `strength` is 0–1.
  async stylePreset(req: {
    referencePaths: string[];
    targetDir: string | null;
    targetPaths: string[];
    name: string;
    strength: number;
    formats: StyleFormat[];
  }): Promise<StylePresetResponse> {
    return request(`/api/style/preset`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        reference_paths: req.referencePaths,
        target_dir: req.targetDir,
        target_paths: req.targetPaths,
        name: req.name,
        strength: req.strength,
        formats: req.formats,
      }),
    });
  },

  /// Thumbnail of a photo, with `preset` approximately applied (or untouched
  /// when null); resolves to an object URL the caller must revoke.
  async stylePreview(path: string, preset: StylePreset | null): Promise<string> {
    const resp = await fetch(`/api/style/preview`, {
      method: "POST",
      headers: { ...authHeaders(), "content-type": "application/json" },
      body: JSON.stringify({ path, preset }),
    });
    if (!resp.ok) {
      const text = await resp.text().catch(() => resp.statusText);
      throw new ApiError(resp.status, text || resp.statusText);
    }
    return URL.createObjectURL(await resp.blob());
  },

  thumbUrl(runId: string, photoId: string): string {
    return `/api/runs/${runId}/thumb/${photoId}`;
  },

  previewUrl(runId: string, photoId: string, size = 1920): string {
    return `/api/runs/${runId}/preview/${photoId}?size=${size}`;
  },

  htmlReportUrl(runId: string): string {
    return `/api/runs/${runId}/html`;
  },

  /// URL to download the canonical on-disk `report.json` for this run.
  /// Server replies with `Content-Disposition: attachment` so a plain
  /// `<a href>` click downloads instead of navigating.
  reportJsonUrl(runId: string): string {
    return `/api/runs/${runId}/report.json`;
  },

  /// Compare this run's algorithmic keep-set against another run's, matched
  /// across runs by content hash. 409 if either run lacks composition data.
  async diffRuns(runId: string, otherId: string): Promise<RunDiff> {
    return request(`/api/runs/${runId}/diff/${otherId}`);
  },

  /// Request cancellation of a running scan. 202 = flag set (the run winds
  /// down at its next checkpoint and lands in status "cancelled"); 409 = the
  /// run already finished; 404 = unknown id. Features extracted before the
  /// cancel stay cached, so re-running the same folder resumes from there.
  async cancelRun(runId: string): Promise<void> {
    const resp = await fetch(`/api/runs/${runId}/cancel`, {
      method: "POST",
      headers: authHeaders(),
    });
    if (!resp.ok) {
      const text = await resp.text().catch(() => resp.statusText);
      throw new ApiError(resp.status, text || resp.statusText);
    }
  },

  /// Ask the server to open `path` in the OS file manager. Best-effort: a
  /// 403 means the path falls outside `PHOTO_PICK_BROWSE_ROOTS`, anything
  /// else means the platform's reveal command failed (xdg-open missing in
  /// a container, etc.). The caller decides how loud to be about errors —
  /// for the apply-toast use case a quiet `console.warn` is enough.
  async reveal(path: string): Promise<void> {
    const resp = await fetch(`/api/reveal?path=${encodeURIComponent(path)}`, {
      headers: authHeaders(),
    });
    if (!resp.ok) {
      const text = await resp.text().catch(() => resp.statusText);
      throw new ApiError(resp.status, text || resp.statusText);
    }
  },
};

export { ApiError };

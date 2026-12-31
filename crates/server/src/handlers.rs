use crate::state::{AiRankEntry, AppState, ExplanationRecord, RunRecord, RunStatus};
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse, Json};
use photo_pick_core::group::{StageAParams, StageBParams};
use photo_pick_core::ingest::{
    classify_extension, decode_thumbnail_for, encode_jpeg, PhotoSource, ThumbnailSpec,
};
use photo_pick_core::models::ExecutionProvider;
use photo_pick_core::pipeline::{normalize_k2, LinkMode, Pipeline, PipelineConfig};
use photo_pick_core::scoring::CompositionPick;
use photo_pick_core::vlm::{
    explain_group_prompt, parse_ranking, AnthropicProvider, OpenAiProvider, VlmImage, VlmProvider,
    VlmRequest,
};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::time::Duration;
use uuid::Uuid;

// The `/` index handler now lives in `crate::assets::index` (serves the
// React build). The old single-file HTML is kept on disk as a reference but
// no longer compiled in.

#[derive(Debug, Deserialize)]
pub struct ScanRequest {
    #[serde(default)]
    pub notify_kagura: bool,
    /// Scan an entire directory. Mutually exclusive with `files`.
    pub root: Option<PathBuf>,
    /// Scan only this explicit list of file paths. Mutually exclusive with
    /// `root`.
    #[serde(default)]
    pub files: Vec<PathBuf>,
    /// Where the run's internal artifacts (report.html/json, feature cache,
    /// disk thumbnails) live. Optional: when absent the server picks a managed
    /// per-source directory under the OS data dir, keeping the user's photo
    /// folders clean. Runs never copy the photos themselves here — exporting
    /// is the deferred `/export` action.
    #[serde(default)]
    pub output: Option<PathBuf>,
    #[serde(default = "default_k1")]
    pub k1: usize,
    /// `None` (or `0`) = auto mode (per-group keep count driven by score gaps).
    /// Positive integer = fixed K2 for every composition group.
    #[serde(default)]
    pub k2: Option<usize>,
    #[serde(default = "default_time_k")]
    pub time_k: f32,
    #[serde(default = "default_min_dt")]
    pub min_dt: f32,
    #[serde(default = "default_max_dt")]
    pub max_dt: f32,
    #[serde(default = "default_hash_dist")]
    pub hash_dist: u32,
    #[serde(default = "default_threshold")]
    pub stage_b_threshold: f32,
    /// Stage B structural gate: max dHash Hamming distance (0–64) for two
    /// photos to merge on top of the CLIP similarity check. `0` disables the
    /// gate (CLIP-only merging, pre-0.6.x behaviour). Default 16.
    #[serde(default = "default_stage_b_structural_max")]
    pub stage_b_structural_max: u32,
    #[serde(default = "default_stage_a_clip")]
    pub stage_a_clip_threshold: f32,
    #[serde(default = "default_clip")]
    pub enable_clip: bool,
    #[serde(default = "default_face")]
    pub enable_face: bool,
    /// "In-place" review workflow: don't copy picks/rejected into `output`;
    /// the user will apply selections destructively to the source via
    /// `/api/runs/:id/apply`.
    #[serde(default)]
    pub in_place: bool,
    /// "copy" | "hardlink" | "symlink". Ignored in in-place mode.
    #[serde(default = "default_link_mode")]
    pub link_mode: String,
    /// Long-edge px for the analysis thumbnail (also caps preview size). 512–4096.
    #[serde(default = "default_thumb_long_edge")]
    pub thumbnail_long_edge: u32,
    /// "cpu" | "cuda" | "coreml" | "directml". Falls back to cpu if the
    /// requested provider isn't compiled in.
    #[serde(default = "default_provider_str")]
    pub execution_provider: String,
    /// Apply portrait/landscape bias to Stage A/B thresholds.
    #[serde(default = "default_adaptive")]
    pub adaptive_thresholds: bool,
    /// Score with the weights fitted to the user's decisions
    /// (`POST /api/learning/fit`) instead of the built-in ones.
    #[serde(default)]
    pub use_learned_weights: bool,
}

fn default_k1() -> usize { 3 }
fn default_time_k() -> f32 { 3.0 }
fn default_min_dt() -> f32 { 0.3 }
fn default_max_dt() -> f32 { 30.0 }
fn default_hash_dist() -> u32 { 6 }
fn default_threshold() -> f32 { 0.93 }
fn default_stage_b_structural_max() -> u32 {
    photo_pick_core::group::StageBParams::DEFAULT_STRUCTURAL_MAX_DIST
}
fn default_stage_a_clip() -> f32 { 0.95 }
fn default_clip() -> bool { true }
fn default_face() -> bool { true }
fn default_link_mode() -> String { "hardlink".into() }
fn default_thumb_long_edge() -> u32 { 1024 }
fn default_provider_str() -> String { "cpu".into() }
fn default_adaptive() -> bool { true }

fn parse_link_mode(s: &str) -> LinkMode {
    match s {
        "copy" => LinkMode::Copy,
        "symlink" => LinkMode::Symlink,
        _ => LinkMode::Hardlink,
    }
}
fn parse_provider(s: &str) -> ExecutionProvider {
    match s {
        "cuda" => ExecutionProvider::Cuda,
        "coreml" => ExecutionProvider::CoreMl,
        "directml" => ExecutionProvider::DirectMl,
        _ => ExecutionProvider::Cpu,
    }
}

/// Managed location for a run's internal artifacts (report.html/json, feature
/// cache, disk thumbnails) when the client doesn't specify `output`. Keyed by
/// a stable hash of the canonicalized source path so re-scanning the same
/// Filesystem roots `/api/browse` and `/api/scan` are allowed to touch.
///
/// `PHOTO_PICK_BROWSE_ROOTS` (path-list, `:` on Unix, `;` on Windows) is the
/// explicit override — when set we use exactly those paths (canonicalized,
/// non-existent entries dropped). When unset we default to: the user's home
/// dir + the conventional mount points for external media (`/mnt` on WSL,
/// `/media` on Linux, `/Volumes` on macOS, and all letter drive roots on
/// Windows). This means the default UI flow works out of the box; opting
/// into LAN-shared mode (`PHOTO_PICK_BIND=0.0.0.0:7777`) without also
/// setting `PHOTO_PICK_BROWSE_ROOTS` still keeps random off-host clients
/// from enumerating `/etc` / `C:\Windows`.
pub(crate) fn allowed_roots() -> Vec<PathBuf> {
    // Roots and the paths checked against them must canonicalize the same
    // way: on Windows `fs::canonicalize` yields the verbatim form (`\\?\C:\`),
    // which would never `starts_with`-match the stripped paths the handlers
    // compare, so strip it here too.
    let canon = |p: &std::path::Path| std::fs::canonicalize(p).ok().map(strip_verbatim_prefix);
    if let Some(s) = std::env::var_os("PHOTO_PICK_BROWSE_ROOTS") {
        return std::env::split_paths(&s).filter_map(|p| canon(&p)).collect();
    }
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(home) = dirs::home_dir() {
        if let Some(c) = canon(&home) {
            roots.push(c);
        }
    }
    for p in ["/mnt", "/media", "/Volumes"] {
        if let Some(c) = canon(std::path::Path::new(p)) {
            roots.push(c);
        }
    }
    #[cfg(windows)]
    for d in b'A'..=b'Z' {
        let p = PathBuf::from(format!("{}:\\", d as char));
        if let Some(c) = canon(&p) {
            roots.push(c);
        }
    }
    roots
}

/// True iff `path` (canonicalized) lives under one of `roots`. Empty roots
/// means "deny everything" — that's the documented behaviour when the user
/// explicitly sets `PHOTO_PICK_BROWSE_ROOTS=""` to lock down the server.
pub(crate) fn path_under(path: &std::path::Path, roots: &[PathBuf]) -> bool {
    roots.iter().any(|r| path.starts_with(r))
}

/// folder reuses its feature/thumbnail caches — and the user's photo folders
/// stay free of `.cache.db`/`report.html`.
fn artifacts_dir(source: &std::path::Path) -> PathBuf {
    use std::hash::{Hash, Hasher};
    let canon = std::fs::canonicalize(source).unwrap_or_else(|_| source.to_path_buf());
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    canon.hash(&mut hasher);
    let key = format!("{:016x}", hasher.finish());
    dirs::data_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("photo-pick")
        .join("cache")
        .join(key)
}

// Pre-desktop runs stored both cache and reports at the same level.
fn cache_root<'a>(output: &'a std::path::Path, id: &str) -> &'a std::path::Path {
    if output.ends_with(std::path::Path::new("runs").join(id)) {
        if let Some(root) = output.ancestors().nth(2) { return root; }
    }
    output
}

/// Kick off a scan in the blocking pool. Returns immediately with the run id;
/// poll `/api/runs/{id}` to follow status.
pub async fn scan(
    State(state): State<AppState>,
    Json(req): Json<ScanRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let source = match (&req.root, req.files.is_empty()) {
        (Some(r), true) => PhotoSource::Directory(r.clone()),
        (None, false) => PhotoSource::Files(req.files.clone()),
        (Some(_), false) => {
            return Err((StatusCode::BAD_REQUEST, "specify either `root` or `files`, not both".into()));
        }
        (None, true) => {
            return Err((StatusCode::BAD_REQUEST, "must specify `root` or `files`".into()));
        }
    };
    let display_root = source.root_hint();

    // Same whitelist as /browse — scan must not be a back door around it.
    // Canonicalize each candidate so symlinks can't escape an allowed root.
    let roots = allowed_roots();
    let check = |p: &std::path::Path| -> Result<(), (StatusCode, String)> {
        let canon = std::fs::canonicalize(p)
            .map(strip_verbatim_prefix)
            .map_err(|e| (StatusCode::BAD_REQUEST, format!("{}: {e}", p.display())))?;
        if !path_under(&canon, &roots) {
            return Err((
                StatusCode::FORBIDDEN,
                format!(
                    "{} is outside the configured browse roots; set PHOTO_PICK_BROWSE_ROOTS to widen",
                    canon.display()
                ),
            ));
        }
        Ok(())
    };
    match &source {
        PhotoSource::Directory(d) => check(d)?,
        PhotoSource::Files(files) => {
            for f in files {
                check(f)?;
            }
        }
    }

    let run_id = Uuid::new_v4().to_string();

    // Internal artifacts live in the client-specified `output` if given, else a
    // managed per-source dir. Photos are never copied here — runs are always
    // analyze-only; exporting the keepers is the deferred `/export` action.
    let artifacts = req
        .output
        .clone()
        .unwrap_or_else(|| artifacts_dir(&display_root));

    let run_dir = artifacts.join("runs").join(&run_id);
    tokio::fs::create_dir_all(&run_dir).await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let html_report_path = run_dir.join("report.html");
    let report_path = run_dir.join("report.json");
    let cache_path = artifacts.join(".cache.db");

    let record = RunRecord {
        id: run_id.clone(),
        root: display_root,
        output: run_dir,
        in_place: true,
        status: RunStatus::Running,
        report: None,
        html_report: None,
        composition_picks: vec![],
        photos: HashMap::new(),
        explanations: HashMap::new(),
    };
    state.insert_run(record).await;

    // Create a progress stream (broadcast + replay buffer). Late SSE
    // subscribers replay the buffer before receiving live updates so
    // cache-hit / fast scans aren't silent.
    let progress_stream = crate::state::ProgressStream::new();
    state
        .progress_streams
        .lock()
        .await
        .insert(run_id.clone(), progress_stream.clone());

    // Cancellation flag: flipped by POST /api/runs/:id/cancel or shutdown,
    // observed by the pipeline at its checkpoints.
    let cancel_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    state
        .cancel_flags
        .lock()
        .await
        .insert(run_id.clone(), cancel_flag.clone());

    let runs = state.runs.clone();
    let semaphore = state.scan_semaphore.clone();
    let progress_streams = state.progress_streams.clone();
    // Cloned for the runs-index persist after the pipeline completes.
    let state_for_task = state.clone();
    let run_id_for_task = run_id.clone();
    // Resolved now so a later re-fit can't change a scan that's queued.
    let learned_weights = if req.use_learned_weights {
        let w = crate::review::learned_scoring_weights(&state);
        if w.is_none() {
            tracing::warn!("learned weights requested but none fitted; using built-ins");
        }
        w
    } else {
        None
    };
    let req_for_task = req;
    let source_for_task = source;
    let artifacts_for_task = artifacts;

    tokio::spawn(async move {
        // Wait for a scan-pipeline permit so N concurrent /api/scan POSTs
        // don't oversubscribe the blocking pool and starve thumbnail
        // requests. UI shows the run as `running` for the entire wait.
        let _permit = semaphore.acquire_owned().await.expect("semaphore closed");
        let runs_inner = runs.clone();
        let progress_stream_inner = progress_stream.clone();
        let run_id_for_blocking = run_id_for_task.clone();
        let cancel_for_blocking = cancel_flag.clone();
        let _ = tokio::task::spawn_blocking(move || {
        // Shared defaults + only the knobs the API exposes. Fields the server
        // intentionally pins: materialize_picks=false (runs are analyze-only;
        // export/apply are deferred endpoints) and dry_run=false.
        let mut cfg = PipelineConfig::with_defaults(source_for_task, artifacts_for_task.clone());
        cfg.report_path = Some(report_path);
        cfg.html_report_path = Some(html_report_path.clone());
        cfg.cache_path = Some(cache_path);
        cfg.stage_a = StageAParams {
            k_time: req_for_task.time_k,
            min_dt: Duration::from_secs_f32(req_for_task.min_dt),
            max_dt: Duration::from_secs_f32(req_for_task.max_dt),
            max_hash_dist: req_for_task.hash_dist,
            clip_threshold: req_for_task.stage_a_clip_threshold,
        };
        cfg.stage_b = StageBParams {
            similarity_threshold: req_for_task.stage_b_threshold,
            chain_margin: StageBParams::default().chain_margin,
            // 0 = gate off; anything else clamps to the 64-bit hash width.
            structural_max_dist: match req_for_task.stage_b_structural_max {
                0 => None,
                d => Some(d.min(64)),
            },
        };
        cfg.k1 = req_for_task.k1;
        cfg.k2 = normalize_k2(req_for_task.k2);
        cfg.link_mode = parse_link_mode(&req_for_task.link_mode);
        cfg.thumbnail = ThumbnailSpec {
            long_edge: req_for_task.thumbnail_long_edge.clamp(512, 4096),
        };
        cfg.enable_clip = req_for_task.enable_clip;
        cfg.enable_face = req_for_task.enable_face;
        cfg.materialize_picks = false;
        cfg.execution_provider = parse_provider(&req_for_task.execution_provider);
        cfg.adaptive_thresholds = req_for_task.adaptive_thresholds;
        if let Some(w) = learned_weights {
            cfg.scoring_weights = w;
        }
        let pipeline = Pipeline::new(cfg);
        let sink = crate::state::ChannelProgressSink {
            stream: progress_stream_inner.clone(),
        };
        let result = pipeline.run_with_cancel(&sink, &cancel_for_blocking);
        if req_for_task.notify_kagura {
            if let Ok(out) = &result {
                let data = crate::companion::summary(&out.report, &out.composition_picks);
                if let Err(e) = crate::companion::enqueue(&run_id_for_blocking, data) {
                    tracing::warn!(%e, "Kagura queue failed");
                }
            }
        }
        // Send a terminal Done so SSE clients know to stop subscribing.
        progress_stream_inner.record(crate::state::ProgressEvent::Done {
            ok: result.is_ok(),
        });
        let mut guard = runs_inner.blocking_lock();
        if let Some(rec) = guard.get_mut(&run_id_for_blocking) {
            match result {
                Ok(output) => {
                    rec.status = RunStatus::Completed;
                    rec.report = Some(output.report);
                    rec.html_report = Some(html_report_path);
                    rec.composition_picks = output.composition_picks;
                    rec.photos = output.photos;
                }
                Err(photo_pick_core::error::Error::Cancelled) => {
                    rec.status = RunStatus::Cancelled;
                }
                Err(e) => {
                    rec.status = RunStatus::Failed { error: e.to_string() };
                }
            }
        }
        }).await;
        // The run is terminal — its cancel flag has no further effect.
        state_for_task.cancel_flags.lock().await.remove(&run_id_for_task);
        // Persist the run index to disk so the list survives restarts. Best
        // effort — errors are logged inside `persist_runs`.
        state_for_task.persist_runs().await;
        // Keep the ProgressStream around for a short tail so late SSE
        // subscribers (UI tab focus, slow EventSource) can still replay the
        // terminal Done. Drop after a few seconds.
        let progress_streams2 = progress_streams.clone();
        let run_id_evict = run_id_for_task.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_secs(10)).await;
            progress_streams2.lock().await.remove(&run_id_evict);
        });
        drop(_permit);
    });

    Ok(Json(serde_json::json!({ "run_id": run_id })))
}

/// Request cancellation of a running scan. Sets the run's cancellation flag;
/// the pipeline observes it at its next checkpoint (per photo during feature
/// extraction, per stage elsewhere) and winds down with status `cancelled`.
/// Features extracted before the flag flipped stay in the cache, so a re-scan
/// of the same folder resumes from where this one stopped.
pub async fn cancel_run(
    State(state): State<AppState>,
    Path(run_id): Path<String>,
) -> impl IntoResponse {
    let flags = state.cancel_flags.lock().await;
    match flags.get(&run_id) {
        Some(flag) => {
            flag.store(true, std::sync::atomic::Ordering::Relaxed);
            StatusCode::ACCEPTED.into_response()
        }
        None => {
            // Either an unknown id or a run already in a terminal state.
            // Look at the run map to give an accurate error.
            drop(flags);
            let runs = state.runs.lock().await;
            match runs.get(&run_id) {
                Some(_) => (StatusCode::CONFLICT, "run is not running").into_response(),
                None => (StatusCode::NOT_FOUND, "run not found").into_response(),
            }
        }
    }
}

/// SSE stream of `ProgressEvent`s for a single run. New subscribers receive
/// the full history first (so cache-hit / fast scans that fired all their
/// events before the client subscribed aren't silent), then live updates.
pub async fn run_events(
    State(state): State<AppState>,
    Path(run_id): Path<String>,
) -> impl IntoResponse {
    use axum::response::sse::{Event, KeepAlive, Sse};
    use futures_util::stream::StreamExt;
    use std::convert::Infallible;
    use tokio_stream::wrappers::BroadcastStream;

    // Subscribe BEFORE reading the snapshot — that way any event that fires
    // between snapshot read and broadcast subscription is delivered live
    // (with at most a harmless duplicate vs. the snapshot, which the UI
    // handles idempotently).
    let (snapshot, rx) = {
        let guard = state.progress_streams.lock().await;
        match guard.get(&run_id) {
            Some(stream) => (stream.snapshot(), Some(stream.tx.subscribe())),
            None => (vec![], None),
        }
    };

    let to_event = |ev: crate::state::ProgressEvent| {
        Ok::<_, Infallible>(
            Event::default()
                .event("progress")
                .json_data(ev)
                .unwrap_or_else(|_| Event::default().data("bad-event")),
        )
    };

    // History first (replay). If the run already finished and the stream
    // was evicted, fall back to a synthesized Done.
    let history_stream = if !snapshot.is_empty() {
        futures_util::stream::iter(snapshot.into_iter().map(to_event)).boxed()
    } else if rx.is_none() {
        futures_util::stream::iter(std::iter::once(to_event(
            crate::state::ProgressEvent::Done { ok: true },
        )))
        .boxed()
    } else {
        futures_util::stream::iter(std::iter::empty()).boxed()
    };

    let combined = if let Some(rx) = rx {
        let live = BroadcastStream::new(rx).filter_map(move |msg| async move {
            match msg {
                Ok(ev) => Some(to_event(ev)),
                Err(_) => None, // lagged / closed
            }
        });
        history_stream.chain(live).boxed()
    } else {
        history_stream
    };

    Sse::new(combined).keep_alive(KeepAlive::default()).into_response()
}

#[derive(Debug, Deserialize)]
pub struct BrowseQuery {
    /// Directory to list. If absent, defaults to `$HOME` (or `/` if no home).
    pub path: Option<PathBuf>,
}

#[derive(Debug, serde::Serialize)]
pub struct BrowseResponse {
    pub current: PathBuf,
    pub parent: Option<PathBuf>,
    pub dirs: Vec<BrowseEntry>,
    pub files: Vec<BrowseFile>,
}

#[derive(Debug, serde::Serialize)]
pub struct BrowseEntry {
    pub name: String,
    pub path: PathBuf,
}

#[derive(Debug, serde::Serialize)]
pub struct BrowseFile {
    pub name: String,
    pub path: PathBuf,
    pub size: u64,
    pub format: String,
}

/// List photo-relevant entries in a server-side directory.
///
/// Windows specifics:
/// - An empty / absent `path` returns the "This PC" pseudo-view that lists
///   every mounted drive letter as a dir entry. Lets users pick D:, E:, etc.
/// - `parent` of a drive root (`C:\`) is `Some("")` (the drives-view marker)
///   instead of `None`, so the UI's "up" button can take the user there.
/// - `fs::canonicalize` returns the verbatim form `\\?\C:\…`; we strip that
///   prefix so displayed paths look natural.
pub async fn browse(
    axum::extract::Query(q): axum::extract::Query<BrowseQuery>,
) -> Result<Json<BrowseResponse>, (StatusCode, String)> {
    // Drives view: Windows with no path or explicit empty path.
    #[cfg(windows)]
    {
        let empty = q
            .path
            .as_ref()
            .map(|p| p.as_os_str().is_empty())
            .unwrap_or(true);
        if empty {
            return Ok(Json(BrowseResponse {
                current: PathBuf::new(),
                parent: None,
                dirs: windows_drives(),
                files: vec![],
            }));
        }
    }

    // Default landing: /mnt on WSL (so users see /mnt/c, /mnt/d at a glance);
    // home dir elsewhere.
    let target = q.path.unwrap_or_else(|| {
        let mnt = PathBuf::from("/mnt");
        if cfg!(target_os = "linux") && mnt.is_dir() {
            // Heuristic: under WSL, /mnt is the Windows-drive root.
            mnt
        } else {
            dirs::home_dir().unwrap_or_else(|| PathBuf::from("/"))
        }
    });

    let canonical = match std::fs::canonicalize(&target) {
        Ok(p) => strip_verbatim_prefix(p),
        Err(e) => return Err((StatusCode::BAD_REQUEST, format!("{}: {e}", target.display()))),
    };

    // Enforce the configured root whitelist before any read_dir. The
    // canonicalize above ensures `..` and symlinks can't be used to escape.
    let roots = allowed_roots();
    if !path_under(&canonical, &roots) {
        return Err((
            StatusCode::FORBIDDEN,
            format!(
                "{} is outside the configured browse roots; set PHOTO_PICK_BROWSE_ROOTS to widen",
                canonical.display()
            ),
        ));
    }

    let read = match std::fs::read_dir(&canonical) {
        Ok(r) => r,
        Err(e) => return Err((StatusCode::FORBIDDEN, format!("{}: {e}", canonical.display()))),
    };

    let mut dirs: Vec<BrowseEntry> = Vec::new();
    let mut files: Vec<BrowseFile> = Vec::new();
    for entry in read.flatten() {
        let path = entry.path();
        let Some(name_os) = path.file_name() else { continue };
        let name = name_os.to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        if meta.is_dir() {
            dirs.push(BrowseEntry { name, path });
        } else if meta.is_file() {
            if let Some(format) = classify_extension(&path) {
                files.push(BrowseFile {
                    name,
                    path,
                    size: meta.len(),
                    format: format!("{:?}", format),
                });
            }
        }
    }

    dirs.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    files.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));

    // `mut` is only needed under cfg(windows) below; allow on other targets.
    #[allow(unused_mut)]
    let mut parent = canonical.parent().map(|p| p.to_path_buf());
    #[cfg(windows)]
    if parent.is_none() && is_drive_root(&canonical) {
        // Take the user up to the drives view instead of dead-ending.
        parent = Some(PathBuf::new());
    }

    Ok(Json(BrowseResponse {
        current: canonical,
        parent,
        dirs,
        files,
    }))
}

#[derive(Debug, Deserialize)]
pub struct RevealQuery {
    /// File or directory to surface in the OS file manager. Canonicalized
    /// + checked against `PHOTO_PICK_BROWSE_ROOTS` before spawning.
    pub path: PathBuf,
}

/// Open the OS file manager with `path` selected (or, on Linux, the parent
/// directory open in the default file manager). Used by the apply toast so
/// the user can jump straight to the on-disk delete manifest. Each platform
/// command is spawned directly without going through a shell so unusual
/// characters in the path can't be interpreted as arguments.
pub async fn reveal(
    axum::extract::Query(q): axum::extract::Query<RevealQuery>,
) -> Result<StatusCode, (StatusCode, String)> {
    // Same allow-list gate as /browse — a malicious caller (or an XSS in
    // some unrelated page same-origin to this server) must not be able to
    // pop the user's file manager onto arbitrary system paths.
    let canonical = match std::fs::canonicalize(&q.path) {
        Ok(p) => strip_verbatim_prefix(p),
        Err(e) => return Err((StatusCode::BAD_REQUEST, format!("{}: {e}", q.path.display()))),
    };
    let roots = allowed_roots();
    if !path_under(&canonical, &roots) {
        return Err((
            StatusCode::FORBIDDEN,
            format!("{} is outside PHOTO_PICK_BROWSE_ROOTS", canonical.display()),
        ));
    }
    let result = tokio::task::spawn_blocking(move || -> std::io::Result<()> {
        #[cfg(target_os = "macos")]
        {
            std::process::Command::new("open")
                .arg("-R")
                .arg(&canonical)
                .spawn()
                .map(|_| ())
        }
        #[cfg(target_os = "windows")]
        {
            // `explorer /select,<path>` requires the flag and path as a single
            // argv slot. Direct spawn means Rust quotes it once via the
            // platform's standard escaping and explorer parses it back.
            std::process::Command::new("explorer")
                .arg(format!("/select,{}", canonical.display()))
                .spawn()
                .map(|_| ())
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            // xdg-open doesn't support "select this file"; opening the
            // containing dir is the closest portable equivalent.
            let target = canonical
                .parent()
                .map(std::path::Path::to_path_buf)
                .unwrap_or_else(|| canonical.clone());
            std::process::Command::new("xdg-open")
                .arg(&target)
                .spawn()
                .map(|_| ())
        }
    })
    .await;
    match result {
        Ok(Ok(())) => Ok(StatusCode::NO_CONTENT),
        Ok(Err(e)) => Err((StatusCode::INTERNAL_SERVER_ERROR, format!("reveal: {e}"))),
        Err(e) => Err((StatusCode::INTERNAL_SERVER_ERROR, format!("reveal task: {e}"))),
    }
}

/// Strip Windows' verbatim/extended-length prefix (`\\?\`) and the UNC variant
/// (`\\?\UNC\server\share` → `\\server\share`). No-op on non-Windows.
#[cfg(windows)]
pub(crate) fn strip_verbatim_prefix(p: PathBuf) -> PathBuf {
    let s = p.to_string_lossy().into_owned();
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{rest}"));
    }
    if let Some(rest) = s.strip_prefix(r"\\?\") {
        return PathBuf::from(rest);
    }
    p
}
#[cfg(not(windows))]
pub(crate) fn strip_verbatim_prefix(p: PathBuf) -> PathBuf { p }

#[cfg(windows)]
fn is_drive_root(p: &std::path::Path) -> bool {
    // "C:\", "D:\" etc. — 3 chars, second is ':', last is '\\'.
    p.to_str().is_some_and(|s| {
        let b = s.as_bytes();
        b.len() == 3 && b[1] == b':' && b[2] == b'\\'
    })
}

/// Enumerate mounted drive letters by probing A:\…Z:\. Cheap (26 stat calls)
/// and avoids pulling in `winapi`/`windows` for one feature.
#[cfg(windows)]
fn windows_drives() -> Vec<BrowseEntry> {
    let mut out = Vec::new();
    for letter in b'A'..=b'Z' {
        let s = format!("{}:\\", letter as char);
        if std::path::Path::new(&s).is_dir() {
            out.push(BrowseEntry { name: s.clone(), path: PathBuf::from(s) });
        }
    }
    out
}

pub async fn get_run(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    // Restore picks/photos from disk if this is a run loaded from the index
    // on startup (stub with empty composition_picks). No-op once hydrated.
    state.ensure_rehydrated(&id).await;
    // Files already deleted (by an apply, or outside the app) drop out of
    // the groups, so they're neither offered for review nor deleted again.
    let gone = state.missing_photos(&id).await;
    let guard = state.runs.lock().await;
    let Some(rec) = guard.get(&id) else {
        return (StatusCode::NOT_FOUND, "run not found").into_response();
    };

    let mut resp = serde_json::to_value(rec).unwrap();

    let picks_view: Vec<serde_json::Value> = rec
        .composition_picks
        .iter()
        .enumerate()
        .map(|(idx, cp)| pick_view(rec, idx, cp, &gone))
        .collect();
    resp["composition_picks"] = serde_json::Value::Array(picks_view);
    resp["deleted_count"] = serde_json::json!(gone.len());

    Json(resp).into_response()
}

/// Compare two runs' algorithmic keep-sets, matching photos across runs by
/// content hash (photo ids are per-run). Answers "what did this scan keep
/// that the other didn't?" — the "did my parameter change help" workflow.
/// User verdict overrides live in the browser and are NOT folded in here.
pub async fn diff_runs(
    State(state): State<AppState>,
    Path((run_id, other_id)): Path<(String, String)>,
) -> impl IntoResponse {
    state.ensure_rehydrated(&run_id).await;
    state.ensure_rehydrated(&other_id).await;
    let guard = state.runs.lock().await;
    let (Some(a), Some(b)) = (guard.get(&run_id), guard.get(&other_id)) else {
        return (StatusCode::NOT_FOUND, "run not found").into_response();
    };
    if a.composition_picks.is_empty() || b.composition_picks.is_empty() {
        return (
            StatusCode::CONFLICT,
            "both runs need composition data (completed scans with CLIP enabled)",
        )
            .into_response();
    }

    // sha256_short → (photo_id, filename) for the algorithm's kept set.
    let kept_by_sha = |rec: &RunRecord| -> HashMap<[u8; 16], (String, Option<String>)> {
        let mut out = HashMap::new();
        for cp in &rec.composition_picks {
            for (pid, _) in &cp.kept {
                if let Some(p) = rec.photos.get(pid) {
                    let name = p.path.file_name().map(|n| n.to_string_lossy().to_string());
                    out.insert(p.sha256_short, (pid.0.to_string(), name));
                }
            }
        }
        out
    };
    let all_shas = |rec: &RunRecord| -> std::collections::HashSet<[u8; 16]> {
        rec.photos.values().map(|p| p.sha256_short).collect()
    };

    let kept_a = kept_by_sha(a);
    let kept_b = kept_by_sha(b);
    let shas_a = all_shas(a);
    let shas_b = all_shas(b);

    let entry = |run: &str, id: &String, name: &Option<String>, in_other: bool| {
        serde_json::json!({
            "run_id": run,
            "photo_id": id,
            "filename": name,
            // false ⇒ the photo isn't in the other run at all (new/removed
            // file), true ⇒ same content, different verdict.
            "present_in_other": in_other,
        })
    };
    // Kept here but not kept there.
    let added: Vec<_> = kept_a
        .iter()
        .filter(|(sha, _)| !kept_b.contains_key(*sha))
        .map(|(sha, (id, name))| entry(&run_id, id, name, shas_b.contains(sha)))
        .collect();
    let removed: Vec<_> = kept_b
        .iter()
        .filter(|(sha, _)| !kept_a.contains_key(*sha))
        .map(|(sha, (id, name))| entry(&other_id, id, name, shas_a.contains(sha)))
        .collect();

    Json(serde_json::json!({
        "run_id": run_id,
        "other_id": other_id,
        "kept_here": kept_a.len(),
        "kept_there": kept_b.len(),
        "added_kept": added,
        "removed_kept": removed,
        "photos_only_here": shas_a.difference(&shas_b).count(),
        "photos_only_there": shas_b.difference(&shas_a).count(),
    }))
    .into_response()
}

/// Byte-identical duplicate sets within a run, grouped by content hash.
/// Catches "imported the same card twice" / "copy lives in two folders" —
/// zero extra computation, the scanner already hashed every file.
pub async fn exact_duplicates(
    State(state): State<AppState>,
    Path(run_id): Path<String>,
) -> impl IntoResponse {
    state.ensure_rehydrated(&run_id).await;
    let guard = state.runs.lock().await;
    let Some(rec) = guard.get(&run_id) else {
        return (StatusCode::NOT_FOUND, "run not found").into_response();
    };
    let mut by_sha: HashMap<[u8; 16], Vec<&photo_pick_core::ingest::PhotoRef>> = HashMap::new();
    for p in rec.photos.values() {
        by_sha.entry(p.sha256_short).or_default().push(p);
    }
    let mut groups: Vec<serde_json::Value> = Vec::new();
    let mut redundant = 0usize;
    for (_, mut members) in by_sha {
        if members.len() < 2 {
            continue;
        }
        members.sort_by(|a, b| a.path.cmp(&b.path));
        redundant += members.len() - 1;
        groups.push(serde_json::json!({
            "photos": members
                .iter()
                .map(|p| serde_json::json!({
                    "photo_id": p.id.0.to_string(),
                    "filename": p.path.file_name().map(|n| n.to_string_lossy().to_string()),
                    "path": p.path,
                }))
                .collect::<Vec<_>>(),
        }));
    }
    // Deterministic order for the UI: biggest sets first, then by first path.
    groups.sort_by_key(|g| std::cmp::Reverse(g["photos"].as_array().map(|a| a.len()).unwrap_or(0)));
    Json(serde_json::json!({
        "groups": groups,
        "redundant_count": redundant,
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
pub struct SimilarQuery {
    pub k: Option<usize>,
}

/// Nearest neighbours of one photo by CLIP cosine similarity, computed from
/// the run's on-disk feature cache (embeddings are already extracted and
/// stored there — this endpoint never touches the image files).
pub async fn similar_photos(
    State(state): State<AppState>,
    Path((run_id, photo_id)): Path<(String, String)>,
    axum::extract::Query(q): axum::extract::Query<SimilarQuery>,
) -> impl IntoResponse {
    let Ok(uuid) = Uuid::parse_str(&photo_id) else {
        return (StatusCode::BAD_REQUEST, "bad photo id").into_response();
    };
    let target_pid = photo_pick_core::ingest::PhotoId(uuid);
    let k = q.k.unwrap_or(12).clamp(1, 48);

    state.ensure_rehydrated(&run_id).await;
    // Snapshot everything the blocking task needs, then release the lock.
    let (target_sha, others, cache_path) = {
        let guard = state.runs.lock().await;
        let Some(rec) = guard.get(&run_id) else {
            return (StatusCode::NOT_FOUND, "run not found").into_response();
        };
        let Some(target) = rec.photos.get(&target_pid) else {
            return (StatusCode::NOT_FOUND, "photo not in run").into_response();
        };
        let others: Vec<(String, Option<String>, [u8; 16])> = rec
            .photos
            .values()
            .filter(|p| p.id != target_pid && p.sha256_short != target.sha256_short)
            .map(|p| {
                (
                    p.id.0.to_string(),
                    p.path.file_name().map(|n| n.to_string_lossy().to_string()),
                    p.sha256_short,
                )
            })
            .collect();
        (
            target.sha256_short,
            others,
            cache_root(&rec.output, &rec.id).join(".cache.db"),
        )
    };

    let result = tokio::task::spawn_blocking(move || -> Result<Vec<serde_json::Value>, String> {
        let cache = photo_pick_core::cache::CacheStore::open(&cache_path)
            .map_err(|e| format!("open feature cache: {e}"))?;
        let target_embed = cache
            .get(&target_sha, target_pid)
            .map_err(|e| e.to_string())?
            .and_then(|f| f.clip_embed)
            .ok_or_else(|| "no CLIP embedding cached for this photo (scan with CLIP enabled first)".to_string())?;
        let mut scored: Vec<(f32, String, Option<String>)> = Vec::with_capacity(others.len());
        for (pid, filename, sha) in others {
            let Ok(Some(feat)) = cache.get(&sha, target_pid) else { continue };
            let Some(embed) = feat.clip_embed else { continue };
            if embed.len() != target_embed.len() {
                continue;
            }
            // Embeddings are L2-normalized at encode time, so the dot
            // product IS the cosine similarity.
            let sim: f32 = target_embed.iter().zip(embed.iter()).map(|(a, b)| a * b).sum();
            scored.push((sim, pid, filename));
        }
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(k);
        Ok(scored
            .into_iter()
            .map(|(sim, pid, filename)| {
                serde_json::json!({
                    "photo_id": pid,
                    "filename": filename,
                    "similarity": sim,
                })
            })
            .collect())
    })
    .await;

    match result {
        Ok(Ok(items)) => Json(serde_json::json!({ "similar": items })).into_response(),
        Ok(Err(msg)) => (StatusCode::CONFLICT, msg).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("similar task: {e}")).into_response(),
    }
}

fn photo_view(
    rec: &RunRecord,
    pid: &photo_pick_core::ingest::PhotoId,
    final_score: Option<photo_pick_core::scoring::FinalScore>,
) -> serde_json::Value {
    let p = rec.photos.get(pid);
    serde_json::json!({
        "photo_id": pid.0.to_string(),
        "filename": p.and_then(|p| p.path.file_name().map(|n| n.to_string_lossy().to_string())),
        "captured_at": p.and_then(|p| p.captured_at),
        "iso": p.and_then(|p| p.iso),
        "final_score": final_score,
    })
}

fn scene_label(s: photo_pick_core::scoring::Scene) -> &'static str {
    match s {
        photo_pick_core::scoring::Scene::Portrait => "portrait",
        photo_pick_core::scoring::Scene::Landscape => "landscape",
        photo_pick_core::scoring::Scene::Mixed => "mixed",
    }
}

/// Smallest score margin of any keep/drop call made in the group: the last
/// kept vs the first rejected photo of the composition contest, and the
/// last survivor vs the first reject of each burst. `None` when the group
/// held no contest (a single photo). A small margin means the call was close.
fn decision_margin(cp: &CompositionPick) -> Option<f32> {
    let mut margin: Option<f32> = None;
    let mut push = |m: f32| margin = Some(margin.map_or(m, |cur: f32| cur.min(m)));
    if let (Some(k), Some(r)) = (cp.kept.last(), cp.rejected.first()) {
        push(k.1.value - r.1.value);
    }
    for b in &cp.bursts {
        if b.kept >= 1 && b.kept < b.ranked.len() {
            push(b.ranked[b.kept - 1].1.value - b.ranked[b.kept].1.value);
        }
    }
    margin
}

/// Review-facing JSON for one composition group: kept / rejected members,
/// the Stage A rejects of its bursts, and hints for "what needs a human".
/// One composition group as the UI sees it. Photos in `gone` (no longer on
/// disk) are left out; the group itself stays, possibly empty, so group
/// indices stay stable for routes and cached explanations.
fn pick_view(
    rec: &RunRecord,
    idx: usize,
    cp: &CompositionPick,
    gone: &HashSet<photo_pick_core::ingest::PhotoId>,
) -> serde_json::Value {
    let scene = cp
        .kept
        .first()
        .or_else(|| cp.rejected.first())
        .map(|(_, fs)| scene_label(fs.scene))
        .unwrap_or("unknown");
    // Photo → (burst id, rank within burst, burst size) for multi-frame bursts.
    let mut burst_of: HashMap<photo_pick_core::ingest::PhotoId, (String, usize, usize)> =
        HashMap::new();
    for b in &cp.bursts {
        let bid = b.burst_id.0.to_string();
        for (rank, (pid, _)) in b.ranked.iter().enumerate() {
            burst_of.insert(*pid, (bid.clone(), rank + 1, b.ranked.len()));
        }
    }
    let with_burst = |pid: &photo_pick_core::ingest::PhotoId,
                      fs: photo_pick_core::scoring::FinalScore| {
        let mut v = photo_view(rec, pid, Some(fs));
        if let Some((bid, rank, size)) = burst_of.get(pid) {
            v["burst"] = serde_json::json!({ "id": bid, "rank": rank, "size": size });
        }
        v
    };
    let live = |(pid, _): &&(photo_pick_core::ingest::PhotoId, photo_pick_core::scoring::FinalScore)| {
        !gone.contains(pid)
    };
    let kept: Vec<_> = cp.kept.iter().filter(live).map(|(pid, fs)| with_burst(pid, *fs)).collect();
    let rejected: Vec<_> =
        cp.rejected.iter().filter(live).map(|(pid, fs)| with_burst(pid, *fs)).collect();
    let burst_rejected: Vec<_> =
        cp.burst_rejected().filter(live).map(|(pid, fs)| with_burst(pid, *fs)).collect();
    let total = kept.len() + rejected.len() + burst_rejected.len();
    let closed_eyes_kept = cp.kept.iter().filter(live).any(|(_, fs)| fs.closed_eyes > 0);
    serde_json::json!({
        "index": idx,
        "id": cp.group.id.0.to_string(),
        "scene": scene,
        "kept": kept,
        "rejected": rejected,
        "burst_rejected": burst_rejected,
        "review": {
            "total": total,
            "margin": decision_margin(cp),
            "closed_eyes_kept": closed_eyes_kept,
        },
    })
}

/// Stream a small JPEG thumbnail of the requested photo (256px long edge).
pub async fn get_thumb(
    State(state): State<AppState>,
    Path((run_id, photo_id)): Path<(String, String)>,
) -> impl IntoResponse {
    serve_jpeg(state, run_id, photo_id, 256, 75).await
}

/// Stream a larger preview JPEG (default 1920px long edge, quality 88) for
/// the lightbox "view original" feature. Optional `?size=N` query param.
pub async fn get_preview(
    State(state): State<AppState>,
    Path((run_id, photo_id)): Path<(String, String)>,
    axum::extract::Query(q): axum::extract::Query<PreviewQuery>,
) -> impl IntoResponse {
    let size = q.size.unwrap_or(1920).clamp(512, 4096);
    serve_jpeg(state, run_id, photo_id, size, 88).await
}

#[derive(Debug, Deserialize)]
pub struct PreviewQuery {
    pub size: Option<u32>,
}

async fn serve_jpeg(
    state: AppState,
    run_id: String,
    photo_id: String,
    long_edge: u32,
    quality: u8,
) -> axum::response::Response {
    let parsed = match Uuid::parse_str(&photo_id) {
        Ok(u) => u,
        Err(_) => return (StatusCode::BAD_REQUEST, "bad photo id").into_response(),
    };
    let pid = photo_pick_core::ingest::PhotoId(parsed);

    // LRU lookup — for RAW this avoids 100s of ms of byte-scan + decode on
    // every grid render.
    let key = crate::state::ThumbKey { photo_id: pid, long_edge, quality };
    if let Some(bytes) = state.thumb_cache.get(&key) {
        return jpeg_response(bytes);
    }

    // After a restart the photos map is empty until the first detail
    // touch — rehydrate from the on-disk report so /thumb works.
    state.ensure_rehydrated(&run_id).await;
    let (photo_ref, output_dir) = {
        let guard = state.runs.lock().await;
        let Some(rec) = guard.get(&run_id) else {
            return (StatusCode::NOT_FOUND, "run not found").into_response();
        };
        let Some(p) = rec.photos.get(&pid) else {
            return (StatusCode::NOT_FOUND, "photo not in run").into_response();
        };
        (p.clone(), cache_root(&rec.output, &rec.id).to_owned())
    };

    // Disk thumb cache (populated by the pipeline during scan). Hits skip the
    // RAW byte-scan entirely — only matters when `long_edge` matches the
    // cache's spec; otherwise fall through to decode-and-encode.
    let sha = photo_ref.sha256_short;
    let thumb_cache_disk = photo_pick_core::output::ThumbDiskCache::new(
        output_dir.join(".thumbs"),
        photo_pick_core::output::DEFAULT_THUMB_LONG_EDGE,
        photo_pick_core::output::DEFAULT_THUMB_QUALITY,
    );
    let cached_long_edge = thumb_cache_disk.spec().long_edge;
    let cached_quality = thumb_cache_disk.quality();
    if long_edge <= cached_long_edge && quality <= cached_quality {
        if let Some(bytes) = thumb_cache_disk.read(&sha) {
            state.thumb_cache.put(key.clone(), bytes.clone());
            return jpeg_response(bytes);
        }
    }

    // Cap concurrent decodes (see AppState.image_decode_semaphore). Queue
    // here keeps fast-scrolling grids from saturating tokio's blocking pool
    // and starving the run-completion writes that also live there.
    let _permit = state
        .image_decode_semaphore
        .clone()
        .acquire_owned()
        .await
        .expect("image decode semaphore closed");
    let result = tokio::task::spawn_blocking(move || -> Result<Vec<u8>, String> {
        let img = decode_thumbnail_for(&photo_ref, ThumbnailSpec { long_edge })
            .map_err(|e| e.to_string())?;
        encode_jpeg(&img, quality).map_err(|e| e.to_string())
    })
    .await;

    match result {
        Ok(Ok(bytes)) => {
            state.thumb_cache.put(key, bytes.clone());
            jpeg_response(bytes)
        }
        Ok(Err(msg)) => (StatusCode::INTERNAL_SERVER_ERROR, msg).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("task: {e}")).into_response(),
    }
}

fn jpeg_response(bytes: Vec<u8>) -> axum::response::Response {
    (
        [
            ("content-type", "image/jpeg".to_string()),
            ("cache-control", "max-age=3600".to_string()),
        ],
        bytes,
    )
        .into_response()
}

pub async fn list_runs(State(state): State<AppState>) -> Json<serde_json::Value> {
    let guard = state.runs.lock().await;
    let runs: Vec<&RunRecord> = guard.values().collect();
    Json(serde_json::to_value(runs).unwrap())
}

/// Capability endpoint: which ONNX execution providers are actually compiled
/// into this build. The UI uses this to filter the provider dropdown so a
/// user on a CPU-only build doesn't pick "CUDA" and silently fall back.
pub async fn list_providers() -> Json<serde_json::Value> {
    use photo_pick_core::models::{available_providers, ExecutionProvider};
    let to_str = |ep: ExecutionProvider| match ep {
        ExecutionProvider::Cpu => "cpu",
        ExecutionProvider::Cuda => "cuda",
        ExecutionProvider::CoreMl => "coreml",
        ExecutionProvider::DirectMl => "directml",
    };
    let providers: Vec<&'static str> = available_providers().into_iter().map(to_str).collect();
    Json(serde_json::json!({ "providers": providers }))
}

/// Accept only a fixed model set, never client-provided paths or URLs.
pub async fn install_models(Json(()): Json<()>) -> Result<Json<serde_json::Value>, StatusCode> {
    #[cfg(feature = "onnx")]
    {
        use photo_pick_core::models::{cache::ensure_model, clip::CLIP_VIT_B32_VISION};
        use photo_pick_core::scoring::face_yunet::{OCEC_EYE_STATE, YUNET_FACE};
        static INSTALL: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);
        let permit = INSTALL.try_acquire().map_err(|_| StatusCode::CONFLICT)?;
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            for model in [YUNET_FACE, OCEC_EYE_STATE, CLIP_VIT_B32_VISION] {
                if let Err(error) = ensure_model(&model) {
                    tracing::warn!(%error, "model installation failed");
                }
            }
        }).await.map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
        Ok(model_status().await)
    }
    #[cfg(not(feature = "onnx"))]
    Err(StatusCode::NOT_IMPLEMENTED)
}

/// Verify existing model files on a blocking worker. Never trigger a download here.
pub async fn model_status() -> Json<serde_json::Value> {
    #[cfg(feature="onnx")]
    {
        use photo_pick_core::models::{cache::present,clip::CLIP_VIT_B32_VISION};
        use photo_pick_core::scoring::{face_yunet::OCEC_EYE_STATE,face_yunet::YUNET_FACE};
        return Json(tokio::task::spawn_blocking(||serde_json::json!({
            "clip":present(&CLIP_VIT_B32_VISION),
            "face":present(&YUNET_FACE) && present(&OCEC_EYE_STATE)
        })).await.unwrap_or_default());
    }
    #[cfg(not(feature="onnx"))]
    Json(serde_json::Value::Null)
}

/// Server version + environment snapshot. Useful for bug reports — drop it
/// into an issue and we instantly know which build, which providers, and
/// where artifacts live.
pub async fn info() -> Json<serde_json::Value> {
    use photo_pick_core::models::{available_providers, ExecutionProvider};
    let to_str = |ep: ExecutionProvider| match ep {
        ExecutionProvider::Cpu => "cpu",
        ExecutionProvider::Cuda => "cuda",
        ExecutionProvider::CoreMl => "coreml",
        ExecutionProvider::DirectMl => "directml",
    };
    let providers: Vec<&'static str> = available_providers().into_iter().map(to_str).collect();
    let data_dir = dirs::data_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("photo-pick");
    Json(serde_json::json!({
        "name": "photo-pick",
        "version": env!("CARGO_PKG_VERSION"),
        "providers": providers,
        "data_dir": data_dir,
    }))
}

/// Liveness probe for reverse proxies / container orchestration. Always 200
/// as long as the axum server is accepting connections.
pub async fn health() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "status": "ok" }))
}

/// Most photos one explain request sends; bigger groups send their
/// survivors first, then the best burst rejects.
const VLM_MAX_IMAGES: usize = 8;

#[derive(Debug, Deserialize)]
pub struct ExplainRequest {
    /// Index into the run's composition_picks vector.
    pub composition_index: usize,
    /// "openai" or "anthropic" (default: "openai"). Used when `vlm` is None.
    #[serde(default = "default_provider")]
    pub provider: String,
    /// Optional per-request VLM override. When present, instantiates a provider
    /// with these values directly instead of reading server environment vars.
    /// Lets the UI store its own keys / point at any OpenAI-compatible service.
    #[serde(default)]
    pub vlm: Option<VlmConfig>,
    /// UI language code ("en"/"zh") — the prompt asks the model to respond
    /// in this language. Defaults to English.
    #[serde(default = "default_lang")]
    pub language: String,
}

fn default_lang() -> String { "en".into() }

#[derive(Debug, Deserialize)]
pub struct VlmConfig {
    /// "openai" (OpenAI-compatible chat completions) or "anthropic" (Messages API).
    pub provider: String,
    pub base_url: String,
    pub api_key: String,
    pub model: String,
}

fn default_provider() -> String { "openai".into() }

/// Send a composition group's photos to a VLM and return its explanation.
/// Results are cached in the run record — re-asking the same composition with
/// the same provider returns instantly.
pub async fn explain(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(req): Json<ExplainRequest>,
) -> impl IntoResponse {
    // Persisted runs come back with empty picks/photos until first detail
    // touch — restore them from the on-disk report before the VLM call.
    state.ensure_rehydrated(&id).await;
    // Snapshot what we need without holding the lock across the blocking call.
    // The cache key incorporates the resolved provider name + optional model,
    // so flipping providers (openai → anthropic) or models doesn't return the
    // stale prior answer.
    let cache_provider_key = match &req.vlm {
        Some(v) => format!("{}:{}", v.provider, v.model),
        None => req.provider.clone(),
    };
    let snapshot = {
        let guard = state.runs.lock().await;
        let Some(rec) = guard.get(&id) else {
            return (StatusCode::NOT_FOUND, "run not found").into_response();
        };
        if let Some(cached) = rec.explanations.get(&req.composition_index) {
            if cached.provider == cache_provider_key && cached.language == req.language {
                return Json(serde_json::to_value(cached).unwrap()).into_response();
            }
        }
        let Some(pick) = rec.composition_picks.get(req.composition_index) else {
            return (StatusCode::NOT_FOUND, "composition_index out of range").into_response();
        };
        let scene = pick
            .kept
            .first()
            .or_else(|| pick.rejected.first())
            .map(|(_, fs)| match fs.scene {
                photo_pick_core::scoring::Scene::Portrait => "portrait",
                photo_pick_core::scoring::Scene::Landscape => "landscape",
                photo_pick_core::scoring::Scene::Mixed => "mixed",
            })
            .unwrap_or("unknown")
            .to_string();
        let kept_count = pick.kept.len().max(1);
        // Every photo of the group — composition survivors, then the burst
        // rejects best first — capped so the request stays a sensible size.
        let mut burst_rejects: Vec<_> = pick.burst_rejected().collect();
        burst_rejects.sort_by(|a, b| b.1.value.total_cmp(&a.1.value));
        let entries: Vec<(String, photo_pick_core::ingest::PhotoRef)> = pick
            .kept
            .iter()
            .chain(pick.rejected.iter())
            .chain(burst_rejects)
            .filter_map(|(pid, _)| {
                let p = rec.photos.get(pid)?;
                let label = p.path.file_name()?.to_string_lossy().to_string();
                Some((label, p.clone()))
            })
            .take(VLM_MAX_IMAGES)
            .collect();
        (scene, kept_count, entries)
    };

    let (scene, kept_count, entries) = snapshot;
    let provider_name = req.provider.clone();
    let vlm_override = req.vlm;
    let cache_key_for_task = cache_provider_key.clone();
    let language = req.language.clone();
    let index = req.composition_index;
    let runs = state.runs.clone();

    let result = tokio::task::spawn_blocking(move || -> Result<ExplanationRecord, String> {
        let provider: Box<dyn VlmProvider> = match &vlm_override {
            Some(v) => match v.provider.as_str() {
                "openai" => Box::new(
                    OpenAiProvider::from_parts(v.api_key.clone(), v.model.clone(), v.base_url.clone())
                ),
                "anthropic" => Box::new(
                    AnthropicProvider::from_parts(v.api_key.clone(), v.model.clone(), v.base_url.clone())
                ),
                other => return Err(format!("unknown provider: {other}")),
            },
            None => match provider_name.as_str() {
                "openai" => Box::new(OpenAiProvider::from_env().map_err(|e| e.to_string())?),
                "anthropic" => Box::new(AnthropicProvider::from_env().map_err(|e| e.to_string())?),
                other => return Err(format!("unknown provider: {other}")),
            },
        };

        // Large enough to judge focus and eyes: 1280 px for small groups,
        // 1024 px when there are more frames to send. Decoded in parallel on
        // a pool bounded by the CPU count (RAW files take the cheap embedded-
        // preview path), preserving attachment order.
        let long_edge = if entries.len() <= 4 { 1280 } else { 1024 };
        let prep_start = std::time::Instant::now();
        let n_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(entries.len())
            .max(1);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let slots: Vec<std::sync::Mutex<Option<VlmImage>>> =
            entries.iter().map(|_| std::sync::Mutex::new(None)).collect();
        std::thread::scope(|scope| {
            for _ in 0..n_workers {
                scope.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((label, photo)) = entries.get(i) else { break };
                    let encoded = decode_thumbnail_for(photo, ThumbnailSpec { long_edge })
                        .and_then(|img| encode_jpeg(&img, 85));
                    match encoded {
                        Ok(jpeg_bytes) => {
                            *slots[i].lock().unwrap() =
                                Some(VlmImage { jpeg_bytes, label: label.clone() });
                        }
                        Err(e) => {
                            tracing::warn!(path = %photo.path.display(), error = %e, "vlm explain: image failed; photo omitted");
                        }
                    }
                });
            }
        });
        // Attachment number (1-based) → photo id, for the photos that made it.
        let mut sent_ids: Vec<String> = Vec::new();
        let mut images: Vec<VlmImage> = Vec::new();
        for (slot, (_, photo)) in slots.into_iter().zip(&entries) {
            if let Some(img) = slot.into_inner().ok().flatten() {
                sent_ids.push(photo.id.0.to_string());
                images.push(img);
            }
        }
        tracing::info!(
            n_images = images.len(),
            elapsed_ms = prep_start.elapsed().as_millis() as u64,
            "vlm explain: images prepared"
        );
        if images.is_empty() {
            return Err("no photos in this group could be loaded".into());
        }
        let total = images.len();

        let prompt = explain_group_prompt(&scene, kept_count.min(total), total, &language);
        let req = VlmRequest::new(prompt, images).with_max_tokens(1600);
        let text = provider.complete(&req).map_err(|e| e.to_string())?;
        let parsed = parse_ranking(&text, total);
        let id_of = |image: usize| sent_ids.get(image - 1).cloned();
        let ranking = parsed.as_ref().map(|r| {
            r.ranking
                .iter()
                .enumerate()
                .filter_map(|(i, x)| {
                    Some(AiRankEntry { photo_id: id_of(x.image)?, rank: i + 1, reason: x.reason.clone() })
                })
                .collect::<Vec<_>>()
        });
        Ok(ExplanationRecord {
            // Provider field doubles as cache key; embed model so swaps invalidate.
            provider: cache_key_for_task,
            model: provider.model().to_string(),
            text,
            keep: parsed
                .as_ref()
                .map(|r| r.keep.iter().filter_map(|i| id_of(*i)).collect())
                .unwrap_or_default(),
            summary: parsed.and_then(|r| r.summary),
            ranking,
            images_sent: total,
            language,
        })
    })
    .await;

    match result {
        Ok(Ok(rec)) => {
            let mut guard = runs.lock().await;
            if let Some(run) = guard.get_mut(&id) {
                run.explanations.insert(index, rec.clone());
            }
            Json(serde_json::to_value(rec).unwrap()).into_response()
        }
        Ok(Err(msg)) => (StatusCode::BAD_GATEWAY, msg).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("task: {e}")).into_response(),
    }
}

#[derive(Debug, Deserialize)]
pub struct ApplyRequest {
    /// Photos the user wants to delete (typically the algorithm's "rejected"
    /// set minus any manually-overridden keeps). Each entry is a PhotoId UUID.
    pub delete_ids: Vec<String>,
    /// When true, items go to the OS trash (recoverable). When false, they
    /// are permanently deleted via `fs::remove_file`.
    #[serde(default = "default_use_trash")]
    pub use_trash: bool,
    /// Preview the apply: resolve + safety-check every path, but skip the
    /// actual delete. The response's `would_delete` lists what a real run
    /// would touch, and `failed` lists every entry rejected upfront
    /// (missing file, symlink escape, etc). The UI uses this to render a
    /// truthful "you're about to delete N files" dialog rather than a guess
    /// derived from in-memory state.
    #[serde(default)]
    pub dry_run: bool,
}

fn default_use_trash() -> bool { true }

#[derive(Debug, serde::Serialize)]
pub struct ApplyResult {
    pub requested: usize,
    pub deleted: usize,
    pub failed: Vec<ApplyFailure>,
    pub used_trash: bool,
    /// True when this response is the result of a `dry_run` apply. `deleted`
    /// is always zero in that case; the would-have-been-deleted paths live
    /// in `would_delete`.
    pub dry_run: bool,
    /// Populated only on dry runs — the paths an actual apply would touch.
    pub would_delete: Vec<ApplyTarget>,
    /// PhotoIds that were successfully deleted. Lets the UI clear stale
    /// verdict overrides for files that are gone without dropping the
    /// overrides on files that the apply skipped or failed.
    pub deleted_ids: Vec<String>,
    /// Path of the on-disk JSON audit trail written when at least one file
    /// was actually deleted. `None` for dry runs and zero-delete results.
    pub manifest_path: Option<PathBuf>,
}

#[derive(Debug, serde::Serialize)]
struct DeletedManifest<'a> {
    timestamp: chrono::DateTime<chrono::Utc>,
    run_id: &'a str,
    mode: &'static str,
    items: Vec<DeletedItem<'a>>,
}

#[derive(Debug, serde::Serialize)]
struct DeletedItem<'a> {
    photo_id: &'a str,
    path: &'a std::path::Path,
}

#[derive(Debug, serde::Serialize)]
pub struct ApplyTarget {
    pub photo_id: String,
    pub path: PathBuf,
}

#[derive(Debug, serde::Serialize)]
pub struct ApplyFailure {
    pub photo_id: String,
    pub path: PathBuf,
    pub error: String,
}

/// Destructively apply the user's selections: for each photo id in
/// `delete_ids`, send the source file to the OS trash (or delete outright).
pub async fn apply(
    State(state): State<AppState>,
    Path(run_id): Path<String>,
    Json(req): Json<ApplyRequest>,
) -> impl IntoResponse {
    // Photos map is empty on persisted (post-restart) runs until first
    // detail access — restore from the on-disk report so the apply works.
    state.ensure_rehydrated(&run_id).await;
    // Resolve photo ids to paths under the lock, then release before doing
    // I/O. We snapshot the run's `root` too so the off-lock safety check
    // can verify each path canonicalizes to something under that root.
    let (resolved, run_root, run_output): (Vec<(String, PathBuf, [u8; 16])>, PathBuf, PathBuf) = {
        let guard = state.runs.lock().await;
        let Some(rec) = guard.get(&run_id) else {
            return (StatusCode::NOT_FOUND, "run not found").into_response();
        };
        let mut out = Vec::with_capacity(req.delete_ids.len());
        for id_str in &req.delete_ids {
            let Ok(uuid) = Uuid::parse_str(id_str) else {
                return (StatusCode::BAD_REQUEST, format!("bad photo id: {id_str}")).into_response();
            };
            let pid = photo_pick_core::ingest::PhotoId(uuid);
            match rec.photos.get(&pid) {
                Some(p) => out.push((id_str.clone(), p.path.clone(), p.sha256_short)),
                None => {
                    return (
                        StatusCode::BAD_REQUEST,
                        format!("photo {id_str} not in run"),
                    )
                        .into_response()
                }
            }
        }
        (out, rec.root.clone(), rec.output.clone())
    };

    let use_trash = req.use_trash;
    let dry_run = req.dry_run;
    let run_id_for_task = run_id.clone();
    let result = tokio::task::spawn_blocking(move || -> ApplyResult {
        // Canonicalize once for the safety check; the actual delete still
        // targets the original path so e.g. a symlink to a same-root file
        // is unlinked at the symlink (not the target).
        let canonical_root = std::fs::canonicalize(&run_root).unwrap_or(run_root);
        let mut deleted = 0;
        let mut deleted_ids: Vec<String> = Vec::new();
        let mut failed: Vec<ApplyFailure> = Vec::new();
        let mut would_delete: Vec<ApplyTarget> = Vec::new();
        for (id, path, expected) in &resolved {
            // Safety check: refuse anything that escapes the run's source
            // root (e.g. attacker-planted symlink to /etc/shadow). Failures
            // here record-and-skip rather than abort so the rest of the
            // batch still proceeds.
            let canon = match std::fs::canonicalize(path) {
                Ok(c) => c,
                Err(e) => {
                    failed.push(ApplyFailure {
                        photo_id: id.clone(),
                        path: path.clone(),
                        error: format!("canonicalize: {e}"),
                    });
                    continue;
                }
            };
            if !canon.starts_with(&canonical_root) {
                failed.push(ApplyFailure {
                    photo_id: id.clone(),
                    path: path.clone(),
                    error: format!(
                        "refusing: resolves to {} which is outside run root {}",
                        canon.display(),
                        canonical_root.display()
                    ),
                });
                continue;
            }
            // Preview and execution verify independently, including after restart.
            if *expected == [0; 16] || photo_pick_core::ingest::hash_prefix(path).ok() != Some(*expected) {
                failed.push(ApplyFailure {
                    photo_id: id.clone(),
                    path: path.clone(),
                    error: "File changed, unreadable or missing scan hash. Rescan before deleting.".into(),
                });
                continue;
            }
            if dry_run {
                would_delete.push(ApplyTarget {
                    photo_id: id.clone(),
                    path: path.clone(),
                });
                continue;
            }
            let outcome = if use_trash {
                trash::delete(path).map_err(|e| e.to_string())
            } else {
                std::fs::remove_file(path).map_err(|e| e.to_string())
            };
            match outcome {
                Ok(()) => {
                    deleted += 1;
                    deleted_ids.push(id.clone());
                }
                Err(e) => failed.push(ApplyFailure {
                    photo_id: id.clone(),
                    path: path.clone(),
                    error: e,
                }),
            }
        }

        // Audit trail: when at least one file was actually removed, write a
        // JSON record alongside the run's reports so the user has a concrete
        // list of what disappeared. Skip on dry runs (preview) and zero
        // deletes (nothing to record). Best-effort — manifest write failure
        // shouldn't fail the apply response.
        let manifest_path = if !dry_run && !deleted_ids.is_empty() {
            // ISO8601 basic (no colons) — safe across Windows / macOS / Linux.
            let now = chrono::Utc::now();
            let ts = now.format("%Y%m%dT%H%M%SZ").to_string();
            let path = run_output.join(format!("deleted-{ts}.json"));
            // deleted_ids is a subset of resolved (skips failed) and the
            // pair list is small (handful to hundreds), so a linear lookup
            // per id is fine and keeps the path borrow lifetime trivial.
            let items: Vec<DeletedItem> = deleted_ids
                .iter()
                .filter_map(|did| {
                    resolved
                        .iter()
                        .find(|(rid, _, _)| rid == did)
                        .map(|(_, rpath, _)| DeletedItem {
                            photo_id: did,
                            path: rpath.as_path(),
                        })
                })
                .collect();
            let manifest = DeletedManifest {
                timestamp: now,
                run_id: &run_id_for_task,
                mode: if use_trash { "trash" } else { "delete" },
                items,
            };
            match (|| -> std::io::Result<()> {
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                let f = std::fs::File::create(&path)?;
                serde_json::to_writer_pretty(f, &manifest)
                    .map_err(|e| std::io::Error::other(e))?;
                Ok(())
            })() {
                Ok(()) => Some(path),
                Err(e) => {
                    tracing::warn!(?path, %e, "failed to write delete manifest");
                    None
                }
            }
        } else {
            None
        };

        ApplyResult {
            requested: resolved.len(),
            deleted,
            failed,
            used_trash: use_trash,
            dry_run,
            would_delete,
            deleted_ids,
            manifest_path,
        }
    })
    .await;

    match result {
        Ok(r) => Json(serde_json::to_value(r).unwrap()).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("apply task: {e}")).into_response(),
    }
}

#[derive(Debug, Deserialize)]
pub struct ExportRequest {
    /// Photos to copy out — typically the final kept set after the user's
    /// keep/drop overrides. Each entry is a PhotoId UUID.
    pub photo_ids: Vec<String>,
    /// Destination directory; created if it doesn't exist.
    pub target_dir: PathBuf,
    /// "copy" | "hardlink" | "symlink". Defaults to copy — exports commonly
    /// cross filesystems where hardlink fails (place_file falls back anyway).
    #[serde(default)]
    pub link_mode: Option<String>,
    /// Write an XMP sidecar (`<name>.xmp`) next to each exported file so
    /// Lightroom / Capture One / digiKam pick up the cull results: exported
    /// keepers get xmp:Rating 4, flagged ones 5, notes land in
    /// dc:description. Off by default (opt-in from the export dialog).
    #[serde(default)]
    pub write_xmp: bool,
    /// Photo ids the user flagged in the UI (drives Rating 5). Client-owned
    /// state — flags live in the browser's localStorage, so the request
    /// carries them.
    #[serde(default)]
    pub flagged_ids: Vec<String>,
    /// Per-photo free-text notes, keyed by photo id (drives dc:description).
    #[serde(default)]
    pub notes: HashMap<String, String>,
    /// Derive each sidecar's xmp:Rating from the photo's aesthetic score,
    /// ranked against every scored photo in the run (★4 top 15 %, ★3 next
    /// 30 %, ★2 next 35 %, ★1 bottom 20 %) instead of a flat 4. Flagged
    /// photos still get 5; photos without a score (CLIP off) keep 4.
    #[serde(default)]
    pub score_ratings: bool,
}

#[derive(Debug, serde::Serialize)]
pub struct ExportResult {
    pub requested: usize,
    pub exported: usize,
    pub failed: Vec<ApplyFailure>,
    pub target_dir: PathBuf,
    /// Number of XMP sidecars written (0 when `write_xmp` was false).
    pub xmp_written: usize,
    /// How many of those sidecars carry a score-derived rating (vs. the
    /// flag / fixed fallback).
    pub xmp_scored: usize,
}

/// Minimal XMP sidecar packet: xmp:Rating (1-5) plus an optional
/// dc:description carrying the user's note. This is the subset Lightroom /
/// Capture One / digiKam all read; anything fancier (labels, hierarchical
/// keywords) can layer on later without breaking these files.
fn xmp_sidecar(rating: u8, note: Option<&str>) -> String {
    let description = note
        .filter(|n| !n.trim().is_empty())
        .map(|n| {
            format!(
                "\n   <dc:description><rdf:Alt><rdf:li xml:lang=\"x-default\">{}</rdf:li></rdf:Alt></dc:description>",
                xml_escape(n)
            )
        })
        .unwrap_or_default();
    format!(
        r#"<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:dc="http://purl.org/dc/elements/1.1/"
    xmp:Rating="{rating}">{description}
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>
"#
    )
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Pick a non-colliding destination path inside `dir` for `name`. Flat layout
/// means two same-named originals from different bursts would clobber, so when
/// a name is already taken we append ` (2)`, ` (3)`… before the extension.
/// `used` is the authority (seed it with the target dir's existing entries to
/// avoid clobbering prior contents); membership check + reserve are combined
/// via `HashSet::insert`.
fn unique_dest(
    dir: &std::path::Path,
    name: &std::ffi::OsStr,
    used: &mut std::collections::HashSet<PathBuf>,
) -> PathBuf {
    let base = dir.join(name);
    if used.insert(base.clone()) {
        return base;
    }
    let p = std::path::Path::new(name);
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("file");
    let ext = p.extension().and_then(|s| s.to_str());
    let mut n = 2u32;
    loop {
        let candidate = match ext {
            Some(e) => format!("{stem} ({n}).{e}"),
            None => format!("{stem} ({n})"),
        };
        let cand = dir.join(candidate);
        if used.insert(cand.clone()) {
            return cand;
        }
        n += 1;
    }
}

/// Copy the requested photos out of the run's source into `target_dir`, flat.
/// Non-destructive counterpart to `apply` — the originals are untouched.
pub async fn export(
    State(state): State<AppState>,
    Path(run_id): Path<String>,
    Json(req): Json<ExportRequest>,
) -> impl IntoResponse {
    state.ensure_rehydrated(&run_id).await;
    // Resolve photo ids to source paths under the lock, then release for I/O.
    // Score-based star ratings are computed here too: they rank against the
    // whole run, not just the photos being exported, so a photo's stars don't
    // change with what else happens to be in the export.
    let (resolved, run_root, score_stars): (Vec<(String, PathBuf)>, PathBuf, HashMap<String, u8>) = {
        let guard = state.runs.lock().await;
        let Some(rec) = guard.get(&run_id) else {
            return (StatusCode::NOT_FOUND, "run not found").into_response();
        };
        let score_stars: HashMap<String, u8> = if req.write_xmp && req.score_ratings {
            let mut by_photo: HashMap<photo_pick_core::ingest::PhotoId, f32> = HashMap::new();
            for cp in &rec.composition_picks {
                for (pid, fs) in cp.kept.iter().chain(cp.rejected.iter()).chain(cp.burst_rejected()) {
                    by_photo.insert(*pid, fs.aesthetic);
                }
            }
            let scores: Vec<_> = by_photo.into_iter().collect();
            photo_pick_core::output::aesthetic_star_ratings(&scores)
                .into_iter()
                .map(|(pid, stars)| (pid.to_string(), stars))
                .collect()
        } else {
            HashMap::new()
        };
        let mut out = Vec::with_capacity(req.photo_ids.len());
        for id_str in &req.photo_ids {
            let Ok(uuid) = Uuid::parse_str(id_str) else {
                return (StatusCode::BAD_REQUEST, format!("bad photo id: {id_str}")).into_response();
            };
            let pid = photo_pick_core::ingest::PhotoId(uuid);
            match rec.photos.get(&pid) {
                Some(p) => out.push((id_str.clone(), p.path.clone())),
                None => {
                    return (
                        StatusCode::BAD_REQUEST,
                        format!("photo {id_str} not in run"),
                    )
                        .into_response()
                }
            }
        }
        (out, rec.root.clone(), score_stars)
    };

    let mode = parse_link_mode(req.link_mode.as_deref().unwrap_or("copy"));
    let target = req.target_dir.clone();
    let write_xmp = req.write_xmp;
    let flagged: std::collections::HashSet<String> = req.flagged_ids.iter().cloned().collect();
    let notes = req.notes.clone();
    let result = tokio::task::spawn_blocking(move || -> std::result::Result<ExportResult, String> {
        std::fs::create_dir_all(&target).map_err(|e| format!("create target dir: {e}"))?;
        // Seed `used` with existing entries so we don't clobber prior contents.
        let mut used: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
        if let Ok(rd) = std::fs::read_dir(&target) {
            for entry in rd.flatten() {
                used.insert(entry.path());
            }
        }
        let canonical_root = std::fs::canonicalize(&run_root).unwrap_or(run_root);
        let mut exported = 0usize;
        let mut xmp_written = 0usize;
        let mut xmp_scored = 0usize;
        let mut failed: Vec<ApplyFailure> = Vec::new();
        for (id, src) in &resolved {
            // Same safety check as apply: refuse symlinks that resolve
            // outside the run's source root. Without this an attacker who
            // controls the source dir could exfiltrate `/etc/shadow` into
            // the user's chosen target via a planted symlink.
            let canon = match std::fs::canonicalize(src) {
                Ok(c) => c,
                Err(e) => {
                    failed.push(ApplyFailure {
                        photo_id: id.clone(),
                        path: src.clone(),
                        error: format!("canonicalize: {e}"),
                    });
                    continue;
                }
            };
            if !canon.starts_with(&canonical_root) {
                failed.push(ApplyFailure {
                    photo_id: id.clone(),
                    path: src.clone(),
                    error: format!(
                        "refusing: resolves to {} which is outside run root {}",
                        canon.display(),
                        canonical_root.display()
                    ),
                });
                continue;
            }
            let name = src
                .file_name()
                .unwrap_or_else(|| std::ffi::OsStr::new("photo"));
            let dest = unique_dest(&target, name, &mut used);
            match photo_pick_core::output::place_file(src, &dest, mode) {
                Ok(()) => {
                    exported += 1;
                    if write_xmp {
                        let scored = score_stars.get(id).copied();
                        let rating = if flagged.contains(id) { 5 } else { scored.unwrap_or(4) };
                        let note = notes.get(id).map(String::as_str);
                        let sidecar = dest.with_extension("xmp");
                        match std::fs::write(&sidecar, xmp_sidecar(rating, note)) {
                            Ok(()) => {
                                xmp_written += 1;
                                if scored.is_some() && !flagged.contains(id) {
                                    xmp_scored += 1;
                                }
                            }
                            Err(e) => {
                                // Sidecar failure shouldn't fail the export of
                                // the image itself — record and continue.
                                failed.push(ApplyFailure {
                                    photo_id: id.clone(),
                                    path: sidecar,
                                    error: format!("xmp sidecar: {e}"),
                                });
                            }
                        }
                    }
                }
                Err(e) => failed.push(ApplyFailure {
                    photo_id: id.clone(),
                    path: dest,
                    error: e.to_string(),
                }),
            }
        }
        Ok(ExportResult {
            requested: resolved.len(),
            exported,
            failed,
            target_dir: target,
            xmp_written,
            xmp_scored,
        })
    })
    .await;

    match result {
        Ok(Ok(r)) => Json(serde_json::to_value(r).unwrap()).into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, e).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("export task: {e}")).into_response(),
    }
}

/// Serve the on-disk HTML report a completed run wrote. We avoid generic
/// `ServeDir` because reports live in user-chosen output directories — this
/// reads only the registered run's `html_report` path.
pub async fn get_run_html(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    let path = {
        let guard = state.runs.lock().await;
        guard.get(&id).and_then(|r| r.html_report.clone())
    };
    match path {
        Some(p) if p.exists() => match tokio::fs::read_to_string(&p).await {
            Ok(body) => Html(body).into_response(),
            Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("read failed: {e}")).into_response(),
        },
        _ => (StatusCode::NOT_FOUND, "no html report for this run").into_response(),
    }
}

/// Stream the on-disk `report.json` (the full structured artifact the
/// pipeline writes alongside `report.html`). Lets the UI offer a "download
/// JSON" button without re-deriving the file from the in-memory record —
/// the on-disk version is the canonical source.
pub async fn get_run_report_json(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    let path = {
        let guard = state.runs.lock().await;
        guard.get(&id).map(|r| r.output.join("report.json"))
    };
    let Some(p) = path else {
        return (StatusCode::NOT_FOUND, "run not found").into_response();
    };
    match tokio::fs::read(&p).await {
        Ok(bytes) => {
            let filename = format!("photo-pick-{id}.report.json");
            (
                [
                    (axum::http::header::CONTENT_TYPE, "application/json".to_string()),
                    (
                        axum::http::header::CONTENT_DISPOSITION,
                        format!("attachment; filename=\"{filename}\""),
                    ),
                ],
                bytes,
            )
                .into_response()
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            (StatusCode::NOT_FOUND, "report.json not present on disk").into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("read failed: {e}"),
        )
            .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::unique_dest;
    use std::collections::HashSet;
    use std::ffi::OsStr;
    use std::path::{Path, PathBuf};

    // Regression for the v0.4.1 Windows bug: allowed_roots() kept drive roots
    // in verbatim form (`\\?\C:\`) while browse compared stripped paths, so
    // `C:\` never matched and every browse got a 403. Both sides must
    // canonicalize identically.
    #[test]
    fn allowed_roots_match_stripped_canonical_paths() {
        let home = match dirs::home_dir().and_then(|h| std::fs::canonicalize(h).ok()) {
            Some(h) => h,
            None => return, // no home dir in this environment; nothing to check
        };
        let stripped = super::strip_verbatim_prefix(home);
        assert!(
            super::path_under(&stripped, &super::allowed_roots()),
            "stripped canonical home {} must fall under the default browse roots",
            stripped.display()
        );
    }

    #[cfg(windows)]
    #[test]
    fn strip_verbatim_prefix_forms() {
        assert_eq!(
            super::strip_verbatim_prefix(PathBuf::from(r"\\?\C:\Users")),
            PathBuf::from(r"C:\Users")
        );
        assert_eq!(
            super::strip_verbatim_prefix(PathBuf::from(r"\\?\UNC\srv\share")),
            PathBuf::from(r"\\srv\share")
        );
    }

    #[test]
    fn unique_dest_disambiguates_collisions() {
        let dir = Path::new("/out");
        let mut used: HashSet<PathBuf> = HashSet::new();
        assert_eq!(
            unique_dest(dir, OsStr::new("a.jpg"), &mut used),
            PathBuf::from("/out/a.jpg")
        );
        assert_eq!(
            unique_dest(dir, OsStr::new("a.jpg"), &mut used),
            PathBuf::from("/out/a (2).jpg")
        );
        assert_eq!(
            unique_dest(dir, OsStr::new("a.jpg"), &mut used),
            PathBuf::from("/out/a (3).jpg")
        );
        // Distinct names don't collide.
        assert_eq!(
            unique_dest(dir, OsStr::new("b.jpg"), &mut used),
            PathBuf::from("/out/b.jpg")
        );
        // Extension-less names disambiguate too.
        assert_eq!(
            unique_dest(dir, OsStr::new("README"), &mut used),
            PathBuf::from("/out/README")
        );
        assert_eq!(
            unique_dest(dir, OsStr::new("README"), &mut used),
            PathBuf::from("/out/README (2)")
        );
    }

    #[test]
    fn unique_dest_respects_preexisting_seed() {
        let dir = Path::new("/out");
        let mut used: HashSet<PathBuf> = HashSet::new();
        // Seed as if /out/a.jpg already exists on disk.
        used.insert(PathBuf::from("/out/a.jpg"));
        assert_eq!(
            unique_dest(dir, OsStr::new("a.jpg"), &mut used),
            PathBuf::from("/out/a (2).jpg")
        );
    }
}

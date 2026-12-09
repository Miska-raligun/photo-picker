//! Review endpoints: the user's keep/drop decisions (stored by content, see
//! [`crate::decisions`]), how well a run's picks match them, and weights
//! learned from them.

use crate::decisions::{
    decision_key, fit_all, load_learned, save_learned, store_path, learned_path, DecisionStore,
    LearnedWeights, Sample, Verdict,
};
use crate::state::{AppState, RunRecord};
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use photo_pick_core::ingest::PhotoId;
use photo_pick_core::scoring::{CompositionPick, FinalScore, ScoreProfile, ScoringWeights};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use uuid::Uuid;

fn index_path(state: &AppState) -> Result<PathBuf, Response> {
    state
        .runs_index_path
        .as_deref()
        .cloned()
        .ok_or_else(|| (StatusCode::SERVICE_UNAVAILABLE, "no data directory for decisions").into_response())
}

fn internal(e: impl std::fmt::Display) -> Response {
    (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response()
}

/// Photo id → decision key for every photo of the run.
async fn run_keys(state: &AppState, run_id: &str) -> Result<HashMap<PhotoId, String>, Response> {
    state.ensure_rehydrated(run_id).await;
    let guard = state.runs.lock().await;
    let rec = guard.get(run_id).ok_or_else(|| (StatusCode::NOT_FOUND, "run not found").into_response())?;
    Ok(rec.photos.iter().map(|(id, p)| (*id, decision_key(p))).collect())
}

async fn load_decisions(
    state: &AppState,
    keys: &HashMap<PhotoId, String>,
) -> Result<HashMap<PhotoId, Verdict>, Response> {
    let db = store_path(&index_path(state)?);
    let wanted: Vec<String> = keys.values().cloned().collect();
    let found = tokio::task::spawn_blocking(move || DecisionStore::open(&db)?.get(&wanted))
        .await
        .map_err(internal)?
        .map_err(internal)?;
    Ok(keys
        .iter()
        .filter_map(|(id, k)| found.get(k).map(|v| (*id, *v)))
        .collect())
}

#[derive(Serialize)]
pub struct DecisionsResponse {
    decisions: HashMap<String, Verdict>,
}

fn to_response(d: &HashMap<PhotoId, Verdict>) -> Json<DecisionsResponse> {
    Json(DecisionsResponse {
        decisions: d.iter().map(|(id, v)| (id.0.to_string(), *v)).collect(),
    })
}

/// `GET /api/runs/:id/decisions` — `{decisions: {photo_id: "keep"|"drop"}}`.
pub async fn get_decisions(State(state): State<AppState>, Path(run_id): Path<String>) -> Response {
    let keys = match run_keys(&state, &run_id).await {
        Ok(k) => k,
        Err(r) => return r,
    };
    match load_decisions(&state, &keys).await {
        Ok(d) => to_response(&d).into_response(),
        Err(r) => r,
    }
}

#[derive(Deserialize)]
pub struct DecisionsUpdate {
    /// photo id → new verdict; `null` clears it (back to the algorithm's).
    set: HashMap<String, Option<Verdict>>,
}

/// Score snapshots of every contest of `cp` (its composition contest and
/// each multi-frame burst), for learning from the decisions about them.
fn contest_samples(run_id: &str, rec: &RunRecord, cp: &CompositionPick) -> Vec<Sample> {
    let mut out = Vec::new();
    let mut push = |contest: String, profile: ScoreProfile, members: Vec<(PhotoId, FinalScore, bool)>| {
        if members.len() < 2 {
            return;
        }
        for (pid, fs, kept) in members {
            let Some(p) = rec.photos.get(&pid) else { continue };
            out.push(Sample {
                run_id: run_id.to_string(),
                contest: contest.clone(),
                profile,
                scene: fs.scene,
                key: decision_key(p),
                components: [fs.tech, fs.aesthetic, fs.composition, fs.face_bonus],
                algo_keep: kept,
            });
        }
    };
    let comp: Vec<_> = cp
        .kept
        .iter()
        .map(|(id, fs)| (*id, *fs, true))
        .chain(cp.rejected.iter().map(|(id, fs)| (*id, *fs, false)))
        .collect();
    push(format!("c:{}", cp.group.id.0), ScoreProfile::Composition, comp);
    for b in &cp.bursts {
        let members = b
            .ranked
            .iter()
            .enumerate()
            .map(|(i, (id, fs))| (*id, *fs, i < b.kept))
            .collect();
        push(format!("b:{}", b.burst_id.0), ScoreProfile::Burst, members);
    }
    out
}

/// `PUT /api/runs/:id/decisions` — body `{set: {photo_id: "keep"|"drop"|null}}`.
/// Returns the run's full decision map afterwards.
pub async fn put_decisions(
    State(state): State<AppState>,
    Path(run_id): Path<String>,
    Json(req): Json<DecisionsUpdate>,
) -> Response {
    let db = match index_path(&state) {
        Ok(p) => store_path(&p),
        Err(r) => return r,
    };
    state.ensure_rehydrated(&run_id).await;
    let (changes, samples, keys) = {
        let guard = state.runs.lock().await;
        let Some(rec) = guard.get(&run_id) else {
            return (StatusCode::NOT_FOUND, "run not found").into_response();
        };
        let mut changes = Vec::with_capacity(req.set.len());
        let mut touched: HashSet<PhotoId> = HashSet::new();
        for (id_str, v) in &req.set {
            let Ok(uuid) = Uuid::parse_str(id_str) else {
                return (StatusCode::BAD_REQUEST, format!("bad photo id: {id_str}")).into_response();
            };
            let pid = PhotoId(uuid);
            let Some(p) = rec.photos.get(&pid) else {
                return (StatusCode::BAD_REQUEST, format!("photo {id_str} not in run")).into_response();
            };
            changes.push((decision_key(p), *v));
            if v.is_some() {
                touched.insert(pid);
            }
        }
        let samples: Vec<Sample> = rec
            .composition_picks
            .iter()
            .filter(|cp| cp.all_photo_ids().any(|id| touched.contains(&id)))
            .flat_map(|cp| contest_samples(&run_id, rec, cp))
            .collect();
        let keys: HashMap<PhotoId, String> =
            rec.photos.iter().map(|(id, p)| (*id, decision_key(p))).collect();
        (changes, samples, keys)
    };
    let res = tokio::task::spawn_blocking(move || {
        let mut store = DecisionStore::open(&db)?;
        store.apply(&changes, &samples)
    })
    .await;
    match res {
        Ok(Ok(())) => {}
        Ok(Err(e)) => return internal(e),
        Err(e) => return internal(e),
    }
    match load_decisions(&state, &keys).await {
        Ok(d) => to_response(&d).into_response(),
        Err(r) => r,
    }
}

/// How the run's picks compare with the user's decisions.
#[derive(Debug, Default, Serialize, PartialEq)]
pub struct RunEval {
    /// Groups with at least two photos (the ones with a choice to make).
    pub groups: usize,
    /// Of those, groups where every photo has a decision.
    pub reviewed: usize,
    /// Photos with a decision, and how many of them overturn the algorithm.
    pub decided: usize,
    pub changed: usize,
    /// Reviewed groups where the user kept something: share where the
    /// algorithm's top pick is among the kept.
    pub top1_agreement: Option<f32>,
    /// Over reviewed groups: kept-by-both / kept-by-algorithm, and
    /// kept-by-both / kept-by-user.
    pub precision: Option<f32>,
    pub recall: Option<f32>,
}

pub fn evaluate(picks: &[CompositionPick], decisions: &HashMap<PhotoId, Verdict>) -> RunEval {
    let mut e = RunEval::default();
    let (mut top_hits, mut top_n) = (0usize, 0usize);
    let (mut both, mut algo_n, mut user_n) = (0usize, 0usize, 0usize);
    for cp in picks {
        let algo_keep: HashSet<PhotoId> = cp.kept.iter().map(|(id, _)| *id).collect();
        let members: Vec<PhotoId> = cp.all_photo_ids().collect();
        for id in &members {
            if let Some(v) = decisions.get(id) {
                e.decided += 1;
                if (*v == Verdict::Keep) != algo_keep.contains(id) {
                    e.changed += 1;
                }
            }
        }
        if members.len() < 2 {
            continue;
        }
        e.groups += 1;
        if !members.iter().all(|id| decisions.contains_key(id)) {
            continue;
        }
        e.reviewed += 1;
        let user_keep: HashSet<PhotoId> =
            members.iter().filter(|id| decisions[*id] == Verdict::Keep).copied().collect();
        if let (Some((top, _)), false) = (cp.kept.first(), user_keep.is_empty()) {
            top_n += 1;
            if user_keep.contains(top) {
                top_hits += 1;
            }
        }
        both += algo_keep.intersection(&user_keep).count();
        algo_n += algo_keep.len();
        user_n += user_keep.len();
    }
    let ratio = |a: usize, b: usize| (b > 0).then(|| a as f32 / b as f32);
    e.top1_agreement = ratio(top_hits, top_n);
    e.precision = ratio(both, algo_n);
    e.recall = ratio(both, user_n);
    e
}

/// `GET /api/runs/:id/eval`
pub async fn run_eval(State(state): State<AppState>, Path(run_id): Path<String>) -> Response {
    let keys = match run_keys(&state, &run_id).await {
        Ok(k) => k,
        Err(r) => return r,
    };
    let decisions = match load_decisions(&state, &keys).await {
        Ok(d) => d,
        Err(r) => return r,
    };
    let guard = state.runs.lock().await;
    let Some(rec) = guard.get(&run_id) else {
        return (StatusCode::NOT_FOUND, "run not found").into_response();
    };
    Json(evaluate(&rec.composition_picks, &decisions)).into_response()
}

#[derive(Serialize)]
pub struct LearningResponse {
    /// Built-in weights, for comparison.
    defaults: ScoringWeights,
    /// The saved fit, if any.
    learned: Option<LearnedWeights>,
}

/// `GET /api/learning`
pub async fn get_learning(State(state): State<AppState>) -> Response {
    let idx = match index_path(&state) {
        Ok(p) => p,
        Err(r) => return r,
    };
    Json(LearningResponse { defaults: ScoringWeights::default(), learned: load_learned(&idx) }).into_response()
}

/// `POST /api/learning/fit` — fit weights to every decision so far and save
/// them for scans that opt in.
pub async fn fit_learning(State(state): State<AppState>) -> Response {
    let idx = match index_path(&state) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let res = tokio::task::spawn_blocking(move || -> Result<LearnedWeights, String> {
        let store = DecisionStore::open(&store_path(&idx)).map_err(|e| e.to_string())?;
        let lw = fit_all(&store).map_err(|e| e.to_string())?;
        save_learned(&idx, &lw).map_err(|e| e.to_string())?;
        Ok(lw)
    })
    .await;
    match res {
        Ok(Ok(lw)) => Json(LearningResponse { defaults: ScoringWeights::default(), learned: Some(lw) }).into_response(),
        Ok(Err(e)) => internal(e),
        Err(e) => internal(e),
    }
}

/// `DELETE /api/learning` — forget the fitted weights (decisions stay).
pub async fn delete_learning(State(state): State<AppState>) -> Response {
    let idx = match index_path(&state) {
        Ok(p) => p,
        Err(r) => return r,
    };
    match std::fs::remove_file(learned_path(&idx)) {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => StatusCode::NO_CONTENT.into_response(),
        Err(e) => internal(e),
    }
}

/// Weights for a scan that asked for the learned set: the saved fit, or
/// `None` (built-ins) when there is none.
pub fn learned_scoring_weights(state: &AppState) -> Option<ScoringWeights> {
    let idx = state.runs_index_path.as_deref()?;
    load_learned(idx).map(|lw| lw.weights.sanitized())
}

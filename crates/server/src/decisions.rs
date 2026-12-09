//! The user's keep/drop decisions, stored server-side and keyed by file
//! content so they survive re-scans, parameter changes and browser switches —
//! and the score snapshots that let the scorer learn from them.
//!
//! Lives in `decisions.db` (SQLite) next to the run index. Two tables:
//! - `decisions`: one absolute verdict per photo key (`keep` / `drop`).
//! - `samples`: for each contest a decision touched (the burst survivors of
//!   a composition group, or the frames of one burst), every member's
//!   blended score components at the time. Joined with `decisions`, these
//!   are the preferences [`photo_pick_core::scoring::learn`] fits.

use photo_pick_core::ingest::PhotoRef;
use photo_pick_core::scoring::learn::{
    cross_validated_accuracy, fit, pair_accuracy, Components, Preference,
};
use photo_pick_core::scoring::{FinalWeights, Scene, ScoreProfile, SceneWeights, ScoringWeights};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Verdict {
    Keep,
    Drop,
}

impl Verdict {
    fn as_str(self) -> &'static str {
        match self {
            Verdict::Keep => "keep",
            Verdict::Drop => "drop",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "keep" => Some(Verdict::Keep),
            "drop" => Some(Verdict::Drop),
            _ => None,
        }
    }
}

/// Stable identity of a photo across runs: its content hash plus file name.
/// The name keeps byte-identical copies that the user wants to treat
/// differently (keep one, drop the other) apart.
pub fn decision_key(p: &PhotoRef) -> String {
    let mut hex = String::with_capacity(32);
    for b in p.sha256_short {
        hex.push_str(&format!("{b:02x}"));
    }
    let name = p.path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    format!("{hex}:{name}")
}

/// One member of one contest, as scored when the user decided on it.
#[derive(Debug, Clone)]
pub struct Sample {
    pub run_id: String,
    /// `c:<composition group id>` or `b:<burst id>`.
    pub contest: String,
    pub profile: ScoreProfile,
    pub scene: Scene,
    pub key: String,
    pub components: Components,
    pub algo_keep: bool,
}

pub struct DecisionStore {
    conn: Connection,
}

fn profile_str(p: ScoreProfile) -> &'static str {
    match p {
        ScoreProfile::Burst => "burst",
        ScoreProfile::Composition => "composition",
    }
}

fn scene_str(s: Scene) -> &'static str {
    match s {
        Scene::Portrait => "portrait",
        Scene::Landscape => "landscape",
        Scene::Mixed => "mixed",
    }
}

fn parse_scene(s: &str) -> Option<Scene> {
    match s {
        "portrait" => Some(Scene::Portrait),
        "landscape" => Some(Scene::Landscape),
        "mixed" => Some(Scene::Mixed),
        _ => None,
    }
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

impl DecisionStore {
    pub fn open(path: &Path) -> rusqlite::Result<Self> {
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let conn = Connection::open(path)?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             CREATE TABLE IF NOT EXISTS decisions (
                 key        TEXT PRIMARY KEY,
                 verdict    TEXT NOT NULL CHECK (verdict IN ('keep', 'drop')),
                 updated_at INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS samples (
                 run_id      TEXT NOT NULL,
                 contest     TEXT NOT NULL,
                 profile     TEXT NOT NULL,
                 scene       TEXT NOT NULL,
                 key         TEXT NOT NULL,
                 tech        REAL NOT NULL,
                 aesthetic   REAL NOT NULL,
                 composition REAL NOT NULL,
                 face_bonus  REAL NOT NULL,
                 algo_keep   INTEGER NOT NULL,
                 recorded_at INTEGER NOT NULL,
                 PRIMARY KEY (run_id, contest, key)
             );",
        )?;
        Ok(Self { conn })
    }

    /// Verdicts for the given keys (missing keys have none).
    pub fn get(&self, keys: &[String]) -> rusqlite::Result<HashMap<String, Verdict>> {
        let mut st = self.conn.prepare_cached("SELECT verdict FROM decisions WHERE key = ?1")?;
        let mut out = HashMap::new();
        for k in keys {
            let v: Option<String> = st.query_row([k], |r| r.get(0)).optional()?;
            if let Some(v) = v.as_deref().and_then(Verdict::parse) {
                out.insert(k.clone(), v);
            }
        }
        Ok(out)
    }

    /// Set (`Some`) or clear (`None`) verdicts, and record the contests'
    /// score snapshots, in one transaction.
    pub fn apply(
        &mut self,
        changes: &[(String, Option<Verdict>)],
        samples: &[Sample],
    ) -> rusqlite::Result<()> {
        let tx = self.conn.transaction()?;
        let now = now_ms();
        {
            let mut set = tx.prepare_cached(
                "INSERT INTO decisions (key, verdict, updated_at) VALUES (?1, ?2, ?3)
                 ON CONFLICT(key) DO UPDATE SET verdict = excluded.verdict,
                                                updated_at = excluded.updated_at",
            )?;
            let mut del = tx.prepare_cached("DELETE FROM decisions WHERE key = ?1")?;
            for (key, v) in changes {
                match v {
                    Some(v) => {
                        set.execute(params![key, v.as_str(), now])?;
                    }
                    None => {
                        del.execute([key])?;
                    }
                }
            }
            let mut put = tx.prepare_cached(
                "INSERT OR REPLACE INTO samples
                     (run_id, contest, profile, scene, key, tech, aesthetic,
                      composition, face_bonus, algo_keep, recorded_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            )?;
            for s in samples {
                let c = s.components;
                put.execute(params![
                    s.run_id,
                    s.contest,
                    profile_str(s.profile),
                    scene_str(s.scene),
                    s.key,
                    c[0],
                    c[1],
                    c[2],
                    c[3],
                    s.algo_keep as i64,
                    now
                ])?;
            }
        }
        tx.commit()
    }

    /// Every decided pair, per profile and scene. A contest seen in several
    /// runs (re-scans of one folder) counts once, from its latest snapshot;
    /// pairs only form between photos of the same scene.
    pub fn preferences(&self) -> rusqlite::Result<HashMap<(ScoreProfile, Scene), Vec<Preference>>> {
        let mut st = self.conn.prepare(
            "SELECT s.run_id, s.contest, s.profile, s.scene, s.key,
                    s.tech, s.aesthetic, s.composition, s.face_bonus,
                    d.verdict, s.recorded_at
             FROM samples s JOIN decisions d ON d.key = s.key",
        )?;
        // (key, scene, components, verdict, recorded_at)
        type Row = (String, Scene, Components, Verdict, i64);
        let mut by_contest: HashMap<(String, String), (ScoreProfile, Vec<Row>)> = HashMap::new();
        let rows = st.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                [r.get::<_, f64>(5)? as f32, r.get::<_, f64>(6)? as f32, r.get::<_, f64>(7)? as f32, r.get::<_, f64>(8)? as f32],
                r.get::<_, String>(9)?,
                r.get::<_, i64>(10)?,
            ))
        })?;
        for row in rows {
            let (run, contest, profile, scene, key, comps, verdict, at) = row?;
            let profile = if profile == "burst" { ScoreProfile::Burst } else { ScoreProfile::Composition };
            let (Some(scene), Some(verdict)) = (parse_scene(&scene), Verdict::parse(&verdict)) else {
                continue;
            };
            by_contest
                .entry((run, contest))
                .or_insert_with(|| (profile, Vec::new()))
                .1
                .push((key, scene, comps, verdict, at));
        }
        // Collapse re-scans: the same set of members → one contest.
        let mut latest: HashMap<u64, (i64, ScoreProfile, Vec<Row>)> = HashMap::new();
        for (_, (profile, rows)) in by_contest {
            let members: BTreeSet<&str> = rows.iter().map(|r| r.0.as_str()).collect();
            let mut h = std::collections::hash_map::DefaultHasher::new();
            profile_str(profile).hash(&mut h);
            members.hash(&mut h);
            let sig = h.finish();
            let at = rows.iter().map(|r| r.4).max().unwrap_or(0);
            match latest.get(&sig) {
                Some((cur, _, _)) if *cur >= at => {}
                _ => {
                    latest.insert(sig, (at, profile, rows));
                }
            }
        }
        let mut out: HashMap<(ScoreProfile, Scene), Vec<Preference>> = HashMap::new();
        for (sig, (_, profile, rows)) in latest {
            for a in rows.iter().filter(|r| r.3 == Verdict::Keep) {
                for b in rows.iter().filter(|r| r.3 == Verdict::Drop && r.1 == a.1) {
                    out.entry((profile, a.1)).or_default().push(Preference {
                        contest: sig,
                        better: a.2,
                        worse: b.2,
                    });
                }
            }
        }
        Ok(out)
    }

    pub fn decision_count(&self) -> rusqlite::Result<usize> {
        self.conn.query_row("SELECT COUNT(*) FROM decisions", [], |r| r.get::<_, i64>(0)).map(|n| n as usize)
    }
}

/// How well one (profile, scene) weight set orders the user's decisions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FitStat {
    pub profile: ScoreProfile,
    pub scene: Scene,
    pub pairs: usize,
    pub default_weights: FinalWeights,
    pub learned_weights: FinalWeights,
    /// Share of pairs the built-in weights order the user's way.
    pub default_accuracy: Option<f32>,
    /// Same for the learned weights, on contests held out of their fit.
    pub cv_accuracy: Option<f32>,
}

/// Weights fitted to the user's decisions, saved for scans to opt into.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearnedWeights {
    pub weights: ScoringWeights,
    pub fitted_at: i64,
    pub decisions: usize,
    pub stats: Vec<FitStat>,
}

fn scene_weights_mut(w: &mut SceneWeights, s: Scene) -> &mut FinalWeights {
    match s {
        Scene::Portrait => &mut w.portrait,
        Scene::Landscape => &mut w.landscape,
        Scene::Mixed => &mut w.mixed,
    }
}

/// Fit every (profile, scene) weight set that has enough decided pairs;
/// the rest keep their built-in values.
pub fn fit_all(store: &DecisionStore) -> rusqlite::Result<LearnedWeights> {
    let prefs = store.preferences()?;
    let defaults = ScoringWeights::default();
    let mut weights = defaults;
    let mut stats = Vec::new();
    for profile in [ScoreProfile::Burst, ScoreProfile::Composition] {
        for scene in [Scene::Portrait, Scene::Mixed, Scene::Landscape] {
            let prior = defaults.profile(profile).for_scene(scene);
            let p = prefs.get(&(profile, scene)).map(Vec::as_slice).unwrap_or(&[]);
            let learned = fit(p, prior);
            let target = match profile {
                ScoreProfile::Burst => &mut weights.burst,
                ScoreProfile::Composition => &mut weights.composition,
            };
            *scene_weights_mut(target, scene) = learned;
            stats.push(FitStat {
                profile,
                scene,
                pairs: p.len(),
                default_weights: prior,
                learned_weights: learned,
                default_accuracy: pair_accuracy(p, &prior),
                cv_accuracy: if p.len() >= photo_pick_core::scoring::learn::MIN_PREFERENCES {
                    cross_validated_accuracy(p, prior, 5)
                } else {
                    None
                },
            });
        }
    }
    Ok(LearnedWeights { weights: weights.sanitized(), fitted_at: now_ms(), decisions: store.decision_count()?, stats })
}

/// `decisions.db` and `learned_weights.json` live next to the run index.
pub fn store_path(runs_index: &Path) -> PathBuf {
    runs_index.with_file_name("decisions.db")
}

pub fn learned_path(runs_index: &Path) -> PathBuf {
    runs_index.with_file_name("learned_weights.json")
}

pub fn load_learned(runs_index: &Path) -> Option<LearnedWeights> {
    let bytes = std::fs::read(learned_path(runs_index)).ok()?;
    serde_json::from_slice(&bytes).ok()
}

pub fn save_learned(runs_index: &Path, lw: &LearnedWeights) -> std::io::Result<()> {
    let path = learned_path(runs_index);
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(lw).map_err(std::io::Error::other)?)?;
    std::fs::rename(tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(contest: &str, key: &str, comps: Components) -> Sample {
        Sample {
            run_id: "r1".into(),
            contest: contest.into(),
            profile: ScoreProfile::Burst,
            scene: Scene::Landscape,
            key: key.into(),
            components: comps,
            algo_keep: false,
        }
    }

    #[test]
    fn decisions_roundtrip_and_clear() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = DecisionStore::open(&dir.path().join("d.db")).unwrap();
        s.apply(&[("a".into(), Some(Verdict::Keep)), ("b".into(), Some(Verdict::Drop))], &[]).unwrap();
        let got = s.get(&["a".into(), "b".into(), "c".into()]).unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got["a"], Verdict::Keep);
        s.apply(&[("a".into(), None), ("b".into(), Some(Verdict::Keep))], &[]).unwrap();
        let got = s.get(&["a".into(), "b".into()]).unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got["b"], Verdict::Keep);
    }

    #[test]
    fn preferences_pair_kept_over_dropped_and_collapse_rescans() {
        let dir = tempfile::tempdir().unwrap();
        let mut s = DecisionStore::open(&dir.path().join("d.db")).unwrap();
        let samples = vec![
            sample("b:1", "k1", [0.9, 0.5, 0.5, 0.0]),
            sample("b:1", "d1", [0.6, 0.5, 0.5, 0.0]),
            sample("b:1", "d2", [0.5, 0.5, 0.5, 0.0]),
            sample("b:1", "u1", [0.5, 0.5, 0.5, 0.0]), // undecided
        ];
        let mut rescan = samples.clone();
        for r in rescan.iter_mut() {
            r.run_id = "r2".into();
            r.contest = "b:9".into();
        }
        s.apply(
            &[
                ("k1".into(), Some(Verdict::Keep)),
                ("d1".into(), Some(Verdict::Drop)),
                ("d2".into(), Some(Verdict::Drop)),
            ],
            &[samples, rescan].concat(),
        )
        .unwrap();
        let prefs = s.preferences().unwrap();
        let p = &prefs[&(ScoreProfile::Burst, Scene::Landscape)];
        assert_eq!(p.len(), 2, "1 kept × 2 dropped, once despite the re-scan");
        assert!(p.iter().all(|x| x.better[0] == 0.9));
        let lw = fit_all(&s).unwrap();
        assert_eq!(lw.decisions, 3);
        assert_eq!(lw.stats.len(), 6);
    }
}

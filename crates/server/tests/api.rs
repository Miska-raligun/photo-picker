//! Handler integration tests. These exercise the HTTP surface against a real
//! router + `AppState` with `tower::ServiceExt::oneshot` — no TCP, no ONNX.
//! Everything here must compile and pass with `--no-default-features` so the
//! suite runs in environments without the onnxruntime static lib.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use photo_pick_core::ingest::{ImageFormat, PhotoId, PhotoRef};
use photo_pick_server::state::{RunRecord, RunStatus};
use photo_pick_server::{router, AppState};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use tower::ServiceExt;

/// AppState whose runs.json path points into a tempdir so tests never write
/// into the developer's real XDG data dir.
fn test_state(tmp: &Path) -> AppState {
    let mut state = AppState::new();
    state.runs_index_path = Some(std::sync::Arc::new(tmp.join("runs.json")));
    state
}

fn photo_ref(path: PathBuf) -> (PhotoId, PhotoRef) {
    let id = PhotoId::new();
    (
        id,
        PhotoRef {
            id,
            sha256_short: photo_pick_core::ingest::hash_prefix(&path).unwrap_or_default(),
            path,
            format: ImageFormat::Jpeg,
            captured_at: None,
            file_size: 3,

            burst_id: None,
            drive_mode: None,
            iso: None,
            exposure_bias_ev: None,
        },
    )
}

/// Insert a completed in-place run over `root` with the given photos.
async fn insert_run(state: &AppState, root: PathBuf, output: PathBuf, photos: Vec<(PhotoId, PhotoRef)>) -> String {
    let run_id = uuid::Uuid::new_v4().to_string();
    let rec = RunRecord {
        id: run_id.clone(),
        root,
        output,
        in_place: true,
        status: RunStatus::Completed,
        report: None,
        html_report: None,
        composition_picks: vec![],
        photos: photos.into_iter().collect::<HashMap<_, _>>(),
        explanations: HashMap::new(),
    };
    state.runs.lock().await.insert(run_id.clone(), rec);
    run_id
}

async fn post_json(app: &axum::Router, uri: &str, body: serde_json::Value) -> (StatusCode, serde_json::Value) {
    let resp = app
        .clone()
        .oneshot(
            Request::post(uri)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    let json = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
    (status, json)
}

/// PHOTO_PICK_BROWSE_ROOTS is process-global and Rust runs tests
/// concurrently, so every test that sets it holds this lock for its duration.
static ROOTS_ENV: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tokio::test]
async fn browse_and_reveal_respect_roots_allowlist() {
    let _env = ROOTS_ENV.lock().await;
    let allowed = tempfile::tempdir().unwrap();
    let denied = tempfile::tempdir().unwrap();
    std::env::set_var("PHOTO_PICK_BROWSE_ROOTS", allowed.path());

    let tmp = tempfile::tempdir().unwrap();
    let app = router(test_state(tmp.path()));

    // Inside the allowlist → 200.
    let uri = format!("/api/browse?path={}", allowed.path().display());
    let resp = app.clone().oneshot(Request::get(&uri).body(Body::empty()).unwrap()).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // Outside → 403.
    let uri = format!("/api/browse?path={}", denied.path().display());
    let resp = app.clone().oneshot(Request::get(&uri).body(Body::empty()).unwrap()).await.unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);

    // /api/reveal is gated by the same allowlist. An outside path must be
    // rejected BEFORE any file-manager process is spawned.
    let secret = denied.path().join("secret.txt");
    std::fs::write(&secret, b"x").unwrap();
    let uri = format!("/api/reveal?path={}", secret.display());
    let resp = app.clone().oneshot(Request::get(&uri).body(Body::empty()).unwrap()).await.unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);

    std::env::remove_var("PHOTO_PICK_BROWSE_ROOTS");
}

#[tokio::test]
async fn apply_dry_run_previews_without_deleting() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("shoot");
    let output = tmp.path().join("out");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&output).unwrap();

    let a = root.join("a.jpg");
    let b = root.join("b.jpg");
    std::fs::write(&a, b"aaa").unwrap();
    std::fs::write(&b, b"bbb").unwrap();
    let (ida, pa) = photo_ref(a.clone());
    let (idb, pb) = photo_ref(b.clone());

    let state = test_state(tmp.path());
    let run_id = insert_run(&state, root, output.clone(), vec![(ida, pa), (idb, pb)]).await;
    let app = router(state);

    let (status, json) = post_json(
        &app,
        &format!("/api/runs/{run_id}/apply"),
        serde_json::json!({
            "delete_ids": [ida.to_string(), idb.to_string()],
            "use_trash": false,
            "dry_run": true,
        }),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["dry_run"], true);
    assert_eq!(json["deleted"], 0);
    assert_eq!(json["would_delete"].as_array().unwrap().len(), 2);
    assert!(json["manifest_path"].is_null(), "dry runs must not write a manifest");
    assert!(a.exists() && b.exists(), "dry run must not touch files");
    let manifests: Vec<_> = std::fs::read_dir(&output)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with("deleted-"))
        .collect();
    assert!(manifests.is_empty());
}

#[cfg(unix)]
#[tokio::test]
async fn apply_refuses_symlink_escape_and_writes_manifest_for_the_rest() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("shoot");
    let output = tmp.path().join("out");
    let outside = tmp.path().join("elsewhere");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&output).unwrap();
    std::fs::create_dir_all(&outside).unwrap();

    // One honest file inside the run root and one symlink whose target
    // escapes it (the attacker-planted-link scenario).
    let honest = root.join("honest.jpg");
    std::fs::write(&honest, b"jpg").unwrap();
    let target = outside.join("victim.jpg");
    std::fs::write(&target, b"do-not-delete").unwrap();
    let link = root.join("trap.jpg");
    std::os::unix::fs::symlink(&target, &link).unwrap();

    let (id_honest, p_honest) = photo_ref(honest.clone());
    let (id_trap, p_trap) = photo_ref(link.clone());

    let state = test_state(tmp.path());
    let run_id = insert_run(&state, root, output.clone(), vec![(id_honest, p_honest), (id_trap, p_trap)]).await;
    let app = router(state);

    let (status, json) = post_json(
        &app,
        &format!("/api/runs/{run_id}/apply"),
        serde_json::json!({
            "delete_ids": [id_honest.to_string(), id_trap.to_string()],
            "use_trash": false,
            "dry_run": false,
        }),
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["deleted"], 1);
    assert!(!honest.exists(), "the honest file should be deleted");
    assert!(target.exists(), "the symlink target outside the root must survive");
    let failed = json["failed"].as_array().unwrap();
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0]["photo_id"], id_trap.to_string());

    // deleted_ids drives the UI's selective override cleanup.
    let deleted_ids = json["deleted_ids"].as_array().unwrap();
    assert_eq!(deleted_ids.len(), 1);
    assert_eq!(deleted_ids[0], id_honest.to_string());

    // The audit manifest exists and lists exactly the deleted photo.
    let manifest_path = PathBuf::from(json["manifest_path"].as_str().expect("manifest written"));
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
    assert_eq!(manifest["mode"], "delete");
    let items = manifest["items"].as_array().unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["photo_id"], id_honest.to_string());
}

#[tokio::test]
async fn cancel_reports_unknown_and_not_running() {
    let tmp = tempfile::tempdir().unwrap();
    let state = test_state(tmp.path());
    let run_id = insert_run(&state, tmp.path().to_path_buf(), tmp.path().to_path_buf(), vec![]).await;
    let app = router(state);

    // Unknown id → 404.
    let (status, _) = post_json(&app, "/api/runs/does-not-exist/cancel", serde_json::json!({})).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // Known but terminal (no live cancel flag) → 409.
    let (status, _) = post_json(&app, &format!("/api/runs/{run_id}/cancel"), serde_json::json!({})).await;
    assert_eq!(status, StatusCode::CONFLICT);
}

#[tokio::test]
async fn token_gate_locks_api_but_not_static_or_health() {
    let tmp = tempfile::tempdir().unwrap();
    let mut state = test_state(tmp.path());
    state.api_token = Some(std::sync::Arc::from("s3cret"));
    let app = router(state);

    // API without a token → 401.
    let resp = app.clone().oneshot(Request::get("/api/runs").body(Body::empty()).unwrap()).await.unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    // Wrong token → 401.
    let resp = app.clone().oneshot(
        Request::get("/api/runs").header("authorization", "Bearer nope").body(Body::empty()).unwrap(),
    ).await.unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    // Bearer header → 200.
    let resp = app.clone().oneshot(
        Request::get("/api/runs").header("authorization", "Bearer s3cret").body(Body::empty()).unwrap(),
    ).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    // Cookie (what <img> thumbs / EventSource rely on) → 200.
    let resp = app.clone().oneshot(
        Request::get("/api/runs").header("cookie", "other=1; photo_pick_token=s3cret").body(Body::empty()).unwrap(),
    ).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    // Query param → 200.
    let resp = app.clone().oneshot(Request::get("/api/runs?token=s3cret").body(Body::empty()).unwrap()).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    // Static shell loads without a token (user needs the UI to enter it)…
    let resp = app.clone().oneshot(Request::get("/").body(Body::empty()).unwrap()).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    // …and so does the health probe.
    let resp = app.clone().oneshot(Request::get("/api/health").body(Body::empty()).unwrap()).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn export_writes_xmp_sidecars_with_rating_and_note() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("shoot");
    let target = tmp.path().join("exported");
    std::fs::create_dir_all(&root).unwrap();

    let keeper = root.join("keeper.jpg");
    let fav = root.join("fav.jpg");
    std::fs::write(&keeper, b"k").unwrap();
    std::fs::write(&fav, b"f").unwrap();
    let (id_keep, p_keep) = photo_ref(keeper);
    let (id_fav, p_fav) = photo_ref(fav);

    let state = test_state(tmp.path());
    let run_id = insert_run(&state, root, tmp.path().join("out"), vec![(id_keep, p_keep), (id_fav, p_fav)]).await;
    let app = router(state);

    let (status, json) = post_json(
        &app,
        &format!("/api/runs/{run_id}/export"),
        serde_json::json!({
            "photo_ids": [id_keep.to_string(), id_fav.to_string()],
            "target_dir": target,
            "link_mode": "copy",
            "write_xmp": true,
            "flagged_ids": [id_fav.to_string()],
            "notes": { id_keep.to_string(): "crop tighter <later>" },
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["exported"], 2);
    assert_eq!(json["xmp_written"], 2);

    let keeper_xmp = std::fs::read_to_string(target.join("keeper.xmp")).unwrap();
    assert!(keeper_xmp.contains(r#"xmp:Rating="4""#), "plain keeper gets rating 4");
    assert!(keeper_xmp.contains("crop tighter &lt;later&gt;"), "note is XML-escaped");
    let fav_xmp = std::fs::read_to_string(target.join("fav.xmp")).unwrap();
    assert!(fav_xmp.contains(r#"xmp:Rating="5""#), "flagged photo gets rating 5");
    assert!(!fav_xmp.contains("dc:description"), "no note ⇒ no description block");
}

#[tokio::test]
async fn duplicates_groups_identical_content() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("shoot");
    std::fs::create_dir_all(&root).unwrap();
    // photo_ref gives every photo the same zeroed sha; give the third a
    // distinct hash so it must NOT join the duplicate set.
    let (ida, pa) = photo_ref(root.join("a.jpg"));
    let (idb, pb) = photo_ref(root.join("copy_of_a.jpg"));
    let (idc, mut pc) = photo_ref(root.join("unique.jpg"));
    pc.sha256_short = [9u8; 16];

    let state = test_state(tmp.path());
    let run_id = insert_run(&state, root, tmp.path().join("out"), vec![(ida, pa), (idb, pb), (idc, pc)]).await;
    let app = router(state);

    let resp = app.clone().oneshot(
        Request::get(&format!("/api/runs/{run_id}/duplicates")).body(Body::empty()).unwrap(),
    ).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(json["redundant_count"], 1);
    let groups = json["groups"].as_array().unwrap();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0]["photos"].as_array().unwrap().len(), 2);
}

#[tokio::test]
async fn similar_ranks_by_clip_cosine_from_cache() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("shoot");
    let output = tmp.path().join("out");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&output).unwrap();

    let (id_t, mut p_t) = photo_ref(root.join("target.jpg"));
    let (id_near, mut p_near) = photo_ref(root.join("near.jpg"));
    let (id_far, mut p_far) = photo_ref(root.join("far.jpg"));
    p_t.sha256_short = [1u8; 16];
    p_near.sha256_short = [2u8; 16];
    p_far.sha256_short = [3u8; 16];

    // Seed the run's feature cache with normalized embeddings.
    let cache = photo_pick_core::cache::CacheStore::open(&output.join(".cache.db")).unwrap();
    let mut feat = |id: PhotoId, embed: Vec<f32>| photo_pick_core::features::PhotoFeatures {
        clip_embed: Some(embed),
        ..photo_pick_core::features::PhotoFeatures::hashes_only(id, 0, 0)
    };
    cache.put(&[1u8; 16], &feat(id_t, vec![1.0, 0.0])).unwrap();
    let inv = 1.0 / (1.0f32 + 0.04).sqrt();
    cache.put(&[2u8; 16], &feat(id_near, vec![inv, 0.2 * inv])).unwrap();
    cache.put(&[3u8; 16], &feat(id_far, vec![0.0, 1.0])).unwrap();

    let state = test_state(tmp.path());
    let run_id = insert_run(&state, root, output, vec![(id_t, p_t), (id_near, p_near), (id_far, p_far)]).await;
    let app = router(state);

    let resp = app.clone().oneshot(
        Request::get(&format!("/api/runs/{run_id}/similar/{id_t}?k=5")).body(Body::empty()).unwrap(),
    ).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let similar = json["similar"].as_array().unwrap();
    assert_eq!(similar.len(), 2);
    assert_eq!(similar[0]["photo_id"], id_near.to_string(), "near vector ranks first");
    assert!(similar[0]["similarity"].as_f64().unwrap() > similar[1]["similarity"].as_f64().unwrap());
}

/// Travel-style run: every photo is its own composition group (all kept), so
/// the only thing separating them is the aesthetic score. With
/// `score_ratings`, sidecar stars rank against the whole run.
#[tokio::test]
async fn export_rates_by_aesthetic_score_against_the_whole_run() {
    use photo_pick_core::group::{CompositionGroup, GroupId};
    use photo_pick_core::scoring::{CompositionPick, FinalScore, Scene};

    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("trip");
    let target = tmp.path().join("exported");
    std::fs::create_dir_all(&root).unwrap();

    // Five scored singletons (best → worst) plus one photo with no score.
    let mut photos = Vec::new();
    for name in ["p0.jpg", "p1.jpg", "p2.jpg", "p3.jpg", "p4.jpg", "unscored.jpg"] {
        let path = root.join(name);
        std::fs::write(&path, name.as_bytes()).unwrap();
        photos.push(photo_ref(path));
    }
    let ids: Vec<PhotoId> = photos.iter().map(|(id, _)| *id).collect();
    let picks: Vec<CompositionPick> = [0.9_f32, 0.7, 0.5, 0.3, 0.1]
        .iter()
        .zip(&ids)
        .map(|(aes, id)| CompositionPick {
            group: CompositionGroup { id: GroupId::new(), photo_ids: vec![*id] },
            kept: vec![(
                *id,
                FinalScore {
                    scene: Scene::Mixed,
                    tech: 0.5,
                    aesthetic: *aes,
                    composition: 0.5,
                    face_bonus: 0.0,
                    value: *aes,
                    weights: None,
                    profile: Default::default(),
                    faces: 0,
                    closed_eyes: 0,
                },
            )],
            rejected: vec![],
            bursts: vec![],
        })
        .collect();

    let state = test_state(tmp.path());
    let run_id = insert_run(&state, root, tmp.path().join("out"), photos).await;
    state.runs.lock().await.get_mut(&run_id).unwrap().composition_picks = picks;
    let app = router(state);

    // Export only some of them: ranks must still come from all five.
    let export = [ids[0], ids[2], ids[4], ids[5]];
    let (status, json) = post_json(
        &app,
        &format!("/api/runs/{run_id}/export"),
        serde_json::json!({
            "photo_ids": export.iter().map(|i| i.to_string()).collect::<Vec<_>>(),
            "target_dir": target,
            "write_xmp": true,
            "score_ratings": true,
            "flagged_ids": [ids[2].to_string()],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(json["xmp_written"], 4);
    assert_eq!(json["xmp_scored"], 2, "best + worst; flagged and unscored don't count");

    let rating = |name: &str| {
        let x = std::fs::read_to_string(target.join(name)).unwrap();
        x.split("xmp:Rating=\"").nth(1).unwrap()[..1].to_string()
    };
    assert_eq!(rating("p0.xmp"), "4", "best of the run");
    assert_eq!(rating("p4.xmp"), "1", "worst of the run");
    assert_eq!(rating("p2.xmp"), "5", "user flag beats the score");
    assert_eq!(rating("unscored.xmp"), "4", "no score ⇒ old fixed rating");
}

/// Distinct procedural "photos" (different structure per `k`, so their
/// dHashes are far apart) with neutral areas in every tonal zone.
fn style_scene(k: u32) -> image::RgbImage {
    image::RgbImage::from_fn(480, 320, |x, y| {
        let band = match k % 3 {
            0 => x / 40,
            1 => y / 32,
            _ => (x / 48 + y / 48) % 4,
        };
        let v = (40 + (band * 37 + k * 11) % 180) as u8;
        if (x as i32 - 240).abs() < 30 && (y as i32 - 160).abs() < 30 {
            image::Rgb([200, 60, 40])
        } else {
            image::Rgb([v, v, v])
        }
    })
}

/// A clear grade: lifted blacks, warm highlights, cool shadows.
fn style_grade(img: &image::RgbImage) -> image::RgbImage {
    let mut o = img.clone();
    for p in o.pixels_mut() {
        let [r, g, b] = p.0.map(|c| c as f32 / 255.0);
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        let (hi, sh) = (((y - 0.5) * 2.0).clamp(0.0, 1.0), ((0.5 - y) * 2.0).clamp(0.0, 1.0));
        let f = |v: f32, d: f32| ((0.08 + 0.9 * v + d).clamp(0.0, 1.0) * 255.0) as u8;
        p.0 = [f(r, 0.06 * hi - 0.05 * sh), f(g, 0.0), f(b, -0.06 * hi + 0.05 * sh)];
    }
    o
}

/// The "restyle these" folder: three distinct photos.
fn style_targets(tmp: &Path) -> PathBuf {
    let dir = tmp.join("trip");
    std::fs::create_dir_all(&dir).unwrap();
    for k in 0..3 {
        style_scene(k).save(dir.join(format!("p{k}.jpg"))).unwrap();
    }
    dir
}

async fn post_raw(app: &axum::Router, uri: &str, body: serde_json::Value) -> axum::response::Response {
    app.clone()
        .oneshot(
            Request::post(uri)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap()
}

/// Style extraction is standalone (no scan run): references + a folder of
/// photos to restyle. An edited export of one of those photos is paired with
/// its original.
#[tokio::test]
async fn style_preset_pairs_an_edit_with_its_original() {
    let _env = ROOTS_ENV.lock().await;
    let tmp = tempfile::tempdir().unwrap();
    std::env::set_var("PHOTO_PICK_BROWSE_ROOTS", tmp.path());
    let dir = style_targets(tmp.path());
    let edited = tmp.path().join("edits/p1-edit.jpg");
    std::fs::create_dir_all(edited.parent().unwrap()).unwrap();
    style_grade(&style_scene(1)).save(&edited).unwrap();
    let app = router(test_state(tmp.path()));

    let (status, json) = post_json(
        &app,
        "/api/style/preset",
        serde_json::json!({
            "reference_paths": [edited],
            "target_dir": dir,
            "name": "Trip look",
            "strength": 1.0,
            "formats": ["lr_preset", "cube_lut"],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(json["mode"], "paired");
    assert_eq!(json["references_used"], 1);
    assert_eq!(json["references_aligned"], 1, "same framing → pixel-matched");
    assert!(json["preset"]["hsl"].as_array().is_some_and(|b| b.len() == 8), "{}", json["preset"]);
    assert_eq!(json["targets_total"], 3);
    assert_eq!(json["targets_read"], 3);
    let files = json["files"].as_array().unwrap();
    assert_eq!(files.len(), 2);
    assert_eq!(files[0]["format"], "lr_preset");
    assert_eq!(files[0]["file_name"], "Trip look.xmp");
    let xmp = files[0]["content"].as_str().unwrap();
    assert!(xmp.contains("<crs:ToneCurvePV2012Red>") && xmp.contains("Trip look"));
    assert_eq!(files[1]["format"], "cube_lut");
    assert_eq!(files[1]["file_name"], "Trip look.cube");
    assert!(files[1]["content"].as_str().unwrap().contains("LUT_3D_SIZE 33"));
    // The lifted-black grade shows up at the master curve's black point.
    assert!(json["preset"]["tone_curve"][0][1].as_u64().unwrap() >= 10, "{}", json["preset"]);
    // Previews skip the photo that already has an edit.
    let previews: Vec<&str> =
        json["preview_paths"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert!(!previews.is_empty());
    assert!(!previews.iter().any(|p| p.ends_with("p1.jpg")), "{previews:?}");

    // Preview: "before" (no preset) and "after" both render as JPEG and differ.
    let mut images = Vec::new();
    for preset in [serde_json::Value::Null, json["preset"].clone()] {
        let resp = post_raw(
            &app,
            "/api/style/preview",
            serde_json::json!({ "path": previews[0], "preset": preset }),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers()["content-type"], "image/jpeg");
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        images.push(image::load_from_memory(&bytes).unwrap().to_rgb8());
    }
    assert_ne!(images[0].as_raw(), images[1].as_raw(), "the preset must change the photo");

    // Every path is held to the browse-roots allowlist.
    let outside = tempfile::tempdir().unwrap();
    let secret = outside.path().join("secret.jpg");
    style_scene(2).save(&secret).unwrap();
    let (status, _) = post_json(
        &app,
        "/api/style/preset",
        serde_json::json!({ "reference_paths": [secret], "target_dir": dir }),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let (status, _) = post_json(
        &app,
        "/api/style/preset",
        serde_json::json!({ "reference_paths": [edited], "target_dir": outside.path() }),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let resp = post_raw(&app, "/api/style/preview", serde_json::json!({ "path": secret })).await;
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    std::env::remove_var("PHOTO_PICK_BROWSE_ROOTS");
}

#[tokio::test]
async fn style_preset_falls_back_to_unpaired_and_reports_bad_references() {
    let _env = ROOTS_ENV.lock().await;
    let tmp = tempfile::tempdir().unwrap();
    std::env::set_var("PHOTO_PICK_BROWSE_ROOTS", tmp.path());
    let dir = style_targets(tmp.path());
    // A graded photo of something that isn't among the targets, plus junk.
    let other = tmp.path().join("refs/other.jpg");
    std::fs::create_dir_all(other.parent().unwrap()).unwrap();
    let mut different = style_scene(7);
    for (x, y, p) in different.enumerate_pixels_mut() {
        if (x * 7 + y * 3) % 50 < 25 {
            *p = image::Rgb([20, 20, 20]);
        }
    }
    style_grade(&different).save(&other).unwrap();
    let junk = tmp.path().join("refs/broken.jpg");
    std::fs::write(&junk, b"not an image").unwrap();
    let app = router(test_state(tmp.path()));

    // Targets given as individual files this time.
    let files: Vec<PathBuf> = (0..3).map(|k| dir.join(format!("p{k}.jpg"))).collect();
    let (status, json) = post_json(
        &app,
        "/api/style/preset",
        serde_json::json!({ "reference_paths": [other, junk], "target_paths": files }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(json["mode"], "unpaired");
    assert_eq!(json["references_used"], 1);
    assert_eq!(json["references_aligned"], 0);
    assert_eq!(json["references_failed"].as_array().unwrap().len(), 1);
    assert_eq!(json["preset"]["saturation"], 0, "unpaired never transfers saturation");
    // Default format: a Lightroom preset only.
    assert_eq!(json["files"].as_array().unwrap().len(), 1);
    assert_eq!(json["files"][0]["file_name"], "photo-pick style.xmp");

    let bad = |body: serde_json::Value| {
        let app = app.clone();
        async move { post_json(&app, "/api/style/preset", body).await.0 }
    };
    // No formats, no references, nothing readable, an empty target folder → 400.
    assert_eq!(bad(serde_json::json!({ "reference_paths": [other], "target_dir": dir, "formats": [] })).await, StatusCode::BAD_REQUEST);
    assert_eq!(bad(serde_json::json!({ "reference_paths": [], "target_dir": dir })).await, StatusCode::BAD_REQUEST);
    assert_eq!(bad(serde_json::json!({ "reference_paths": [junk], "target_dir": dir })).await, StatusCode::BAD_REQUEST);
    let empty = tmp.path().join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    assert_eq!(bad(serde_json::json!({ "reference_paths": [other], "target_dir": empty })).await, StatusCode::BAD_REQUEST);

    // Photos to restyle are optional: just extract the style file.
    let (status, json) = post_json(
        &app,
        "/api/style/preset",
        serde_json::json!({ "reference_paths": [other], "formats": ["lr_preset", "cube_lut"] }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(json["mode"], "unpaired");
    assert_eq!(json["references_used"], 1);
    assert_eq!(json["targets_total"], 0);
    assert_eq!(json["baseline_count"], 0);
    assert_eq!(json["preview_paths"].as_array().unwrap().len(), 0);
    assert_eq!(json["files"].as_array().unwrap().len(), 2);
    std::env::remove_var("PHOTO_PICK_BROWSE_ROOTS");
}

/// Regression: a completed run with no composition groups (CLIP off) used to
/// "rehydrate" from report.json on every call and replace its live photo map
/// with an empty one, so endpoints reported "photo not in run".
#[tokio::test]
async fn rehydration_keeps_live_photos_of_runs_without_composition_groups() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("shoot");
    let out = tmp.path().join("out");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("report.json"), br#"{"composition_groups": []}"#).unwrap();
    let path = root.join("a.jpg");
    style_scene(0).save(&path).unwrap();
    let (id, p) = photo_ref(path);
    let state = test_state(tmp.path());
    let run_id = insert_run(&state, root, out, vec![(id, p)]).await;
    let app = router(state);

    for _ in 0..2 {
        let resp = app
            .clone()
            .oneshot(Request::get(format!("/api/runs/{run_id}/thumb/{id}")).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "photo must stay in the run");
    }
}

async fn send_json(
    app: &axum::Router,
    method: &str,
    uri: &str,
    body: Option<serde_json::Value>,
) -> (StatusCode, serde_json::Value) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(body.map(|b| Body::from(b.to_string())).unwrap_or_else(Body::empty))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null))
}

fn score(value: f32) -> photo_pick_core::scoring::FinalScore {
    use photo_pick_core::scoring::{FinalScore, Scene};
    FinalScore {
        scene: Scene::Landscape,
        tech: value,
        aesthetic: 0.5,
        composition: 0.5,
        face_bonus: 0.0,
        value,
        weights: None,
        profile: Default::default(),
        faces: 0,
        closed_eyes: 0,
    }
}

#[tokio::test]
async fn decisions_follow_file_content_across_runs_and_drive_eval() {
    use photo_pick_core::group::{CompositionGroup, GroupId};
    use photo_pick_core::scoring::CompositionPick;
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("shoot");
    std::fs::create_dir_all(&root).unwrap();
    let mk = |name: &str, sha: u8| {
        let (id, mut p) = photo_ref(root.join(name));
        p.sha256_short = [sha; 16];
        (id, p)
    };
    let (a, pa) = mk("a.jpg", 1);
    let (b, pb) = mk("b.jpg", 2);
    let (c, pc) = mk("c.jpg", 3);
    let pick = CompositionPick {
        group: CompositionGroup { id: GroupId::new(), photo_ids: vec![a, b, c] },
        kept: vec![(a, score(0.9))],
        rejected: vec![(b, score(0.6)), (c, score(0.3))],
        bursts: vec![],
    };

    let state = test_state(tmp.path());
    let run_id = insert_run(
        &state,
        root.clone(),
        tmp.path().join("out"),
        vec![(a, pa.clone()), (b, pb.clone()), (c, pc.clone())],
    )
    .await;
    state.runs.lock().await.get_mut(&run_id).unwrap().composition_picks = vec![pick];
    let app = router(state.clone());

    // The user prefers b over the algorithm's a.
    let (st, body) = send_json(
        &app,
        "PUT",
        &format!("/api/runs/{run_id}/decisions"),
        Some(serde_json::json!({ "set": {
            a.0.to_string(): "drop", b.0.to_string(): "keep", c.0.to_string(): "drop"
        }})),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert_eq!(body["decisions"][b.0.to_string()], "keep");
    assert_eq!(body["decisions"].as_object().unwrap().len(), 3);

    let (_, ev) = send_json(&app, "GET", &format!("/api/runs/{run_id}/eval"), None).await;
    assert_eq!(ev["groups"], 1);
    assert_eq!(ev["reviewed"], 1);
    assert_eq!(ev["changed"], 2);
    assert_eq!(ev["top1_agreement"], 0.0);

    // A re-scan sees the same files under new photo ids: decisions carry over.
    let (a2, _) = photo_ref(pa.path.clone());
    let (b2, _) = photo_ref(pb.path.clone());
    let other = insert_run(
        &state,
        root.clone(),
        tmp.path().join("out2"),
        vec![(a2, PhotoRef { id: a2, ..pa }), (b2, PhotoRef { id: b2, ..pb })],
    )
    .await;
    let (_, body) = send_json(&app, "GET", &format!("/api/runs/{other}/decisions"), None).await;
    assert_eq!(body["decisions"][a2.0.to_string()], "drop");
    assert_eq!(body["decisions"][b2.0.to_string()], "keep");

    // Clearing one decision un-reviews the group.
    let (_, body) = send_json(
        &app,
        "PUT",
        &format!("/api/runs/{run_id}/decisions"),
        Some(serde_json::json!({ "set": { a.0.to_string(): null } })),
    )
    .await;
    assert_eq!(body["decisions"].as_object().unwrap().len(), 2);
    let (_, ev) = send_json(&app, "GET", &format!("/api/runs/{run_id}/eval"), None).await;
    assert_eq!(ev["reviewed"], 0);

    // Unknown photo ids are rejected, not silently stored.
    let (st, _) = send_json(
        &app,
        "PUT",
        &format!("/api/runs/{run_id}/decisions"),
        Some(serde_json::json!({ "set": { uuid::Uuid::new_v4().to_string(): "keep" } })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // Fitting works (too few pairs → built-ins, with stats) and is saved.
    let (st, body) = send_json(&app, "POST", "/api/learning/fit", None).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert_eq!(body["learned"]["stats"].as_array().unwrap().len(), 6);
    let (_, body) = send_json(&app, "GET", "/api/learning", None).await;
    assert!(body["learned"].is_object());
    let (st, _) = send_json(&app, "DELETE", "/api/learning", None).await;
    assert_eq!(st, StatusCode::NO_CONTENT);
    let (_, body) = send_json(&app, "GET", "/api/learning", None).await;
    assert!(body["learned"].is_null());
}

#[tokio::test]
async fn explain_sends_burst_rejects_and_maps_the_json_ranking_to_photos() {
    use photo_pick_core::group::{CompositionGroup, GroupId};
    use photo_pick_core::scoring::{BurstRanking, CompositionPick};

    // A stand-in OpenAI-compatible endpoint: counts the attached images and
    // answers with a fenced JSON ranking (image 3 best).
    let seen_images = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let seen = seen_images.clone();
    let fake = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move |axum::Json(body): axum::Json<serde_json::Value>| {
            let seen = seen.clone();
            async move {
                let n = body["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .flat_map(|m| m["content"].as_array().cloned().unwrap_or_default())
                    .filter(|part| part["type"] == "image_url")
                    .count();
                seen.store(n, std::sync::atomic::Ordering::SeqCst);
                let answer = "```json\n{\"ranking\": [{\"image\": 3, \"reason\": \"sharpest\"}, \
                              {\"image\": 1, \"reason\": \"ok\"}, {\"image\": 2, \"reason\": \"blurred\"}], \
                              \"keep\": [3], \"summary\": \"3 wins\"}\n```";
                axum::Json(serde_json::json!({
                    "choices": [{ "message": { "role": "assistant", "content": answer } }]
                }))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, fake).await.unwrap() });

    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("shoot");
    std::fs::create_dir_all(&root).unwrap();
    let mut photos = Vec::new();
    for (i, name) in ["a.jpg", "b.jpg", "c.jpg"].iter().enumerate() {
        let path = root.join(name);
        image::RgbImage::from_pixel(64, 48, image::Rgb([40 * i as u8, 90, 160])).save(&path).unwrap();
        photos.push(photo_ref(path));
    }
    let (a, b, c) = (photos[0].0, photos[1].0, photos[2].0);
    // a survives the composition contest; b survived its burst but lost the
    // composition contest; c lost the burst to b.
    let pick = CompositionPick {
        group: CompositionGroup { id: GroupId::new(), photo_ids: vec![a, b] },
        kept: vec![(a, score(0.9))],
        rejected: vec![(b, score(0.6))],
        bursts: vec![BurstRanking { burst_id: GroupId::new(), ranked: vec![(b, score(0.6)), (c, score(0.4))], kept: 1 }],
    };
    let state = test_state(tmp.path());
    let run_id = insert_run(&state, root, tmp.path().join("out"), photos).await;
    state.runs.lock().await.get_mut(&run_id).unwrap().composition_picks = vec![pick];
    let app = router(state);

    let (st, body) = post_json(
        &app,
        &format!("/api/runs/{run_id}/explain"),
        serde_json::json!({
            "composition_index": 0,
            "language": "en",
            "vlm": {
                "provider": "openai",
                "base_url": format!("http://{addr}/v1/chat/completions"),
                "api_key": "test",
                "model": "fake-vlm"
            }
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{body}");
    assert_eq!(seen_images.load(std::sync::atomic::Ordering::SeqCst), 3, "burst reject is sent too");
    assert_eq!(body["images_sent"], 3);
    let ranked: Vec<&str> = body["ranking"].as_array().unwrap().iter().map(|r| r["photo_id"].as_str().unwrap()).collect();
    assert_eq!(ranked, vec![c.0.to_string(), a.0.to_string(), b.0.to_string()]);
    assert_eq!(body["ranking"][0]["rank"], 1);
    assert_eq!(body["ranking"][0]["reason"], "sharpest");
    assert_eq!(body["keep"], serde_json::json!([c.0.to_string()]));
    assert_eq!(body["summary"], "3 wins");
}

#[tokio::test]
async fn run_detail_leaves_out_photos_no_longer_on_disk() {
    use photo_pick_core::group::{CompositionGroup, GroupId};
    use photo_pick_core::scoring::CompositionPick;
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("shoot");
    std::fs::create_dir_all(&root).unwrap();
    let photos: Vec<_> = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
        .iter()
        .map(|n| {
            let path = root.join(n);
            std::fs::write(&path, b"jpg").unwrap();
            photo_ref(path)
        })
        .collect();
    let [a, b, c, d] = [photos[0].0, photos[1].0, photos[2].0, photos[3].0];
    let picks = vec![
        CompositionPick {
            group: CompositionGroup { id: GroupId::new(), photo_ids: vec![a, b, c] },
            kept: vec![(a, score(0.9))],
            rejected: vec![(b, score(0.6)), (c, score(0.3))],
            bursts: vec![],
        },
        CompositionPick {
            group: CompositionGroup { id: GroupId::new(), photo_ids: vec![d] },
            kept: vec![(d, score(0.8))],
            rejected: vec![],
            bursts: vec![],
        },
    ];
    let state = test_state(tmp.path());
    let run_id = insert_run(&state, root.clone(), tmp.path().join("out"), photos.clone()).await;
    state.runs.lock().await.get_mut(&run_id).unwrap().composition_picks = picks;
    let app = router(state);
    let uri = format!("/api/runs/{run_id}");

    let (_, run) = send_json(&app, "GET", &uri, None).await;
    assert_eq!(run["deleted_count"], 0);
    assert_eq!(run["composition_picks"][0]["rejected"].as_array().unwrap().len(), 2);

    // Deleting through apply and outside the app both count.
    let (st, res) = post_json(
        &app,
        &format!("/api/runs/{run_id}/apply"),
        serde_json::json!({ "delete_ids": [b.0.to_string()], "use_trash": false }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{res}");
    assert_eq!(res["deleted"], 1);
    std::fs::remove_file(root.join("d.jpg")).unwrap();

    let (_, run) = send_json(&app, "GET", &uri, None).await;
    assert_eq!(run["deleted_count"], 2);
    let g0 = &run["composition_picks"][0];
    let rejected: Vec<_> = g0["rejected"].as_array().unwrap().iter().map(|p| p["photo_id"].clone()).collect();
    assert_eq!(rejected, vec![serde_json::json!(c.0.to_string())]);
    assert_eq!(g0["review"]["total"], 2);
    // The emptied group keeps its place, so later group indices don't shift.
    let g1 = &run["composition_picks"][1];
    assert_eq!(g1["index"], 1);
    assert_eq!(g1["kept"].as_array().unwrap().len(), 0);

    // A file put back (restored from the trash) is back in its group.
    std::fs::write(root.join("d.jpg"), b"jpg").unwrap();
    let (_, run) = send_json(&app, "GET", &uri, None).await;
    assert_eq!(run["deleted_count"], 1);
    assert_eq!(run["composition_picks"][1]["kept"].as_array().unwrap().len(), 1);

    // An unreachable folder (unmounted drive) isn't "everything deleted".
    std::fs::rename(&root, tmp.path().join("elsewhere")).unwrap();
    let (_, run) = send_json(&app, "GET", &uri, None).await;
    assert_eq!(run["deleted_count"], 0);
    assert_eq!(run["composition_picks"][0]["rejected"].as_array().unwrap().len(), 2);
}

#[tokio::test]
async fn apply_rechecks_content_after_preview_and_refuses_unknown_hashes() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("photo.jpg");
    let old = tmp.path().join("old.jpg");
    std::fs::write(&path, b"one").unwrap();
    std::fs::write(&old, b"old").unwrap();
    let (id, photo) = photo_ref(path.clone());
    let (other, mut legacy) = photo_ref(old.clone());
    legacy.sha256_short = [0; 16];
    let state = test_state(tmp.path());
    let run = insert_run(&state, tmp.path().into(), tmp.path().into(),
        vec![(id, photo), (other, legacy)]).await;
    let app = router(state);
    let uri = format!("/api/runs/{run}/apply");
    for preview in [true, false] {
        let (_, res) = post_json(&app, &uri, serde_json::json!({
            "delete_ids": [id.to_string(), other.to_string()],
            "dry_run": preview, "use_trash": false
        })).await;
        assert_eq!(res["failed"].as_array().unwrap().len(), if preview { 1 } else { 2 });
        if preview { std::fs::write(&path, b"two").unwrap(); }
    }
    assert_eq!(std::fs::read(path).unwrap(), b"two");
    assert!(old.exists());
}

#[tokio::test]
async fn repeat_scans_share_cache_but_restore_distinct_reports() {
    let _env = ROOTS_ENV.lock().await;
    let tmp = tempfile::tempdir_in(dirs::home_dir().unwrap()).unwrap();
    let root = tmp.path().join("shoot");
    let output = tmp.path().join("reports");
    std::fs::create_dir(&root).unwrap();
    let state = test_state(tmp.path());
    let app = router(state.clone());
    let mut ids = vec![];
    for i in 1..=2 {
        image::RgbImage::new(64, 48).save(root.join(format!("{i}.jpg"))).unwrap();
        let (status, res) = post_json(&app, "/api/scan", serde_json::json!({
            "root": root, "output": output, "enable_clip": false, "enable_face": false
        })).await;
        assert_eq!(status, StatusCode::OK);
        let id = res["run_id"].as_str().unwrap().to_owned();
        let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            let runs = state.runs.lock().await;
            let rec = &runs[&id];
            if !matches!(rec.status, RunStatus::Running) {
                assert!(matches!(rec.status, RunStatus::Completed));
                assert_eq!(rec.output, output.join("runs").join(&id));
                assert!(rec.output.join("report.json").exists());
                break;
            }
            drop(runs);
            assert!(std::time::Instant::now() < until);
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
        ids.push(id);
    }
    assert!(output.join(".cache.db").exists());
    state.persist_runs().await;
    let restored = test_state(tmp.path());
    restored.load_from_disk().await;
    for (i, id) in ids.iter().enumerate() {
        restored.ensure_rehydrated(id).await;
        assert_eq!(restored.runs.lock().await[id].photos.len(), i + 1);
    }
}

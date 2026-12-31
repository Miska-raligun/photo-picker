//! Read-only local score tools. No access to the desktop's apply/export routes.
use anyhow::{ensure, Context, Result};
use photo_pick_core::{
    ingest::{classify_extension, PhotoSource},
    pipeline::{NoopProgress, Pipeline, PipelineConfig},
};
use photo_pick_server::companion;
use serde_json::{json, Value};
use std::{
    io::{self, BufRead, Write},
    path::PathBuf,
    time::Duration,
};

fn tools(kagura: bool) -> Value {
    let mut tools = vec![json!({
        "name":"score_photos",
        "description":"Score 1–32 local JPEG/RAW files in the configured photo roots, without uploading or modifying them. Results follow input order (index starts at 0). Scores are 0–1, relative to their group and profile. Singleton sharpness is neutral. Never compare different groups as an absolute ranking.",
        "inputSchema":{"type":"object","properties":{"paths":{"type":"array","items":{"type":"string"},"minItems":1,"maxItems":32,"uniqueItems":true}},"required":["paths"],"additionalProperties":false},
        "annotations":{"readOnlyHint":true,"destructiveHint":false}
    })];
    if kagura {
        tools.push(json!({"name":"get_photo_context","description":"Read a numeric summary by id from a PhotoPick wake. No image data.",
            "inputSchema":{"type":"object","properties":{"id":{"type":"string"}},"required":["id"]}}));
        tools.push(json!({"name":"companion_say","description":"Show one short reply in the photo window. Also return that text as your final reply.",
            "inputSchema":{"type":"object","properties":{"id":{"type":"string"},"text":{"type":"string","maxLength":100}},"required":["id","text"]}}));
    }
    json!({"tools":tools})
}

fn score(args: &Value) -> Result<Value> {
    let roots = std::env::var_os("PHOTO_PICK_MCP_ROOTS")
        .context("Set PHOTO_PICK_MCP_ROOTS to allowed photo folders")?;
    let roots: Vec<_> = std::env::split_paths(&roots)
        .filter(|d| d.is_absolute() && d.is_dir())
        .filter_map(|d| d.canonicalize().ok())
        .collect();
    ensure!(!roots.is_empty(), "No valid PHOTO_PICK_MCP_ROOTS");
    let raw = args["paths"].as_array().context("paths required")?;
    ensure!((1..=32).contains(&raw.len()), "expected 1–32 files");
    let mut paths = Vec::new();
    for (i, p) in raw.iter().enumerate() {
        let path = PathBuf::from(p.as_str().context("expected a file path")?);
        ensure!(path.is_absolute(), "expected absolute paths");
        let path = path
            .canonicalize()
            .with_context(|| format!("cannot resolve input {i}"))?;
        ensure!(
            roots.iter().any(|root| path.starts_with(root))
                && path.is_file()
                && classify_extension(&path).is_some(),
            "input {i} not an allowed photo"
        );
        ensure!(!paths.contains(&path), "duplicate input {i}");
        paths.push(path);
    }
    let mut cfg = PipelineConfig::with_defaults(PhotoSource::Files(paths.clone()), PathBuf::new());
    cfg.materialize_picks = false;
    cfg.thumb_cache_dir = None;
    let out = Pipeline::new(cfg).run(&NoopProgress)?;
    let mut scores = vec![];
    for (index, path) in paths.iter().enumerate() {
        let Some((id, _)) = out.photos.iter().find(|(_, p)| p.path == *path) else {
            scores.push(json!({"index":index,"status":"skipped"}));
            continue;
        };
        let mut row = json!({"index":index,"status":"unscored"});
        for (group, pick) in out.composition_picks.iter().enumerate() {
            let item = pick
                .kept
                .iter()
                .map(|p| (p, true))
                .chain(
                    pick.rejected
                        .iter()
                        .chain(pick.burst_rejected())
                        .map(|p| (p, false)),
                )
                .find(|((pid, _), _)| pid == id);
            if let Some(((_, s), keep)) = item {
                row = json!({"index":index,"status":"scored","group":group,"keep":keep,
                    "profile":s.profile,"score":s.value,"technical":s.tech,"composition":s.composition,
                    "aesthetic":s.aesthetic,"face_bonus":s.face_bonus,"faces":s.faces,"closed_eyes":s.closed_eyes});
                break;
            }
        }
        for (burst, g) in out.stage_a_picks.iter().enumerate() {
            if let Some((_, t)) = g.kept.iter().chain(&g.rejected).find(|(pid, _)| pid == id) {
                row["burst"] = json!(burst);
                row["burst_technical"] = json!(t);
                if row["status"] == "unscored" {
                    if let Some(s) = g.finals.get(id) {
                        row["status"] = json!("scored");
                        row["score"] = json!(s.value);
                        row["profile"] = json!(s.profile);
                        row["technical"] = json!(s.tech);
                        row["aesthetic"] = json!(s.aesthetic);
                        row["composition"] = json!(s.composition);
                        row["keep"] = json!(g.kept.iter().any(|(pid, _)| pid == id));
                    }
                }
                break;
            }
        }
        scores.push(row);
    }
    Ok(
        json!({"photos":scores,"stage_b_groups":out.report.stage_b_group_count,"skipped":out.report.skipped_count}),
    )
}

fn err(id: &Value, code: i32, msg: &str) -> Value {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":msg}})
}
fn rpc(v: &Value, kagura: bool) -> Option<Value> {
    let id = &v["id"];
    if v["jsonrpc"] != "2.0" || !v["method"].is_string() {
        return Some(err(id, -32600, "Invalid Request"));
    }
    if v.get("id").is_none() {
        return None;
    }
    let p = &v["params"];
    let result = match v["method"].as_str()? {
        "initialize" => {
            let versions = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
            let protocol = p["protocolVersion"]
                .as_str()
                .filter(|s| versions.contains(s))
                .unwrap_or(versions[0]);
            json!({"protocolVersion":protocol,"capabilities":{"tools":{},"logging":{}},"serverInfo":{"name":"photo-pick","version":env!("CARGO_PKG_VERSION")}})
        }
        "tools/list" => tools(kagura),
        "logging/setLevel" | "ping" => json!({}),
        "tools/call" => {
            let args = &p["arguments"];
            let value = match p["name"].as_str().unwrap_or_default() {
                "score_photos" => score(args),
                name @ ("get_photo_context" | "companion_say") if kagura => {
                    companion::tool(name, args)
                }
                _ => return Some(err(id, -32602, "Unknown tool")),
            };
            match value {
                Ok(data) => {
                    json!({"content":[{"type":"text","text":data.to_string()}],"structuredContent":data})
                }
                Err(e) => json!({"isError":true,"content":[{"type":"text","text":e.to_string()}]}),
            }
        }
        _ => return Some(err(id, -32601, "Method not found")),
    };
    Some(json!({"jsonrpc":"2.0","id":id,"result":result}))
}
fn send(msg: Value) -> io::Result<()> {
    let mut out = io::stdout().lock();
    writeln!(out, "{msg}")?;
    out.flush()
}
fn stdio(kagura: bool) -> Result<()> {
    let (mut ready, mut listed, mut started) = (false, false, false);
    for line in io::stdin().lock().lines() {
        let v: Value = match serde_json::from_str(&line?) {
            Ok(v) => v,
            Err(_) => {
                send(err(&Value::Null, -32700, "Parse error"))?;
                continue;
            }
        };
        if let Some(msg) = rpc(&v, kagura) {
            send(msg)?;
        }
        ready |= v["method"] == "notifications/initialized";
        listed |= v["method"] == "tools/list";
        if kagura && ready && listed && !started {
            started = true;
            std::thread::spawn(|| loop {
                std::thread::sleep(Duration::from_secs(3));
                match companion::heartbeat() {
                    Ok(Some(event)) => {
                        if send(event).is_err() {
                            break;
                        }
                    }
                    Err(e) => eprintln!("Kagura mailbox: {e}"),
                    _ => {}
                }
            });
        }
    }
    Ok(())
}

pub async fn run(args: &[String]) -> Result<()> {
    if std::env::var_os("PHOTO_PICK_MODELS_DIR").is_none() {
        let models = std::env::current_exe()?.parent().unwrap().join("models");
        if models.is_dir() {
            std::env::set_var("PHOTO_PICK_MODELS_DIR", models);
        }
    }
    match args {
        [] => stdio(false),
        [flag] if flag == "--kagura" => stdio(true),
        [flag] if flag == "--http" => http().await,
        _ => anyhow::bail!("usage: photo-pick-server mcp [--kagura | --http]"),
    }
}

async fn http() -> Result<()> {
    use axum::{
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
        routing::post,
        Json, Router,
    };
    let token =
        std::env::var("PHOTO_PICK_MCP_TOKEN").context("Set PHOTO_PICK_MCP_TOKEN for HTTP")?;
    ensure!(!token.trim().is_empty(), "empty token");
    let gate = std::sync::Arc::new(tokio::sync::Semaphore::new(1));
    let app = Router::new().route(
        "/mcp",
        post(move |headers: HeaderMap, Json(v): Json<Value>| async move {
            if headers.contains_key("origin")
                || headers.get("authorization").and_then(|s| s.to_str().ok())
                    != Some(&format!("Bearer {token}"))
            {
                return StatusCode::UNAUTHORIZED.into_response();
            }
            let Ok(permit) = gate.try_acquire_owned() else {
                return StatusCode::TOO_MANY_REQUESTS.into_response();
            };
            match tokio::task::spawn_blocking(move || {
                let _permit = permit;
                rpc(&v, false)
            })
            .await
            {
                Ok(Some(r)) => Json(r).into_response(),
                Ok(None) => StatusCode::ACCEPTED.into_response(),
                Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
            }
        }),
    );
    axum::serve(tokio::net::TcpListener::bind("127.0.0.1:47832").await?, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tools_are_scoped() {
        assert_eq!(tools(false)["tools"].as_array().unwrap().len(), 1);
        assert_eq!(tools(true)["tools"].as_array().unwrap().len(), 3);
        assert!(rpc(
            &json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
            true
        )
        .is_none());
        assert_eq!(rpc(&json!({"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"companion_say"}}),false).unwrap()["error"]["code"],-32602);
    }
}

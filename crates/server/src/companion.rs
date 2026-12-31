//! Local mailbox shared by the UI and the opt-in Kagura stdio process.
//! Only numerical summaries cross the bridge. No paths, EXIF, pixels or notes.
use crate::{AppState, RunStatus};
use anyhow::{ensure, Result};
use axum::{extract::State, http::StatusCode, Json};
use photo_pick_core::{pipeline::PipelineReport, scoring::CompositionPick};
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Value};
use uuid::Uuid;

fn now() -> i64 {
    chrono::Utc::now().timestamp()
}

fn open() -> Result<Connection> {
    let dir = dirs::data_dir()
        .ok_or_else(|| anyhow::anyhow!("no data directory"))?
        .join("photo-pick");
    std::fs::create_dir_all(&dir)?;
    let db = Connection::open(dir.join("companion.db"))?;
    db.busy_timeout(std::time::Duration::from_secs(2))?;
    init(&db)?;
    Ok(db)
}

fn init(db: &Connection) -> Result<()> {
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS events(
        id TEXT PRIMARY KEY, run TEXT NOT NULL, created INTEGER NOT NULL,
        summary TEXT NOT NULL, sent INTEGER, opened INTEGER, reply TEXT);
        CREATE TABLE IF NOT EXISTS bridge(id INTEGER PRIMARY KEY, beat INTEGER, last_sent INTEGER);
        INSERT OR IGNORE INTO bridge VALUES(1,0,0);",
    )?;
    db.execute(
        "DELETE FROM events WHERE created < ?1 OR sent < ?2",
        params![now() - 1800, now() - 300],
    )?;
    Ok(())
}

pub fn summary(report: &PipelineReport, picks: &[CompositionPick]) -> Value {
    let examples: Vec<_> = picks
        .iter()
        .filter_map(|p| p.kept.first())
        .take(5)
        .map(|(_, s)| {
            json!({"score":s.value,"technical":s.tech,"aesthetic":s.aesthetic,
            "composition":s.composition,"profile":s.profile})
        })
        .collect();
    json!({"photos":report.photo_count,"selected":report.picked_count,"rejected":report.rejected_count,
        "skipped":report.skipped_count,"examples":examples})
}

pub fn enqueue(run: &str, data: Value) -> Result<()> {
    let db = open()?;
    let changed = db.execute(
        "INSERT INTO events(id,run,created,summary)
        SELECT ?1,?2,?3,?4 WHERE NOT EXISTS(SELECT 1 FROM events WHERE run=?2 AND reply IS NULL)",
        params![Uuid::new_v4().to_string(), run, now(), data.to_string()],
    )?;
    ensure!(changed == 1, "already queued");
    Ok(())
}

fn claim(db: &mut Connection, t: i64) -> Result<Option<String>> {
    let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    tx.execute("UPDATE bridge SET beat=?1 WHERE id=1", [t])?;
    let id: Option<String> = tx
        .query_row(
            "SELECT id FROM events WHERE sent IS NULL AND created>=?1
        AND (SELECT last_sent FROM bridge WHERE id=1)<=?2 ORDER BY rowid LIMIT 1",
            params![t - 1800, t - 125],
            |r| r.get(0),
        )
        .optional()?;
    if let Some(ref id) = id {
        tx.execute("UPDATE events SET sent=?1 WHERE id=?2", params![t, id])?;
        tx.execute("UPDATE bridge SET last_sent=?1 WHERE id=1", [t])?;
    }
    tx.commit()?;
    Ok(id)
}

pub fn heartbeat() -> Result<Option<Value>> {
    Ok(claim(&mut open()?,now())?.map(|id|{
        let prompt=format!("摄影部选片完成。调用 get_photo_context，id={id}。只根据这次统计和组内评分简短点评，不要假装看到了原图，不跨组比较。调用一次同服务器 companion_say，传相同 id 和 text（中文不超过100字），同步到窗口。最终回复中直接说出同一句话，窗口回复失败也要正常回复，不重复调用。");
        json!({"jsonrpc":"2.0","method":"notifications/message","params":{"logger":"kagura.wake","level":"notice","data":prompt}})
    }))
}

pub fn tool(name: &str, args: &Value) -> Result<Value> {
    let db = open()?;
    let id = args["id"].as_str().unwrap_or_default();
    if name == "get_photo_context" {
        let raw: String = db.query_row(
            "UPDATE events SET opened=?1 WHERE id=?2 AND sent>=?3 RETURNING summary",
            params![now(), id, now() - 300],
            |r| r.get(0),
        )?;
        return Ok(serde_json::from_str(&raw)?);
    }
    let text = args["text"].as_str().unwrap_or_default().trim();
    ensure!(
        name == "companion_say" && (1..=100).contains(&text.chars().count()),
        "invalid reply"
    );
    ensure!(db.execute("UPDATE events SET reply=?1 WHERE id=?2 AND opened IS NOT NULL AND sent>=?3 AND reply IS NULL",
        params![text,id,now()-300])?==1,"read the summary first; expired or already replied");
    Ok(json!({"saved":true}))
}

type ApiResult = Result<Json<Value>, (StatusCode, String)>;
pub async fn status() -> ApiResult {
    tokio::task::spawn_blocking(|| -> Result<Json<Value>> {
        let db = open()?;
        let (beat, last): (i64, i64) =
            db.query_row("SELECT beat,last_sent FROM bridge WHERE id=1", [], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })?;
        let mut q =
            db.prepare("SELECT run,sent,opened,reply FROM events ORDER BY rowid DESC LIMIT 30")?;
        let events = q
            .query_map([], |r| {
                Ok(json!({"run":r.get::<_,String>(0)?,
            "sent":r.get::<_,Option<i64>>(1)?,"opened":r.get::<_,Option<i64>>(2)?,
            "reply":r.get::<_,Option<String>>(3)?}))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(Json(
            json!({"online":now()-beat<12,"cooldown":(last+125-now()).max(0),"events":events}),
        ))
    })
    .await
    .map_err(internal)?
    .map_err(internal)
}
fn internal(e: impl std::fmt::Display) -> (StatusCode, String) {
    (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
}

pub async fn ask(State(state): State<AppState>, Json(body): Json<Value>) -> ApiResult {
    let id = body["run"].as_str().unwrap_or_default().to_string();
    state.ensure_rehydrated(&id).await;
    let data = {
        let runs = state.runs.lock().await;
        let rec = runs
            .get(&id)
            .filter(|r| matches!(r.status, RunStatus::Completed))
            .ok_or((StatusCode::BAD_REQUEST, "no completed run".into()))?;
        summary(
            rec.report
                .as_ref()
                .ok_or((StatusCode::BAD_REQUEST, "missing report".into()))?,
            &rec.composition_picks,
        )
    };
    tokio::task::spawn_blocking(move || enqueue(&id, data))
        .await
        .map_err(internal)?
        .map_err(|e| (StatusCode::CONFLICT, e.to_string()))?;
    Ok(Json(json!({"queued":true})))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_processes_cannot_double_send_or_skip_cooldown() {
        let mut db = Connection::open_in_memory().unwrap();
        init(&db).unwrap();
        db.execute_batch("INSERT INTO events(id,run,created,summary) VALUES('a','A',1000,'{}'),('b','B',1000,'{}');").unwrap();
        assert_eq!(claim(&mut db, 1000).unwrap().as_deref(), Some("a"));
        assert_eq!(claim(&mut db, 1124).unwrap(), None);
        assert_eq!(claim(&mut db, 1125).unwrap().as_deref(), Some("b"));
        assert_eq!(claim(&mut db, 1251).unwrap(), None);
    }
}

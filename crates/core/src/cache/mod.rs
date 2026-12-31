//! SQLite-backed feature cache (M4.1).
//!
//! Caches `PhotoFeatures` by the file's SHA-256 (16-byte prefix). On a re-run
//! of the same directory, photos whose content hasn't changed are pulled from
//! the cache instead of re-running decode + hash + tech scoring + CLIP — turning
//! parameter tuning (--k1, --k2, thresholds) into a near-instant operation.
//!
//! The cache file is portable: it's pure SQLite with a versioned schema, no
//! foreign-host data, no embedded paths beyond hints. Delete it to rebuild.

use crate::error::{Error, Result};
use crate::features::PhotoFeatures;
use crate::ingest::PhotoId;
use crate::scoring::FaceInfo;
use rusqlite::{params, Connection, OptionalExtension};
use std::path::Path;

/// Bumped when the on-disk feature representation changes incompatibly. Older
/// rows are ignored (and silently re-extracted on next run).
/// - v1: M4.1 initial (technical scores + CLIP embed + face stub data)
/// - v2: M3.5-real YuNet face detection wired in — old rows have empty face data
/// - v3: real composition + aesthetic heuristics replace 0.5 stubs
/// - v4: EXIF orientation applied at decode — thumbnails (hence all derived
///   features) differ for rotated shots, so old rows must be re-extracted
/// - v5: noise-robust sharpness and graded exposure clipping change the
///   cached `sharpness_raw` / `exposure` values
/// - v6: sharpness measured per grid cell on a 2560 px detail image
///   (`sharp_cells`), face sharpness / eye state from detail crops
/// - v7: full-frame aesthetic; absent face detector is distinct from no faces.
pub const FEATURE_SCHEMA_VERSION: i64 = 7;

pub struct CacheStore {
    conn: Connection,
}

impl CacheStore {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p)
                .map_err(|e| Error::Io { path: p.to_path_buf(), source: e })?;
        }
        let conn = Connection::open(path)
            .map_err(|e| Error::Config(format!("cache open {}: {e}", path.display())))?;
        // Pragmas for fast-and-safe-enough single-writer access.
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA temp_store = MEMORY;",
        )
        .map_err(|e| Error::Config(format!("cache pragmas: {e}")))?;
        Self::init_schema(&conn)?;
        Ok(Self { conn })
    }

    fn init_schema(conn: &Connection) -> Result<()> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS features (
                sha256_short    TEXT    PRIMARY KEY,
                schema_version  INTEGER NOT NULL,
                phash           INTEGER NOT NULL,
                dhash           INTEGER NOT NULL,
                exposure        REAL,
                wb              REAL,
                sharpness_raw   REAL,
                noise           REAL,
                aesthetic       REAL,
                composition     REAL,
                clip_embed      BLOB,
                face_info_json  TEXT,
                created_at      INTEGER NOT NULL,
                sharp_cells     BLOB
            );

            -- Used by `trim_to(max)` to find the LRU set without sorting
            -- the entire `features` table on every prune.
            CREATE INDEX IF NOT EXISTS features_created_at_idx
                ON features (created_at);

            CREATE TABLE IF NOT EXISTS meta (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );",
        )
        .map_err(|e| Error::Config(format!("cache schema: {e}")))?;
        // Caches created before v6 lack the column; CREATE TABLE IF NOT
        // EXISTS doesn't add it, so add it here (their rows are stale anyway
        // and get rewritten on the next scan).
        let has_cells: bool = conn
            .prepare("SELECT 1 FROM pragma_table_info('features') WHERE name = 'sharp_cells'")
            .and_then(|mut st| st.exists([]))
            .map_err(|e| Error::Config(format!("cache schema probe: {e}")))?;
        if !has_cells {
            conn.execute_batch("ALTER TABLE features ADD COLUMN sharp_cells BLOB;")
                .map_err(|e| Error::Config(format!("cache schema migrate: {e}")))?;
        }
        Ok(())
    }

    /// Drop the oldest rows so the table holds at most `max_rows` entries.
    /// No-op when the table is already under the cap. Callers gate on the
    /// `PHOTO_PICK_CACHE_MAX_ROWS` env var — without it the cache is
    /// unbounded (current default behaviour preserved).
    pub fn trim_to(&self, max_rows: u64) -> Result<u64> {
        let count: u64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM features", [], |r| r.get(0))
            .map_err(|e| Error::Config(format!("cache count: {e}")))?;
        if count <= max_rows {
            return Ok(0);
        }
        let to_drop = count - max_rows;
        let deleted = self
            .conn
            .execute(
                "DELETE FROM features WHERE rowid IN (
                    SELECT rowid FROM features
                    ORDER BY created_at ASC
                    LIMIT ?1
                )",
                params![to_drop as i64],
            )
            .map_err(|e| Error::Config(format!("cache trim: {e}")))?;
        Ok(deleted as u64)
    }

    /// Look up cached features for a content hash. The returned PhotoFeatures
    /// has `photo_id` set to the caller-provided id (cache is content-keyed,
    /// not id-keyed).
    pub fn get(&self, sha256_short: &[u8; 16], for_id: PhotoId) -> Result<Option<PhotoFeatures>> {
        let key = hex::encode(sha256_short);
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT phash, dhash, exposure, wb, sharpness_raw, noise,
                        aesthetic, composition, clip_embed, face_info_json, sharp_cells
                 FROM features
                 WHERE sha256_short = ?1 AND schema_version = ?2",
            )
            .map_err(|e| Error::Config(format!("cache get prepare: {e}")))?;

        let row = stmt
            .query_row(params![key, FEATURE_SCHEMA_VERSION], |r| {
                Ok((
                    r.get::<_, i64>(0)? as u64,         // phash
                    r.get::<_, i64>(1)? as u64,         // dhash
                    r.get::<_, Option<f64>>(2)?.map(|v| v as f32),
                    r.get::<_, Option<f64>>(3)?.map(|v| v as f32),
                    r.get::<_, Option<f64>>(4)?.map(|v| v as f32),
                    r.get::<_, Option<f64>>(5)?.map(|v| v as f32),
                    r.get::<_, Option<f64>>(6)?.map(|v| v as f32),
                    r.get::<_, Option<f64>>(7)?.map(|v| v as f32),
                    r.get::<_, Option<Vec<u8>>>(8)?,
                    r.get::<_, Option<String>>(9)?,
                    r.get::<_, Option<Vec<u8>>>(10)?,
                ))
            })
            .optional()
            .map_err(|e| Error::Config(format!("cache get row: {e}")))?;

        let Some((phash, dhash, exposure, wb, sharpness_raw, noise, aesthetic, composition, clip_bytes, face_json, cell_bytes)) = row
        else {
            return Ok(None);
        };

        let clip_embed = clip_bytes.map(|b| bytes_to_f32_vec(&b));
        // A face blob that fails to parse means the row is damaged (or from a
        // buggy writer). Returning the row with `face: None` would silently
        // reclassify a portrait as landscape (face_bonus weight drops to 0),
        // so treat the whole row as a miss instead: the caller re-extracts
        // and overwrites the bad row with fresh data.
        let face = match face_json.as_deref() {
            None => None,
            Some(s) => match serde_json::from_str::<FaceInfo>(s) {
                Ok(f) => Some(f),
                Err(err) => {
                    tracing::warn!(sha = %key, %err, "cache row has corrupt face JSON; treating as miss");
                    return Ok(None);
                }
            },
        };

        Ok(Some(PhotoFeatures {
            photo_id: for_id,
            phash,
            dhash,
            exposure,
            wb,
            sharpness_raw,
            noise,
            sharp_cells: cell_bytes.map(|b| bytes_to_f32_vec(&b)),
            aesthetic,
            composition,
            face,
            clip_embed,
        }))
    }

    pub fn put(&self, sha256_short: &[u8; 16], features: &PhotoFeatures) -> Result<()> {
        let key = hex::encode(sha256_short);
        let clip_bytes: Option<Vec<u8>> = features.clip_embed.as_ref().map(|v| f32_vec_to_bytes(v));
        let cell_bytes: Option<Vec<u8>> = features.sharp_cells.as_ref().map(|v| f32_vec_to_bytes(v));
        // On the (practically impossible) chance FaceInfo fails to serialize,
        // store NULL rather than "" — an empty string is exactly the corrupt
        // blob the read path would then reject as a miss on every lookup.
        let face_json: Option<String> = features.face.as_ref().and_then(|f| {
            match serde_json::to_string(f) {
                Ok(s) => Some(s),
                Err(err) => {
                    tracing::warn!(%err, "face info failed to serialize; caching row without it");
                    None
                }
            }
        });
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);

        self.conn
            .execute(
                "INSERT INTO features (
                    sha256_short, schema_version, phash, dhash,
                    exposure, wb, sharpness_raw, noise,
                    aesthetic, composition, clip_embed, face_info_json, created_at,
                    sharp_cells
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)
                 ON CONFLICT(sha256_short) DO UPDATE SET
                    schema_version = excluded.schema_version,
                    phash = excluded.phash,
                    dhash = excluded.dhash,
                    exposure = excluded.exposure,
                    wb = excluded.wb,
                    sharpness_raw = excluded.sharpness_raw,
                    noise = excluded.noise,
                    aesthetic = excluded.aesthetic,
                    composition = excluded.composition,
                    clip_embed = excluded.clip_embed,
                    face_info_json = excluded.face_info_json,
                    created_at = excluded.created_at,
                    sharp_cells = excluded.sharp_cells",
                params![
                    key,
                    FEATURE_SCHEMA_VERSION,
                    features.phash as i64,
                    features.dhash as i64,
                    features.exposure.map(|v| v as f64),
                    features.wb.map(|v| v as f64),
                    features.sharpness_raw.map(|v| v as f64),
                    features.noise.map(|v| v as f64),
                    features.aesthetic.map(|v| v as f64),
                    features.composition.map(|v| v as f64),
                    clip_bytes,
                    face_json,
                    now_ms,
                    cell_bytes,
                ],
            )
            .map_err(|e| Error::Config(format!("cache put: {e}")))?;
        Ok(())
    }

    /// Write many feature rows inside a single transaction. On a cold cache the
    /// pipeline inserts one row per photo; wrapping them in one transaction
    /// turns N fsync-bound commits into one, which dominates first-run time on
    /// large libraries.
    pub fn put_many(&self, items: &[(&[u8; 16], &PhotoFeatures)]) -> Result<()> {
        let tx = self
            .conn
            .unchecked_transaction()
            .map_err(|e| Error::Config(format!("cache tx begin: {e}")))?;
        for &(sha, feat) in items {
            self.put(sha, feat)?;
        }
        tx.commit()
            .map_err(|e| Error::Config(format!("cache tx commit: {e}")))?;
        Ok(())
    }

    pub fn row_count(&self) -> Result<i64> {
        self.conn
            .query_row("SELECT COUNT(*) FROM features", [], |r| r.get(0))
            .map_err(|e| Error::Config(format!("cache count: {e}")))
    }
}

fn f32_vec_to_bytes(v: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(v).to_vec()
}

fn bytes_to_f32_vec(b: &[u8]) -> Vec<f32> {
    let n = b.len() / 4;
    let mut out = vec![0.0_f32; n];
    let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut out);
    dst.copy_from_slice(&b[..n * 4]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn roundtrip_features() {
        let dir = tempdir().unwrap();
        let cache = CacheStore::open(&dir.path().join("cache.db")).unwrap();
        let id = PhotoId::new();
        let key = [0xAB; 16];
        let feat = PhotoFeatures {
            photo_id: id,
            phash: 0xCAFEBABE_DEADBEEF,
            dhash: 0x12345678_9ABCDEF0,
            exposure: Some(0.7),
            wb: Some(0.9),
            sharpness_raw: Some(123.4),
            noise: Some(0.8),
            sharp_cells: Some(vec![1.0, 2.5, 4.0]),
            aesthetic: Some(0.5),
            composition: Some(0.6),
            face: None,
            clip_embed: Some(vec![0.1, 0.2, 0.3]),
        };
        cache.put(&key, &feat).unwrap();

        let other_id = PhotoId::new();
        let got = cache.get(&key, other_id).unwrap().unwrap();
        assert_eq!(got.photo_id, other_id, "cache returns features keyed to caller's photo id");
        assert_eq!(got.phash, feat.phash);
        assert_eq!(got.dhash, feat.dhash);
        assert_eq!(got.exposure, feat.exposure);
        assert_eq!(got.clip_embed.as_ref().unwrap().len(), 3);
        assert!((got.clip_embed.as_ref().unwrap()[1] - 0.2).abs() < 1e-6);
        assert_eq!(got.sharp_cells.as_deref(), Some(&[1.0_f32, 2.5, 4.0][..]));
    }

    #[test]
    fn put_many_writes_all_rows() {
        let dir = tempdir().unwrap();
        let cache = CacheStore::open(&dir.path().join("c.db")).unwrap();
        let k1 = [0x01; 16];
        let k2 = [0x02; 16];
        let f1 = PhotoFeatures::hashes_only(PhotoId::new(), 0xAA, 0xBB);
        let f2 = PhotoFeatures::hashes_only(PhotoId::new(), 0xCC, 0xDD);

        cache.put_many(&[(&k1, &f1), (&k2, &f2)]).unwrap();

        assert_eq!(cache.row_count().unwrap(), 2);
        assert_eq!(cache.get(&k1, PhotoId::new()).unwrap().unwrap().phash, 0xAA);
        assert_eq!(cache.get(&k2, PhotoId::new()).unwrap().unwrap().phash, 0xCC);
    }

    #[test]
    fn missing_key_returns_none() {
        let dir = tempdir().unwrap();
        let cache = CacheStore::open(&dir.path().join("c.db")).unwrap();
        let got = cache.get(&[0; 16], PhotoId::new()).unwrap();
        assert!(got.is_none());
    }

    #[test]
    fn corrupt_face_json_is_a_miss_not_a_silent_downgrade() {
        let dir = tempdir().unwrap();
        let cache = CacheStore::open(&dir.path().join("c.db")).unwrap();
        let key = [0x0F; 16];
        let feat = PhotoFeatures::hashes_only(PhotoId::new(), 0xAA, 0xBB);
        cache.put(&key, &feat).unwrap();
        // Simulate a damaged row (legacy writer / partial write).
        cache
            .conn
            .execute(
                "UPDATE features SET face_info_json = '{broken' WHERE sha256_short = ?1",
                params![hex::encode(key)],
            )
            .unwrap();
        // Must come back as a miss so the pipeline re-extracts, NOT as a row
        // with face silently dropped (which would misclassify portraits).
        assert!(cache.get(&key, PhotoId::new()).unwrap().is_none());
    }
}

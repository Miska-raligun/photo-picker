use crate::error::{Error, Result};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Static description of an ONNX model: where to fetch it from and the SHA-256
/// of the expected file. Hashes are pinned so we never silently use a model
/// HuggingFace may have updated under the same path.
#[derive(Debug, Clone, Copy)]
pub struct ModelDescriptor {
    /// Short human-readable name for logs / UI ("clip-vit-b32-vision").
    pub name: &'static str,
    /// Local filename inside the cache directory.
    pub filename: &'static str,
    /// Full URL to download from (HuggingFace `resolve/main/...` recommended).
    pub url: &'static str,
    /// Hex-encoded SHA-256 of the file at `url`.
    pub sha256_hex: &'static str,
    /// Approximate file size in bytes (for progress UI; not enforced).
    pub size_bytes: u64,
}

/// Return the cache directory for ONNX models. Created if missing.
///
/// Honors `PHOTO_PICK_MODELS_DIR` first: release bundles ship the models
/// alongside the binary and point this at them, so a packaged copy runs fully
/// offline (the SHA-256 check in `ensure_model` still verifies them, and falls
/// back to downloading only if a bundled file is missing/corrupt). Otherwise
/// uses the per-user XDG cache.
pub fn cache_dir() -> Result<PathBuf> {
    let dir = if let Some(custom) = std::env::var_os("PHOTO_PICK_MODELS_DIR") {
        PathBuf::from(custom)
    } else {
        let base = dirs::cache_dir()
            .ok_or_else(|| Error::Config("no XDG cache dir available on this system".into()))?;
        base.join("photo-pick").join("models")
    };
    fs::create_dir_all(&dir).map_err(|e| Error::Io { path: dir.clone(), source: e })?;
    Ok(dir)
}

/// Ensure the model is present in the local cache and matches its declared
/// SHA-256, downloading if necessary. Returns the absolute path to the file.
pub fn ensure_model(desc: &ModelDescriptor) -> Result<PathBuf> {
    let path = cache_dir()?.join(desc.filename);
    if let Some(found) = find_verified(desc, &path) {
        return Ok(found);
    }

    // Desktop and MCP can request the same model concurrently. Never let
    // another process observe partial bytes or discard a known-good file.
    let tmp = path.with_extension(format!("{}.part", uuid::Uuid::new_v4()));
    let result = (|| {
        download(desc.url, &tmp)?;
        if !verify_sha256(&tmp, desc.sha256_hex)? {
            return Err(Error::Config(format!("{}: SHA-256 mismatch", desc.name)));
        }
        if let Some(found) = find_verified(desc, &path) {
            return Ok(found);
        }
        fs::rename(&tmp, &path).map_err(|source| Error::Io { path: path.clone(), source })?;
        Ok(path)
    })();
    let _ = fs::remove_file(tmp);
    result
}

fn find_verified(desc: &ModelDescriptor, path: &Path) -> Option<PathBuf> {
    let valid = |p: &Path| p.is_file() && verify_sha256(p, desc.sha256_hex).unwrap_or(false);
    if valid(path) { return Some(path.to_owned()); }
    // Existing 0.15 installations and offline bundles keep their models here.
    if std::env::var_os("PHOTO_PICK_MODELS_DIR").is_none() {
        let bundled = std::env::current_exe().ok()?.parent()?.join("models").join(desc.filename);
        if valid(&bundled) { return Some(bundled); }
    }
    None
}

pub fn present(desc: &ModelDescriptor) -> bool {
    cache_dir().ok().and_then(|p| find_verified(desc, &p.join(desc.filename))).is_some()
}

fn download(url: &str, tmp: &Path) -> Result<()> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(900)))
        .build()
        .into();
    let mut resp = agent
        .get(url)
        .call()
        .map_err(|e| Error::Config(format!("download {url} failed: {e}")))?;

    let mut out = fs::OpenOptions::new().create_new(true).write(true).open(tmp).map_err(|e| Error::Io { path: tmp.to_owned(), source: e })?;
    let mut reader = resp.body_mut().as_reader();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf).map_err(|e| Error::Io { path: tmp.to_owned(), source: e })?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n]).map_err(|e| Error::Io { path: tmp.to_owned(), source: e })?;
    }
    out.flush().map_err(|e| Error::Io { path: tmp.to_owned(), source: e })?;


    out.sync_all().map_err(|source| Error::Io { path: tmp.to_owned(), source })?;
    Ok(())
}

fn verify_sha256(path: &Path, expected_hex: &str) -> Result<bool> {
    let mut f = fs::File::open(path).map_err(|e| Error::Io { path: path.to_path_buf(), source: e })?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| Error::Io { path: path.to_path_buf(), source: e })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual = hex::encode(hasher.finalize());
    Ok(actual.eq_ignore_ascii_case(expected_hex))
}

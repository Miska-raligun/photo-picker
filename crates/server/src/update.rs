//! PhotoPick release protocol. COPY/literal codec adapted from thr30ii-mcp
//! (LICENSES/THR30II-MCP.txt). Trust only HTTPS release metadata for this repository.
#![cfg_attr(test, allow(dead_code))]
use flate2::read::ZlibDecoder;
use semver::Version;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const LIMIT: usize = 96 * 1024 * 1024;
const API: &str = "https://api.github.com/repos/Miska-raligun/photo-picker/releases/latest";
const DOWNLOAD: &str = "https://github.com/Miska-raligun/photo-picker/releases/download";
fn hash(data: &[u8]) -> String {
    Sha256::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn number(input: &mut &[u8]) -> Result<usize> {
    let mut bytes = [0; 4];
    input.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes) as usize)
}

fn apply(old: &[u8], patch: &[u8], target: &str) -> Result<Vec<u8>> {
    let mut raw = Vec::new();
    ZlibDecoder::new(patch)
        .take((LIMIT * 2 + 1) as u64)
        .read_to_end(&mut raw)?;
    if raw.len() > LIMIT * 2 {
        return Err("补丁过大".into());
    }
    let mut input = raw.strip_prefix(b"PPK1").ok_or("补丁格式错误")?;
    let mut out = Vec::new();
    while !input.is_empty() {
        let op = number(&mut input)?;
        let len = op & 0x7fff_ffff;
        if len == 0 || len > LIMIT - out.len() {
            return Err("补丁长度无效".into());
        }
        if op & 0x8000_0000 != 0 {
            let at = number(&mut input)?;
            out.extend_from_slice(old.get(at..at + len).ok_or("补丁基准不符")?);
        } else {
            out.extend_from_slice(input.get(..len).ok_or("补丁不完整")?);
            input = &input[len..];
        }
    }
    if out.is_empty() || hash(&out) != target {
        return Err("新版程序校验失败".into());
    }
    Ok(out)
}

#[derive(Clone)]
struct Asset {
    url: String,
    digest: String,
    size: usize,
    target: String,
    delta: bool,
}

fn choose(release: &Value, tag: &str, platform: &str, base: &str) -> Result<Asset> {
    let mut choices = vec![];
    for item in release["assets"].as_array().ok_or("版本信息缺少文件列表")? {
        let Some(name) = item["name"].as_str() else {
            continue;
        };
        let Some(pair) = name
            .strip_prefix(&format!("update-{platform}-"))
            .and_then(|s| s.strip_suffix(".ppk"))
        else {
            continue;
        };
        let Some((source, target)) = pair.split_once('-') else {
            continue;
        };
        if source != base && source != "full" {
            continue;
        }
        if target.len() != 64 || !target.bytes().all(|c| c.is_ascii_hexdigit()) {
            continue;
        }
        let Some(digest) = item["digest"]
            .as_str()
            .and_then(|s| s.strip_prefix("sha256:"))
        else {
            continue;
        };
        let size = item["size"].as_u64().unwrap_or(0);
        if !digest.bytes().all(|c| c.is_ascii_hexdigit())
            || size == 0
            || size > (LIMIT * 2) as u64
            || digest.len() != 64
        {
            continue;
        }
        choices.push(Asset {
            url: format!("{DOWNLOAD}/{tag}/{name}"),
            digest: digest.into(),
            size: size as usize,
            target: target.into(),
            delta: source != "full",
        });
    }
    choices
        .into_iter()
        .min_by_key(|a| a.size)
        .ok_or_else(|| "本版本缺少可验证的更新包，请到 GitHub Releases 下载".into())
}

fn fetch(url: &str, limit: usize) -> Result<Vec<u8>> {
    let client: ureq::Agent = ureq::Agent::config_builder()
        .https_only(true)
        .timeout_global(Some(Duration::from_secs(180)))
        .build()
        .into();
    let mut response = client
        .get(url)
        .header("User-Agent", "PhotoPick-Desktop")
        .call()?;
    let mut bytes = Vec::new();
    response
        .body_mut()
        .as_reader()
        .take((limit + 1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err("下载超过大小限制".into());
    }
    Ok(bytes)
}

fn install(path: &Path, old: &str, data: &[u8], target: &str) -> Result<PathBuf> {
    let parent = path.parent().ok_or("缺少安装目录")?;
    let id = uuid::Uuid::new_v4();
    let temp = parent.join(format!(".pp-{id}.tmp"));
    let backup = parent.join(format!("PhotoPick-backup-{id}.exe"));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)?;
    let result = (|| -> Result<()> {
        file.write_all(data)?;
        file.sync_all()?;
        drop(file);
        if hash(&fs::read(&temp)?) != target || hash(&fs::read(path)?) != old {
            return Err("程序已变化或暂存文件损坏，更新已取消".into());
        }
        fs::rename(path, &backup)?;
        if let Err(e) = fs::rename(&temp, path) {
            if fs::rename(&backup, path).is_err() {
                return Err(format!("请从 {} 恢复旧版", backup.display()).into());
            }
            return Err(e.into());
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result.map(|_| backup)
}

fn decode(asset: &Asset, old: &[u8], bytes: &[u8]) -> Result<Vec<u8>> {
    if bytes.len() != asset.size || hash(bytes) != asset.digest {
        return Err("下载包校验失败".into());
    }
    apply(if asset.delta { old } else { &[] }, bytes, &asset.target)
}

pub fn check(confirm: impl FnOnce(&str) -> bool) -> Result<String> {
    let meta: Value = serde_json::from_slice(&fetch(API, 2_000_000)?)?;
    let tag = meta["tag_name"].as_str().ok_or("缺少版本号")?;
    let ver = Version::parse(tag.strip_prefix('v').ok_or("版本不正确")?)?;
    if meta["draft"] != false
        || meta["prerelease"] != false
        || !ver.pre.is_empty()
        || !ver.build.is_empty()
    {
        return Err("只支持正式版更新".into());
    }
    if ver <= Version::parse(env!("CARGO_PKG_VERSION"))? {
        return Ok("当前已是最新版本。".into());
    }
    let path = std::env::current_exe()?;
    let old = fs::read(&path)?;
    let base = hash(&old);
    let asset = choose(&meta, tag, "windows-x64", &base)?;
    let kind = if asset.delta {
        "增量补丁"
    } else {
        "完整程序（不含模型）"
    };
    if !confirm(&format!(
        "发现 {tag}，{kind}，下载 {:.2} MiB。更新后需重启 PhotoPick 和 MCP。现在下载并安装吗？",
        asset.size as f64 / 1048576.0
    )) {
        return Ok(String::new());
    }
    let data = decode(&asset, &old, &fetch(&asset.url, asset.size)?)?;
    let backup = install(&path, &base, &data, &asset.target)?;
    Ok(format!(
        "已安装 {tag}。请重启 PhotoPick 和正在运行的 MCP。旧版备份在 {}",
        backup.display()
    ))
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn delta_matches_python_publisher() {
        assert_eq!(
            hash(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let patch = [
            120, 218, 11, 8, 240, 54, 100, 96, 100, 104, 96, 0, 2, 22, 32, 46, 73, 204, 204, 1, 0,
            31, 171, 3, 76,
        ];
        let mut expected = vec![65; 256];
        expected.extend_from_slice(b"tail");
        let base = vec![65; 256];
        let asset = Asset {
            url: String::new(),
            digest: hash(&patch),
            size: patch.len(),
            target: hash(&expected),
            delta: true,
        };
        assert_eq!(decode(&asset, &base, &patch).unwrap(), expected);
        let mut bad = patch;
        bad[3] ^= 1;
        assert!(decode(&asset, &base, &bad).is_err());
        assert_eq!(apply(&base, &patch, &hash(&expected)).unwrap(), expected);
        assert!(apply(&base[..32], &patch, &hash(&expected)).is_err());
        assert!(apply(&base, &patch, "wrong").is_err());
        assert!(apply(&base, &patch[..8], &hash(&expected)).is_err());
    }
    #[test]
    fn exact_base_or_full() {
        let h = hash(b"old");
        let target = hash(b"new");
        let asset = |from: &str, size: u64| json!({"name":format!("update-linux-x64-{from}-{target}.ppk"),"size":size,"digest":format!("sha256:{h}")});
        let release = json!({"assets":[asset("full",500),asset(&h,80)]});
        assert!(choose(&release, "v1.0.0", "linux-x64", &h).unwrap().delta);
        assert!(
            !choose(&release, "v1.0.0", "linux-x64", "other")
                .unwrap()
                .delta
        );
        assert!(choose(&release, "v1.0.0", "windows-x64", &h).is_err());
    }
    #[test]
    #[cfg(not(target_os = "macos"))]
    fn replace_only_verified_file() {
        let dir = std::env::temp_dir().join(format!("thr-update-test-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("test");
        fs::write(&path, b"old").unwrap();
        assert!(install(&path, &hash(b"old"), b"bad", &hash(b"new")).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"old");
        let backup = install(&path, &hash(b"old"), b"new", &hash(b"new")).unwrap();
        assert_eq!(fs::read(backup).unwrap(), b"old");
        assert_eq!(fs::read(path).unwrap(), b"new");
        fs::remove_dir_all(dir).unwrap();
    }
}

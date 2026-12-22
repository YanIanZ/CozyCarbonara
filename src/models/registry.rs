//! Model registry: manifest-based alias -> source mapping.
//! Each alias points to an immutable revision with a trusted SHA-256.
//! M1 registry is compiled-in; verified against HF API on 2026-12-22.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Shard {
    pub file: String,
    pub url: String,
    pub sha256: String,
    pub size: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    pub alias: String,
    pub model_id: String,
    pub publisher: String,
    pub revision: String,
    pub file: String,
    pub url: String,
    pub sha256: String,
    pub size: u64,
    pub license: String,
    pub chat_template: String,
    pub min_backend: String,
    #[serde(default)]
    pub shards: Vec<Shard>,
}

impl ModelEntry {
    pub fn total_bytes(&self) -> u64 {
        if self.shards.is_empty() {
            self.size
        } else {
            self.shards.iter().map(|s| s.size).sum()
        }
    }

    pub fn parts(&self) -> Vec<(String, String, String, u64)> {
        if self.shards.is_empty() {
            vec![(
                self.file.clone(),
                self.url.clone(),
                self.sha256.clone(),
                self.size,
            )]
        } else {
            self.shards
                .iter()
                .map(|s| (s.file.clone(), s.url.clone(), s.sha256.clone(), s.size))
                .collect()
        }
    }
}

/// Compiled-in registry, verified against HF API tree listings on 2026-12-22.
pub fn registry() -> Vec<ModelEntry> {
    vec![
        ModelEntry {
            alias: "qwen3-0.6b".into(),
            model_id: "Qwen/Qwen3-0.6B-GGUF".into(),
            publisher: "Qwen".into(),
            revision: "23749fefcc72300e3a2ad315e1317431b06b590a".into(),
            file: "Qwen3-0.6B-Q8_0.gguf".into(),
            url: "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf".into(),
            sha256: "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031".into(),
            size: 639_446_688,
            license: "apache-2.0".into(),
            chat_template: "qwen3".into(),
            min_backend: "1.2.0".into(),
            shards: vec![],
        },
        ModelEntry {
            alias: "qwen3-4b".into(),
            model_id: "Qwen/Qwen3-4B-GGUF".into(),
            publisher: "Qwen".into(),
            revision: "bc640142c66e1fdd12af0bd68f40445458f3869b".into(),
            file: "Qwen3-4B-Q4_K_M.gguf".into(),
            url: "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q4_K_M.gguf"
                .into(),
            sha256: "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5".into(),
            size: 2_497_280_256,
            license: "apache-2.0".into(),
            chat_template: "qwen3".into(),
            min_backend: "1.2.0".into(),
            shards: vec![],
        },
        ModelEntry {
            alias: "qwen3-8b".into(),
            model_id: "Qwen/Qwen3-8B-GGUF".into(),
            publisher: "Qwen".into(),
            revision: "7c41481f57cb95916b40956ab2f0b139b296d974".into(),
            file: "Qwen3-8B-Q4_K_M.gguf".into(),
            url: "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/7c41481f57cb95916b40956ab2f0b139b296d974/Qwen3-8B-Q4_K_M.gguf"
                .into(),
            sha256: "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785".into(),
            size: 5_027_783_488,
            license: "apache-2.0".into(),
            chat_template: "qwen3".into(),
            min_backend: "1.2.0".into(),
            shards: vec![],
        },
        // Qwen4-35B-A3B (MoE, ~3B active). User-designated primary experiment model.
        // Official Qwen repo ships safetensors only; GGUF quants are from unsloth (identified publisher).
        // UD-IQ2_XXS is the variant named in the master prompt section 4.4.
        ModelEntry {
            alias: "qwen4-35b-a3b".into(),
            model_id: "unsloth/Qwen4-35B-A3B-GGUF".into(),
            publisher: "unsloth".into(),
            revision: "3260a77d6f04ad2a5b227b1915b6a1d148140fad".into(),
            file: "Qwen4-35B-A3B-UD-IQ2_XXS.gguf".into(),
            url: String::new(), // multi-shard, see shards
            sha256: String::new(),
            size: 0,
            license: "apache-2.0".into(),
            chat_template: "qwen4-moe".into(),
            min_backend: "1.2.0".into(),
            shards: vec![
                Shard {
                    file: "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf".into(),
                    url: "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf".into(),
                    sha256: "a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b".into(),
                    size: 11_876_524_128,
                },
                Shard {
                    file: "Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf".into(),
                    url: "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf".into(),
                    sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4".into(),
                    size: 11_520_258_240,
                },
            ],
        },
    ]
}

pub fn find(alias: &str) -> Option<ModelEntry> {
    registry().into_iter().find(|m| m.alias == alias)
}

/// Verify a downloaded file's SHA-256 matches the trusted hash.
pub fn verify_sha256(path: &Path, expected: &str) -> anyhow::Result<()> {
    let got = digest(path)?;
    anyhow::ensure!(
        got == expected,
        "SHA-256 mismatch untuk {}: got {} want {}",
        path.display(),
        got,
        expected
    );
    Ok(())
}

fn digest(path: &Path) -> anyhow::Result<String> {
    anyhow::ensure!(path.symlink_metadata()?.is_file(), "bukan file reguler");
    use sha2::{Digest, Sha256};
    use std::io::Read;

    let mut file = std::fs::File::open(path)
        .map_err(|e| anyhow::anyhow!("gagal buka {}: {}", path.display(), e))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Platform-native cache dir / cozycarbonara / models.
/// COZY_MODELS_DIR overrides the base (absolute path) for large disks.
pub fn models_dir() -> anyhow::Result<PathBuf> {
    if let Some(p) = std::env::var_os("COZY_MODELS_DIR") {
        let p = PathBuf::from(p);
        if p.is_absolute() {
            return Ok(p);
        }
    }
    let home = || std::env::var_os("HOME").map(PathBuf::from);
    let base = if cfg!(target_os = "macos") {
        home().map(|p| p.join("Library/Caches"))
    } else if cfg!(target_os = "windows") {
        std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
    } else {
        std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .or_else(|| home().map(|p| p.join(".cache")))
    };
    let base = base
        .filter(|p| p.is_absolute())
        .ok_or_else(|| anyhow::anyhow!("direktori cache pengguna tidak tersedia"))?;
    Ok(base.join("cozycarbonara").join("models"))
}

/// This cheap check is only for listing. Verify every shard before loading.
pub fn local_path(entry: &ModelEntry) -> Option<PathBuf> {
    let dir = models_dir().ok()?;
    let parts = entry.parts();
    for (file, _, _, size) in &parts {
        let m = dir.join(file).symlink_metadata().ok()?;
        if !m.is_file() || m.len() != *size {
            return None;
        }
    }
    Some(dir.join(&parts.first()?.0))
}

pub fn resolve_local(alias: &str) -> anyhow::Result<PathBuf> {
    resolve_in(alias, &models_dir()?)
}

fn resolve_in(alias: &str, dir: &Path) -> anyhow::Result<PathBuf> {
    if let Some(entry) = find(alias) {
        let parts = entry.parts();
        for (file, _, sha, size) in &parts {
            let path = dir.join(file);
            anyhow::ensure!(
                path.symlink_metadata()
                    .is_ok_and(|m| m.is_file() && m.len() == *size),
                "model tidak lengkap. jalankan: cozy model pull {alias}"
            );
            verify_sha256(&path, sha)?;
        }
        return Ok(dir.join(&parts[0].0));
    }
    let hash = alias
        .strip_suffix(".gguf")
        .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or_else(|| anyhow::anyhow!("alias model tidak dikenal"))?;
    let path = dir.join(alias);
    verify_sha256(&path, hash)?;
    Ok(path)
}

/// Offline imports are content-addressed. A local digest detects future corruption
/// but cannot establish publisher authenticity for an unregistered file.
pub fn import(src: &Path, dir: &Path) -> anyhow::Result<String> {
    use std::io::Read;
    let meta = src.metadata()?;
    anyhow::ensure!(
        meta.is_file()
            && src
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf")),
        "pilih file .gguf"
    );
    let mut input = std::fs::File::open(src)?;
    let mut header = [0; 24];
    input.read_exact(&mut header)?;
    anyhow::ensure!(
        &header[..4] == b"GGUF"
            && matches!(&header[4..8], [2 | 3, 0, 0, 0])
            && header[8..16] != [0; 8]
            && header[16..] != [0; 8]
            && meta.len() > 24,
        "header GGUF tidak valid"
    );
    std::fs::create_dir_all(dir)?;
    super::downloader::check_space(dir, meta.len())?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    let count = std::io::copy(
        &mut header.as_slice().chain(input.take(meta.len())),
        &mut tmp,
    )?;
    anyhow::ensure!(count == meta.len(), "ukuran file berubah");
    tmp.as_file().sync_all()?;
    let hash = digest(tmp.path())?;
    let mut name = format!("{hash}.gguf");
    let mut alias = name.clone();
    for entry in registry() {
        for (file, _, sha, size) in entry.parts() {
            if hash == sha && size == count {
                name = file;
                alias = entry.alias.clone();
            } else if src.file_name() == Some(file.as_ref()) {
                anyhow::bail!("SHA-256 mismatch untuk {file}");
            }
        }
    }
    let dest = dir.join(name);
    if dest.try_exists()? {
        verify_sha256(&dest, &hash)?;
    } else {
        tmp.persist_noclobber(dest)?;
    }
    Ok(alias)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_has_baseline_models() {
        assert!(find("qwen3-4b").is_some());
        assert!(find("qwen3-8b").is_some());
        assert!(find("qwen4-35b-a3b").is_some());
        assert!(find("qwen3-0.6b").is_some());
        for entry in registry() {
            assert_eq!(entry.revision.len(), 40);
            for (name, url, hash, size) in entry.parts() {
                assert!(url.starts_with(&format!(
                    "https://huggingface.co/{}/resolve/{}/",
                    entry.model_id, entry.revision
                )));
                assert!(url.ends_with(&name));
                assert_eq!(hex::decode(hash).unwrap().len(), 32);
                assert!(size > 0);
            }
        }
    }

    #[test]
    fn qwen3_4b_sha_is_full_64_hex() {
        let m = find("qwen3-4b").unwrap();
        assert_eq!(m.sha256.len(), 64);
        assert!(m.sha256.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn qwen4_shards_sum_to_total() {
        let m = find("qwen4-35b-a3b").unwrap();
        assert_eq!(m.shards.len(), 2);
        assert_eq!(m.total_bytes(), 11_876_524_128 + 11_520_258_240);
        assert_eq!(m.parts().len(), 2);
    }

    #[test]
    fn offline_import_preserves_original_and_detects_changes() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("berkas ñ.gguf");
        let dest = tmp.path().join("cache");
        std::fs::write(&src, b"garbage").unwrap();
        assert!(import(&src, &dest).is_err());
        assert!(import(tmp.path(), &dest).is_err());
        let mut data = vec![0; 32];
        data[..4].copy_from_slice(b"GGUF");
        data[4] = 3;
        data[8] = 1;
        data[16] = 1;
        std::fs::write(&src, &data).unwrap();
        let alias = import(&src, &dest).unwrap();
        let p = resolve_in(&alias, &dest).unwrap();
        assert_eq!(import(&src, &dest).unwrap(), alias);
        assert!(resolve_in(&format!("../{alias}"), &dest).is_err());
        std::fs::write(p, [0; 32]).unwrap();
        assert!(resolve_in(&alias, &dest).is_err());
        assert!(import(&src, &dest).is_err());
        assert_eq!(std::fs::read(&src).unwrap(), data);
    }

    #[test]
    fn models_dir_is_platform_native() {
        // env override must not leak into this test
        unsafe { std::env::remove_var("COZY_MODELS_DIR") };
        let d = models_dir().unwrap();
        assert!(d.ends_with("cozycarbonara/models"), "got {d:?}");
    }

    #[test]
    fn models_dir_env_override_absolute_only() {
        // env mutation is unsafe in edition 2024; single-threaded test scope.
        // Use a platform-absolute path so this passes on Windows CI too.
        let abs = if cfg!(target_os = "windows") {
            r"C:\tmp\cozy-test-models"
        } else {
            "/tmp/cozy-test-models"
        };
        unsafe { std::env::set_var("COZY_MODELS_DIR", abs) };
        assert_eq!(models_dir().unwrap(), PathBuf::from(abs));
        unsafe { std::env::set_var("COZY_MODELS_DIR", "relative/path") };
        let d = models_dir().unwrap();
        assert!(
            d.ends_with("cozycarbonara/models"),
            "relative must be ignored, got {d:?}"
        );
        unsafe { std::env::remove_var("COZY_MODELS_DIR") };
    }

    #[test]
    fn verify_sha256_detects_corruption() {
        let dir = std::env::temp_dir().join(format!("cozy-sha-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("f.txt");
        std::fs::write(&p, b"hello").unwrap();
        assert!(
            verify_sha256(
                &p,
                "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
            )
            .is_ok()
        );
        assert!(verify_sha256(&p, "0000").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

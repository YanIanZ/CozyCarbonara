use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default)]
    pub mode: Mode,
    #[serde(default)]
    pub local: LocalConfig,
    #[serde(default)]
    pub cloud: CloudConfig,
    #[serde(default)]
    pub privacy: PrivacyConfig,
    #[serde(default)]
    pub reasoning: ReasoningConfig,
    #[serde(default)]
    pub tools: ToolsConfig,
}

#[derive(Debug, Serialize, Deserialize, Clone, Default, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    #[default]
    Local,
    Cloud,
    Hybrid,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct LocalConfig {
    #[serde(default = "default_model")]
    pub model: String,
    #[serde(default = "default_context")]
    pub context: u32,
    #[serde(default = "default_parallel")]
    pub parallel_sequences: u32,
    #[serde(default)]
    pub backend: Backend,
    /// H6: workspace the Cozy Web agent mode may operate on. Must be set
    /// explicitly by the user; the endpoint refuses to run without it and
    /// never accepts a workspace from the request body (a web page must not
    /// be able to point the agent at an arbitrary host directory).
    #[serde(default)]
    pub agent_workspace: Option<String>,
}

impl Default for LocalConfig {
    fn default() -> Self {
        Self {
            model: default_model(),
            context: default_context(),
            parallel_sequences: default_parallel(),
            backend: Backend::Auto,
            agent_workspace: None,
        }
    }
}

fn default_model() -> String {
    crate::models::registry::COZY_QWEN.to_owned()
}
fn default_context() -> u32 {
    2048
}
fn default_parallel() -> u32 {
    1
}

#[derive(Debug, Serialize, Deserialize, Clone, Default, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    #[default]
    Auto,
    Metal,
    Cuda,
    Vulkan,
    Cpu,
}

#[derive(Debug, Serialize, Deserialize, Clone, Default)]
#[serde(deny_unknown_fields)]
pub struct CloudConfig {
    #[serde(default)]
    pub staging: Option<CloudProfile>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct CloudProfile {
    pub base_url: String,
    pub token_env: String,
}

#[derive(Debug, Serialize, Deserialize, Clone, Default)]
#[serde(deny_unknown_fields)]
pub struct PrivacyConfig {
    #[serde(default)]
    pub allow_cloud: bool,
    #[serde(default)]
    pub allow_workspace_upload: bool,
    #[serde(default)]
    pub allow_telemetry: bool,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct ReasoningConfig {
    #[serde(default = "default_effort")]
    pub effort: String,
    #[serde(default = "default_max_attempts")]
    pub max_attempts: u32,
    #[serde(default = "default_max_tool_calls")]
    pub max_tool_calls: u32,
    #[serde(default = "default_timeout")]
    pub timeout_seconds: u64,
}

impl Default for ReasoningConfig {
    fn default() -> Self {
        Self {
            effort: default_effort(),
            max_attempts: default_max_attempts(),
            max_tool_calls: default_max_tool_calls(),
            timeout_seconds: default_timeout(),
        }
    }
}

fn default_effort() -> String {
    "auto".to_string()
}
fn default_max_attempts() -> u32 {
    2
}
fn default_max_tool_calls() -> u32 {
    8
}
fn default_timeout() -> u64 {
    // Qwen4-35B-A3B on CPU (mmap, 4 threads): ~25 s prompt + ~50 s short decode.
    600
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct ToolsConfig {
    #[serde(default = "default_parallel_reads")]
    pub parallel_reads: u32,
    #[serde(default = "default_parallel_writes")]
    pub parallel_writes: u32,
}

impl Default for ToolsConfig {
    fn default() -> Self {
        Self {
            parallel_reads: default_parallel_reads(),
            parallel_writes: default_parallel_writes(),
        }
    }
}

fn default_parallel_reads() -> u32 {
    4
}
fn default_parallel_writes() -> u32 {
    1
}

impl Default for Config {
    fn default() -> Self {
        toml::from_str(Config::default_toml()).expect("default toml valid")
    }
}

impl Config {
    pub fn current() -> anyhow::Result<Self> {
        let path = Path::new("cozy.toml");
        let mut cfg = if path.try_exists()? {
            Self::load(path)
        } else {
            Ok(Self::default())
        }?;
        if let Ok(m) = std::env::var("COZY_MODEL")
            && !m.trim().is_empty()
        {
            cfg.local.model = crate::models::registry::canonical_alias(&m).to_owned();
        }
        Ok(cfg)
    }

    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| anyhow::anyhow!("gagal baca {}: {}", path.display(), e))?;
        let mut cfg: Config = toml::from_str(&raw)
            .map_err(|e| anyhow::anyhow!("konfigurasi tidak valid di {}: {}", path.display(), e))?;
        anyhow::ensure!(
            (1..=4096).contains(&cfg.local.context)
                && cfg.local.parallel_sequences == 1
                && (1..=3600).contains(&cfg.reasoning.timeout_seconds),
            "context 1..4096, parallel_sequences 1, timeout 1..3600"
        );
        cfg.local.model = crate::models::registry::canonical_alias(&cfg.local.model).to_owned();
        Ok(cfg)
    }

    pub fn default_toml() -> &'static str {
        r#"# CozyCarbonara default configuration.
mode = "local"

[local]
model = "CozyQwen-Qwen4-35B-A3B UD-IQ2_XXS"
context = 2048
parallel_sequences = 1
backend = "auto"

[cloud.staging]
base_url = "https://staging.example.invalid/v1"
token_env = "COZY_STAGING_TOKEN"

[privacy]
allow_cloud = false
allow_workspace_upload = false
allow_telemetry = false

[reasoning]
effort = "auto"
max_attempts = 2
max_tool_calls = 8
timeout_seconds = 600

[tools]
parallel_reads = 4
parallel_writes = 1
"#
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_toml_resolves_to_cozyqwen() {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), "[local]\nmodel = 'qwen4-35b-a3b'").unwrap();
        assert_eq!(
            Config::load(file.path()).unwrap().local.model,
            "CozyQwen-Qwen4-35B-A3B UD-IQ2_XXS"
        );
    }

    #[test]
    fn parses_default_example() {
        let cfg: Config = toml::from_str(Config::default_toml()).unwrap();
        assert_eq!(cfg.mode, Mode::Local);
        assert_eq!(cfg.local.model, "CozyQwen-Qwen4-35B-A3B UD-IQ2_XXS");
        assert!(!cfg.privacy.allow_cloud);
    }

    #[test]
    fn rejects_unknown_field() {
        let bad = r#"mode = "local"
[local]
model = "x"
bogus_field = 1
"#;
        let res: Result<Config, _> = toml::from_str(bad);
        assert!(res.is_err(), "harus menolak field tidak dikenal");
    }

    #[test]
    fn cloud_denied_by_default() {
        let cfg: Config = toml::from_str(Config::default_toml()).unwrap();
        assert!(
            !cfg.privacy.allow_cloud,
            "cloud harus ditolak secara default"
        );
    }
}

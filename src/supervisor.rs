//! Supervisor: spawn/stop llama-server as child process on loopback,
//! startup bound, health probe, clean shutdown. M1.

use crate::models::registry as models;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tokio::process::{Child, Command};
use tokio::time::{Duration, sleep};

pub fn client() -> anyhow::Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(3))
        .build()?)
}

pub struct Supervisor {
    pub key: String,
    pub child: Child,
    pub port: u16,
    #[allow(dead_code)] // kept for introspection/tests; used indirectly via cmd args
    pub model_path: PathBuf,
}

/// Find llama-server binary. Env override COZY_LLAMA_SERVER, then PATH, then homebrew.
pub fn llama_server_bin() -> PathBuf {
    if let Ok(p) = std::env::var("COZY_LLAMA_SERVER") {
        return PathBuf::from(p);
    }
    let candidates = [
        "/opt/homebrew/opt/llama.cpp/bin/llama-server",
        "/usr/local/bin/llama-server",
        "/usr/bin/llama-server",
    ];
    for c in candidates {
        if Path::new(c).exists() {
            return PathBuf::from(c);
        }
    }
    PathBuf::from("llama-server")
}

/// Validate a TCP port is free on loopback.
pub async fn port_is_free(port: u16) -> bool {
    std::net::TcpListener::bind(("127.0.0.1", port)).is_ok()
}

/// Pick a free port in the given range.
pub async fn pick_port(start: u16, end: u16) -> anyhow::Result<u16> {
    for p in start..end {
        if port_is_free(p).await {
            return Ok(p);
        }
    }
    anyhow::bail!("tidak ada port bebas di rentang {start}..{end}")
}

pub fn web() -> anyhow::Result<()> {
    let path = models::resolve_local(models::COZY_QWEN)?;
    let mut cmd = std::process::Command::new(llama_server_bin());
    cmd.env_remove("COZY_AGENT_TOKEN");
    for (key, _) in std::env::vars_os() {
        if key
            .to_string_lossy()
            .to_ascii_uppercase()
            .starts_with("LLAMA_")
        {
            cmd.env_remove(key);
        }
    }
    crate::identity::configure(&mut cmd, &path)?;
    cmd.args([
        "--offline",
        "--host",
        "127.0.0.1",
        "--port",
        "18100",
        "--alias",
        models::COZY_QWEN,
        "--ui",
        "--no-ui-mcp-proxy",
        "--ctx-size",
        "2048",
        "--parallel",
        "1",
        "-ngl",
        "99",
        "--model",
    ])
    .arg(path);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        Err(cmd.exec().into())
    }
    #[cfg(not(unix))]
    {
        anyhow::ensure!(cmd.status()?.success(), "llama-server gagal");
        Ok(())
    }
}

impl Supervisor {
    /// Start llama-server with the given model, wait until /health returns 200.
    pub async fn start(
        model_alias: &str,
        port: u16,
        cfg: &crate::config::LocalConfig,
    ) -> anyhow::Result<Self> {
        let model_alias = models::canonical_alias(model_alias);
        let alias = model_alias.to_owned();
        let model_path =
            tokio::task::spawn_blocking(move || models::resolve_local(&alias)).await??;
        let key = uuid::Uuid::new_v4().to_string();
        if !port_is_free(port).await {
            anyhow::bail!("port {port} sudah dipakai");
        }

        let bin = llama_server_bin();
        let mut cmd = Command::new(&bin);
        cmd.env_remove("COZY_AGENT_TOKEN");
        for (name, _) in std::env::vars_os() {
            if name
                .to_string_lossy()
                .to_ascii_uppercase()
                .starts_with("LLAMA_")
            {
                cmd.env_remove(name);
            }
        }
        if model_alias == models::COZY_QWEN {
            crate::identity::configure(cmd.as_std_mut(), &model_path)?;
        }
        match cfg.backend {
            crate::config::Backend::Cpu => {
                cmd.args(["-ngl", "0"]);
            }
            crate::config::Backend::Auto => {
                // Qwen4 on CPU decodes at 0.3 tok/s; Metal offload reaches 3.8 tok/s.
                // ngl 99 keeps the MoE experts on CPU while attention/router go to GPU.
                if model_alias == models::COZY_QWEN {
                    cmd.args(["-ngl", "99"]);
                }
            }
            crate::config::Backend::Metal => {
                cmd.args(["-ngl", "99"]);
            }
            _ => anyhow::bail!("gunakan auto, metal, atau cpu"),
        }
        cmd.args(["--offline", "--alias", model_alias, "--api-key", &key])
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .arg("--model")
            .arg(&model_path)
            .arg("--ctx-size")
            .arg(cfg.context.to_string())
            .arg("--parallel")
            .arg("1")
            .arg("--metrics")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        tracing::info!(
            "spawn llama-server port={port} model={}",
            model_path.display()
        );
        let child = cmd
            .spawn()
            .map_err(|e| anyhow::anyhow!("gagal spawn {bin:?}: {e}"))?;
        let mut sup = Supervisor {
            key,
            child,
            port,
            model_path,
        };

        // startup bound: 120s
        let deadline = tokio::time::Instant::now() + Duration::from_secs(120);
        while tokio::time::Instant::now() < deadline {
            if sup.healthy().await && sup.child.try_wait()?.is_none() {
                return Ok(sup);
            }
            if let Ok(Some(status)) = sup.child.try_wait() {
                anyhow::bail!("llama-server keluar saat startup: {status}");
            }
            sleep(Duration::from_millis(500)).await;
        }
        let _ = sup.child.kill().await;
        anyhow::bail!("llama-server tidak sehat dalam 120 detik")
    }

    pub async fn healthy(&mut self) -> bool {
        let url = format!("http://127.0.0.1:{}/health", self.port);
        if !matches!(self.child.try_wait(), Ok(None)) {
            return false;
        }
        let Ok(client) = client() else { return false };
        match client.get(&url).bearer_auth(&self.key).send().await {
            Ok(r) => r.status().is_success(),
            Err(_) => false,
        }
    }

    pub async fn stop(&mut self) -> anyhow::Result<()> {
        // graceful: SIGTERM via kill (tokio Child::kill is SIGKILL on unix)
        // M1: kill_on_drop covers abnormal; clean path sends SIGTERM
        #[cfg(unix)]
        {
            if let Some(id) = self.child.id() {
                unsafe {
                    libc::kill(id as i32, libc::SIGTERM);
                }
            }
        }
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while tokio::time::Instant::now() < deadline {
            if self.child.try_wait()?.is_some() {
                return Ok(());
            }
            sleep(Duration::from_millis(200)).await;
        }
        self.child.kill().await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn port_check_works() {
        // port 0 is wildcard; use a bound port instead
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let bound = listener.local_addr().unwrap().port();
        assert!(!port_is_free(bound).await, "port terpakai harus terdeteksi");
    }

    #[tokio::test]
    async fn pick_port_finds_free() {
        let p = pick_port(30000, 30100).await.unwrap();
        assert!((30000..30100).contains(&p));
    }

    #[test]
    fn llama_server_bin_exists_or_falls_back() {
        let b = llama_server_bin();
        assert!(!b.as_os_str().is_empty());
    }
}

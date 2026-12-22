//! Chat: local mode via llama-server supervisor. Cloud/hybrid arrive in M2/M3.

use crate::config::Config;
use crate::supervisor::Supervisor;
use std::time::Duration;

pub fn cmd_chat(
    mode: &str,
    model: Option<&str>,
    profile: Option<&str>,
    explain_route: bool,
    prompt: &str,
) -> anyhow::Result<()> {
    let cfg = Config::current()?;
    match mode {
        "local" => {}
        "cloud" | "hybrid" => {
            anyhow::ensure!(model.is_none(), "--model hanya untuk local");
            if crate::cloud::chat(&cfg, profile, prompt, mode == "hybrid", explain_route)? {
                return Ok(());
            }
            anyhow::ensure!(mode == "hybrid", "cloud ditolak");
        }
        _ => anyhow::bail!("mode tidak dikenal"),
    }
    if explain_route {
        println!("local");
        return Ok(());
    }
    chat_local(&cfg, model, prompt)
}

fn chat_local(cfg: &Config, model: Option<&str>, prompt: &str) -> anyhow::Result<()> {
    let alias = model.unwrap_or(&cfg.local.model);
    tokio::runtime::Runtime::new()?.block_on(async {
        tokio::select! {
            _=crate::server::terminate()=>anyhow::bail!("dibatalkan"),
            _=tokio::signal::ctrl_c()=>anyhow::bail!("dibatalkan"),
            result=tokio::time::timeout(Duration::from_secs(cfg.reasoning.timeout_seconds),async {
                let port=crate::supervisor::pick_port(18100,18200).await?;
                let mut sup=Supervisor::start(alias,port,&cfg.local).await?;
                let answer=chat_once(&mut sup,prompt,Duration::from_secs(cfg.reasoning.timeout_seconds.max(300))).await;
                sup.stop().await?;
                answer
            })=>result?
        }
    })
}

async fn chat_once(sup: &mut Supervisor, prompt: &str, timeout: Duration) -> anyhow::Result<()> {
    let url = format!("http://127.0.0.1:{}/v1/chat/completions", sup.port);
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": prompt}],
        "stream": false
    });
    let client = crate::supervisor::client()?;
    let resp = client
        .post(&url)
        .bearer_auth(&sup.key)
        .json(&body)
        .timeout(timeout)
        .send()
        .await?;
    if !resp.status().is_success() {
        let status = resp.status();

        anyhow::bail!("llama-server {status}");
    }
    let v: serde_json::Value = resp.json().await?;
    let content = v
        .pointer("/choices/0/message/content")
        .and_then(|c| c.as_str())
        .ok_or_else(|| anyhow::anyhow!("respons kosong"))?;
    println!("{content}");
    Ok(())
}

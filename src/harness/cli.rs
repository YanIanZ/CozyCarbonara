//! CozyHarness CLI entrypoint: start the local model supervisor, run the
//! bounded agent loop over the workspace, and print the grounded answer.
//! The fast chat path is untouched; this command is opt-in per invocation.

use crate::config::Config;
use crate::supervisor::Supervisor;
use std::path::Path;
use std::time::Duration;

pub fn run(workspace: std::path::PathBuf, model: Option<&str>, prompt: &str) -> anyhow::Result<()> {
    let cfg = Config::current()?;
    let alias = model
        .map(|s| s.to_string())
        .unwrap_or_else(|| cfg.local.model.clone());
    let workspace = workspace
        .canonicalize()
        .map_err(|e| anyhow::anyhow!("workspace '{workspace:?}' tidak dapat diselesaikan: {e}"))?;
    let session_dir = std::env::temp_dir().join("cozy-harness-sessions");
    let budget = crate::harness::core::Budget {
        max_tool_calls: cfg.reasoning.max_tool_calls,
        max_iterations: cfg.reasoning.max_tool_calls.saturating_mul(2).max(8),
        max_duration: Duration::from_secs(cfg.reasoning.timeout_seconds.max(120)),
        max_retries: cfg.reasoning.max_attempts.max(1),
    };
    tokio::runtime::Runtime::new()?.block_on(run_async(
        &workspace,
        &alias,
        prompt,
        &session_dir,
        budget,
    ))
}

async fn run_async(
    workspace: &Path,
    alias: &str,
    prompt: &str,
    session_dir: &Path,
    budget: crate::harness::core::Budget,
) -> anyhow::Result<()> {
    let port = crate::supervisor::pick_port(18100, 18200).await?;
    let local_cfg = Config::current()?.local;
    let mut sup = tokio::select! {
        signal = tokio::signal::ctrl_c() => {
            signal?;
            anyhow::bail!("dibatalkan");
        }
        result = Supervisor::start(alias, port, &local_cfg) => result?,
    };
    let result = drive_agent(workspace, &mut sup, prompt, session_dir, budget).await;
    sup.stop().await?;
    result
}

async fn drive_agent(
    workspace: &Path,
    sup: &mut Supervisor,
    prompt: &str,
    session_dir: &Path,
    budget: crate::harness::core::Budget,
) -> anyhow::Result<()> {
    let mut run = crate::harness::agent::AgentRun::new(prompt, workspace, session_dir)?;
    run.budget = budget;
    run.registry = crate::harness::default_registry(workspace);
    let mut adapter = crate::harness::model::ModelAdapter::new(sup)?;
    let cancellation = run.cancellation();
    let outcome = {
        let execution = run.run(&mut adapter);
        tokio::pin!(execution);
        tokio::select! {
            signal = tokio::signal::ctrl_c() => {
                signal?;
                cancellation.cancel("dibatalkan oleh pengguna");
                execution.await
            }
            result = &mut execution => result,
        }
    }?;
    match outcome {
        crate::harness::agent::RunOutcome::Completed { answer, tool_calls } => {
            println!("{answer}");
            eprintln!("selesai dengan {tool_calls} tool calls");
            Ok(())
        }
        crate::harness::agent::RunOutcome::BudgetExhausted { answer, tool_calls } => {
            println!("{answer}");
            anyhow::bail!("anggaran habis setelah {tool_calls} tool calls")
        }
        crate::harness::agent::RunOutcome::Cancelled { reason } => {
            anyhow::bail!("dibatalkan: {reason}")
        }
        crate::harness::agent::RunOutcome::Failed { error } => anyhow::bail!("{error}"),
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn session_dir_is_under_temp() {
        let dir = std::env::temp_dir().join("cozy-harness-sessions");
        assert!(dir.starts_with(std::env::temp_dir()));
    }
}

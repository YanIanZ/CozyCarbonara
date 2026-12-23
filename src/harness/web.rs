//! Cozy Web agent mode (H6): a loopback-only endpoint that runs the bounded
//! harness loop for one prompt and returns the transcript.
//!
//! Security contract (brief section 13):
//! - The server binds loopback only (enforced in cmd_serve); this endpoint
//!   adds no new bind surface.
//! - The workspace comes from the local config (`agent_workspace`), NEVER
//!   from the request body: a malicious web page must not be able to point
//!   the agent at an arbitrary host directory.
//! - Tool execution stays inside the permission-gated registry: no shell
//!   tool is registered for web runs, so the endpoint cannot become a host
//!   terminal even for a loopback caller.
//! - One run at a time (the server's single-flight slot), budgets clamped
//!   server-side regardless of what the request asks for.

use crate::harness::agent::{AgentRun, RunOutcome};
use crate::harness::core::Budget;
use crate::harness::session::SessionManager;
use crate::harness::tools_fs::register_filesystem_tools;
use crate::harness::tools_git::register_git_tools;
use crate::harness::tools_net::register_net_tools;
use serde_json::json;
use std::time::Duration;

/// Hard ceilings for web-triggered runs. Even a generous config cannot
/// exceed these through the endpoint.
const WEB_MAX_TOOL_CALLS: u32 = 24;
const WEB_MAX_ITERATIONS: u32 = 48;
const WEB_MAX_DURATION_SECS: u64 = 600;

pub fn web_budget(base: &crate::config::ReasoningConfig) -> Budget {
    Budget {
        max_tool_calls: base.max_tool_calls.clamp(1, WEB_MAX_TOOL_CALLS),
        max_iterations: base
            .max_tool_calls
            .saturating_mul(2)
            .clamp(8, WEB_MAX_ITERATIONS),
        max_duration: Duration::from_secs(base.timeout_seconds.clamp(60, WEB_MAX_DURATION_SECS)),
        max_retries: base.max_attempts.max(1),
    }
}

/// Registry for web runs: filesystem + git + network tools only. The shell
/// tool is deliberately NOT registered: a browser-reachable endpoint must
/// never become an unrestricted host terminal (brief honesty/security rule).
pub fn web_registry(workspace: &std::path::Path) -> crate::harness::registry::ToolRegistry {
    let mut reg = crate::harness::registry::ToolRegistry::new(workspace);
    register_filesystem_tools(&mut reg);
    register_git_tools(&mut reg);
    register_net_tools(&mut reg);
    reg
}

/// Resolve the operator-configured workspace before requesting inference.
pub fn configured_workspace(
    cfg: &crate::config::LocalConfig,
) -> Result<std::path::PathBuf, &'static str> {
    let path = cfg
        .agent_workspace
        .as_deref()
        .ok_or("agent mode tidak aktif: set local.agent_workspace di config")?;
    let workspace = std::path::Path::new(path)
        .canonicalize()
        .map_err(|_| "agent_workspace tidak valid")?;
    if !workspace.is_dir() {
        return Err("agent_workspace harus direktori");
    }
    Ok(workspace)
}

/// Run the web agent against the same supervised listener that serves chat.
pub async fn run_agent(
    workspace: &std::path::Path,
    reasoning: &crate::config::ReasoningConfig,
    port: u16,
    key: &str,
    prompt: &str,
) -> anyhow::Result<serde_json::Value> {
    let session_dir = std::env::temp_dir().join("cozy-harness-sessions");
    let mut run = AgentRun::new(prompt, workspace, &session_dir)?;
    run.budget = web_budget(reasoning);
    run.registry = web_registry(workspace);
    let mut adapter = crate::harness::model::ModelAdapter::loopback(port, key, None)?;
    let outcome = run.run(&mut adapter).await?;
    let session_id = run.session.session_id().to_string();
    let records = SessionManager::replay(&session_dir, &session_id)?;
    let transcript: Vec<serde_json::Value> = records
        .iter()
        .filter_map(|r| {
            let kind = r.payload.get("type")?.as_str()?;
            if kind.starts_with("tool_") || kind.starts_with("agent_") || kind == "message_delta" {
                Some(json!({
                    "id": format!("{session_id}:{}", r.seq),
                    "session_id": session_id,
                    "seq": r.seq,
                    "timestamp_ms": r.timestamp_ms,
                    "kind": kind,
                    "payload": r.payload,
                }))
            } else {
                None
            }
        })
        .collect();
    let (answer, status, tool_calls) = match outcome {
        RunOutcome::Completed { answer, tool_calls } => (answer, "completed", tool_calls),
        RunOutcome::BudgetExhausted { answer, tool_calls } => {
            (answer, "budget_exhausted", tool_calls)
        }
        RunOutcome::Cancelled { reason } => (reason, "cancelled", 0),
        RunOutcome::Failed { error } => (error, "failed", 0),
    };
    Ok(json!({
        "session_id": session_id,
        "status": status,
        "answer": answer,
        "tool_calls": tool_calls,
        "transcript": transcript,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn web_budget_is_clamped_below_hard_ceilings() {
        let base = crate::config::ReasoningConfig {
            max_tool_calls: 10_000,
            timeout_seconds: 100_000,
            ..crate::config::ReasoningConfig::default()
        };
        let b = web_budget(&base);
        assert!(b.max_tool_calls <= WEB_MAX_TOOL_CALLS);
        assert!(b.max_iterations <= WEB_MAX_ITERATIONS);
        assert!(b.max_duration <= Duration::from_secs(WEB_MAX_DURATION_SECS));
        assert!(b.max_duration >= Duration::from_secs(60));
    }

    #[test]
    fn workspace_must_be_a_configured_directory() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("fixture.txt");
        std::fs::write(&file, "fixture").unwrap();
        let mut config = crate::config::LocalConfig::default();
        assert!(configured_workspace(&config).is_err());
        config.agent_workspace = Some(file.display().to_string());
        assert!(configured_workspace(&config).is_err());
        config.agent_workspace = Some(dir.path().display().to_string());
        assert_eq!(
            configured_workspace(&config).unwrap(),
            dir.path().canonicalize().unwrap()
        );
    }

    #[test]
    fn web_registry_never_contains_shell() {
        let dir = tempfile::tempdir().unwrap();
        let reg = web_registry(dir.path());
        let names = reg.names();
        assert!(names.contains(&"file_read"));
        assert!(names.contains(&"web_fetch"));
        assert!(!names.contains(&"shell_run"), "no shell over web endpoint");
    }
}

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
use crate::supervisor::Supervisor;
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

/// Run one agent turn for the web endpoint. Returns the reply JSON or an
/// error message; HTTP status mapping stays in server.rs. `cfg` is a snapshot
/// of the server config; the workspace never comes from the request.
pub async fn run_agent(
    cfg: crate::config::Config,
    prompt: &str,
) -> Result<serde_json::Value, String> {
    let prompt = prompt.trim();
    if prompt.is_empty() {
        return Err("prompt wajib diisi".into());
    }
    let Some(workspace) = cfg
        .local
        .agent_workspace
        .clone()
        .map(std::path::PathBuf::from)
    else {
        return Err("agent mode tidak aktif: set local.agent_workspace di config".into());
    };
    let workspace = workspace
        .canonicalize()
        .map_err(|e| format!("agent_workspace tidak valid: {e}"))?;

    let budget = web_budget(&cfg.reasoning);
    let session_dir = std::env::temp_dir().join("cozy-harness-sessions");
    let port = crate::supervisor::pick_port(18100, 18200)
        .await
        .map_err(|e| format!("tidak ada port: {e}"))?;
    let local_cfg = cfg.local.clone();
    let mut sup = Supervisor::start(&local_cfg.model, port, &local_cfg)
        .await
        .map_err(|e| format!("model gagal dimulai: {e}"))?;
    let result = drive(&workspace, &mut sup, prompt, &session_dir, budget).await;
    let _ = sup.stop().await;
    result.map_err(|e| e.to_string())
}

async fn drive(
    workspace: &std::path::Path,
    sup: &mut Supervisor,
    prompt: &str,
    session_dir: &std::path::Path,
    budget: Budget,
) -> anyhow::Result<serde_json::Value> {
    let mut run = AgentRun::new(prompt, workspace, session_dir)?;
    run.budget = budget;
    run.registry = web_registry(workspace);
    let mut adapter = crate::harness::model::ModelAdapter::new(sup);
    let outcome = run.run(&mut adapter).await?;
    let session_id = run.session.session_id().to_string();
    let records = SessionManager::replay(session_dir, &session_id)?;
    let transcript: Vec<serde_json::Value> = records
        .iter()
        .filter_map(|r| {
            let kind = r.payload.get("type")?.as_str()?;
            if kind.starts_with("tool_") || kind.starts_with("agent_") || kind == "message_delta" {
                Some(json!({"seq": r.seq, "kind": kind, "payload": r.payload}))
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
    fn web_registry_never_contains_shell() {
        let dir = tempfile::tempdir().unwrap();
        let reg = web_registry(dir.path());
        let names = reg.names();
        assert!(names.contains(&"file_read"));
        assert!(names.contains(&"web_fetch"));
        assert!(!names.contains(&"shell_run"), "no shell over web endpoint");
    }
}

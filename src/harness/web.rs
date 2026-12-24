//! Cozy Web agent mode (H6): a loopback-only endpoint that runs the bounded
//! harness loop for one prompt with either a JSON transcript or live SSE.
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

use crate::harness::agent::{AgentRun, RunCancellation, RunOutcome};
use crate::harness::core::{Budget, EventKind};
use crate::harness::session::{SessionManager, SessionRecord};
use crate::harness::tools_fs::register_filesystem_tools;
use crate::harness::tools_git::register_git_tools;
use crate::harness::tools_net::register_net_tools;
use axum::response::sse::{Event, KeepAlive, Sse};
use serde_json::{Value, json};
use std::io;
use std::time::Duration;
use tokio::sync::OwnedSemaphorePermit;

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

pub fn create_session_dir() -> io::Result<tempfile::TempDir> {
    let mut builder = tempfile::Builder::new();
    builder.prefix("cozy-web-sessions-");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o700));
    }
    builder.tempdir()
}

pub fn prepare_run(
    workspace: &std::path::Path,
    session_dir: &std::path::Path,
    reasoning: &crate::config::ReasoningConfig,
    prompt: &str,
) -> anyhow::Result<AgentRun<'static>> {
    let mut run = AgentRun::new(prompt, workspace, session_dir)?;
    run.budget = web_budget(reasoning);
    run.registry = web_registry(workspace);
    Ok(run)
}

fn envelope(session_id: &str, record: &SessionRecord) -> Value {
    json!({
        "id": format!("{session_id}:{}", record.seq),
        "session_id": session_id,
        "seq": record.seq,
        "timestamp_ms": record.timestamp_ms,
        "kind": record.payload["type"],
        "payload": record.payload,
    })
}

pub fn replay_events(
    dir: &std::path::Path,
    session_id: &str,
    after: u64,
) -> io::Result<Option<Vec<Value>>> {
    let valid = session_id
        .strip_prefix("ah-")
        .and_then(|id| {
            uuid::Uuid::parse_str(id)
                .ok()
                .map(|uuid| uuid.to_string() == id)
        })
        .unwrap_or(false);
    if !valid {
        return Ok(None);
    }
    let records = SessionManager::replay(dir, session_id)?;
    if records.is_empty() {
        return Ok(None);
    }
    Ok(Some(
        records
            .iter()
            .filter(|record| record.seq > after)
            .map(|record| envelope(session_id, record))
            .collect(),
    ))
}

struct CancelOnDrop(Option<RunCancellation>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if let Some(cancellation) = &self.0 {
            cancellation.cancel("client disconnected");
        }
    }
}

/// The worker retains the inference slot until it has recorded termination.
pub fn stream_run(
    mut run: AgentRun<'static>,
    mut adapter: crate::harness::model::ModelAdapter,
    permit: OwnedSemaphorePermit,
) -> Sse<impl futures::Stream<Item = Result<Event, io::Error>>> {
    let receiver = run.bus.subscribe();
    let cancellation = CancelOnDrop(Some(run.cancellation()));
    tokio::spawn(async move {
        let _permit = permit;
        if let Err(error) = run.run(&mut adapter).await {
            tracing::error!("harness stream failed: {error:#}");
        }
    });

    let events = futures::stream::unfold(Some((receiver, cancellation)), |state| async move {
        let (mut receiver, mut cancellation) = state?;
        match receiver.recv().await {
            Ok(event) => {
                let terminal = matches!(
                    event.kind,
                    EventKind::AgentCompleted { .. }
                        | EventKind::AgentBudgetExhausted { .. }
                        | EventKind::AgentCancelled { .. }
                        | EventKind::AgentFailed { .. }
                );
                let frame = SessionRecord::from_event(&event)
                    .map(|record| {
                        Event::default()
                            .id(event.id)
                            .event(record.payload["type"].as_str().expect("event type"))
                            .data(envelope(&event.session_id, &record).to_string())
                    })
                    .map_err(io::Error::other);
                if terminal {
                    cancellation.0 = None;
                }
                let next = (!terminal && frame.is_ok()).then_some((receiver, cancellation));
                Some((frame, next))
            }
            Err(error) => Some((Err(io::Error::other(error)), None)),
        }
    });
    Sse::new(events).keep_alive(KeepAlive::default())
}

pub async fn run_agent(
    mut run: AgentRun<'_>,
    mut adapter: crate::harness::model::ModelAdapter,
    session_dir: &std::path::Path,
) -> anyhow::Result<Value> {
    let outcome = run.run(&mut adapter).await?;
    let session_id = run.session.session_id();
    let records = SessionManager::replay(session_dir, session_id)?;
    let transcript: Vec<Value> = records
        .iter()
        .filter(|r| {
            r.payload["type"].as_str().is_some_and(|kind| {
                kind.starts_with("tool_") || kind.starts_with("agent_") || kind == "message_delta"
            })
        })
        .map(|record| envelope(session_id, record))
        .collect();
    let (answer, status, tool_calls) = match outcome {
        RunOutcome::Completed { answer, tool_calls } => (answer, "completed", tool_calls),
        RunOutcome::BudgetExhausted { answer, tool_calls } => {
            (answer, "budget_exhausted", tool_calls)
        }
        RunOutcome::Cancelled { reason } => (reason, "cancelled", 0),
        RunOutcome::Failed { error } => (error, "failed", 0),
    };
    let mut reply = json!({
        "session_id": session_id,
        "status": status,
        "answer": answer,
        "tool_calls": tool_calls,
        "transcript": transcript,
    });
    super::security::redact(&mut reply["answer"]);
    Ok(reply)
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

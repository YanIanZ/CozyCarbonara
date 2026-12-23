//! CozyHarness core types: events, tool contracts, and execution budgets.
//! H1 vertical slice. Everything is data-first so the event bus, registry,
//! and agent loop can be tested without a model or a running llama-server.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::time::{Duration, SystemTime};

/// Stable, ordered harness event. Every event carries a session id, a
/// monotonic sequence number, and a timestamp so consumers can deduplicate
/// and reorder after reconnection (brief section 12).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarnessEvent {
    pub id: String,
    pub session_id: String,
    pub seq: u64,
    #[serde(with = "humantime_serde_opt")]
    pub ts: Option<SystemTime>,
    pub kind: EventKind,
}

impl HarnessEvent {
    pub fn new(session_id: &str, seq: u64, kind: EventKind) -> Self {
        Self {
            id: format!("{session_id}:{seq}"),
            session_id: session_id.to_string(),
            seq,
            ts: Some(SystemTime::now()),
            kind,
        }
    }
}

/// Event vocabulary from brief section 12. Variants carry only summaries;
/// private model reasoning never enters the event stream.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EventKind {
    SessionStarted,
    MessageDelta {
        text: String,
    },
    PlanUpdated {
        steps: Vec<String>,
    },
    ToolRequested {
        call_id: String,
        tool: String,
    },
    ToolApprovalRequired {
        call_id: String,
        tool: String,
        reason: String,
    },
    ToolStarted {
        call_id: String,
    },
    ToolOutputDelta {
        call_id: String,
        chunk: String,
    },
    ToolCompleted {
        call_id: String,
        duration_ms: u64,
        summary: String,
    },
    ToolFailed {
        call_id: String,
        error: String,
    },
    /// H5 audit record: one per executed tool call. `args_digest` is a
    /// non-reversible fingerprint for correlation, never the arguments
    /// themselves (they may carry secrets even after redaction).
    ToolAudited {
        tool: String,
        ok: bool,
        duration_ms: u64,
        args_digest: String,
    },
    ArtifactCreated {
        path: String,
    },
    TaskUpdated {
        state: String,
    },
    CheckpointSaved {
        marker: String,
    },
    AgentCompleted {
        summary: String,
    },
    AgentBudgetExhausted {
        summary: String,
    },
    AgentCancelled {
        reason: String,
    },
    AgentFailed {
        error: String,
    },
}

/// A tool's self-describing contract. The registry refuses registration
/// without an input schema, permission class, and declared side effects
/// (brief section 8: "All tools must declare..." requirements).
#[derive(Debug, Clone)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// JSON Schema for arguments, validated before execution.
    pub input_schema: Value,
    /// JSON Schema of the returned value, used for validation in tests.
    pub output_schema: Value,
    pub permission: PermissionClass,
    pub side_effects: SideEffects,
    pub timeout: Duration,
    /// Whether the tool supports cooperative cancellation mid-run.
    pub cancellable: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionClass {
    /// Read-only within the sandboxed workspace.
    ReadOnly,
    /// Writes confined to the authorized workspace.
    WorkspaceWrite,
    /// Anything reaching outside the workspace, network, or host.
    Escalated,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SideEffects {
    pub filesystem: bool,
    pub network: bool,
    pub process: bool,
}

/// Execution budget for one agent run (brief section 6). Zero-valued fields
/// mean "unbounded" and are clamped to hard ceilings by the loop.
#[derive(Debug, Clone)]
pub struct Budget {
    pub max_tool_calls: u32,
    pub max_iterations: u32,
    pub max_duration: Duration,
    pub max_retries: u32,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            max_tool_calls: 8,
            max_iterations: 16,
            max_duration: Duration::from_secs(120),
            max_retries: 2,
        }
    }
}

/// Outcome of one tool invocation, kept small enough to feed back as JSON.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolOutcome {
    pub ok: bool,
    /// Sanitized result body; large outputs are truncated by the runner.
    pub content: Value,
    /// Human-facing one-liner for the activity timeline.
    pub summary: String,
}

/// Schema validation for tool arguments. Uses the structural checks that
/// matter for safety (object shape, required keys, type of each declared
/// property) without pulling a full JSON-Schema engine into the runtime.
pub fn validate_args(spec: &ToolSpec, args: &Value) -> Result<(), String> {
    let Some(required) = spec.input_schema.get("required").and_then(|r| r.as_array()) else {
        return Ok(());
    };
    let Some(obj) = args.as_object() else {
        return Err("arguments bukan objek".into());
    };
    for key in required.iter().filter_map(|k| k.as_str()) {
        if !obj.contains_key(key) {
            return Err(format!("argumen wajib '{key}' hilang"));
        }
    }
    if let Some(props) = spec
        .input_schema
        .get("properties")
        .and_then(|p| p.as_object())
    {
        for (key, schema) in props {
            let Some(val) = obj.get(key) else { continue };
            let want = schema.get("type").and_then(|t| t.as_str());
            let ok = match want {
                Some("string") => val.is_string(),
                Some("integer") => val.is_i64() || val.is_u64(),
                Some("number") => val.is_number(),
                Some("boolean") => val.is_boolean(),
                Some("array") => val.is_array(),
                Some("object") => val.is_object(),
                _ => true,
            };
            if !ok {
                return Err(format!("argumen '{key}' harus {want:?}"));
            }
        }
    }
    Ok(())
}

mod humantime_serde_opt {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::time::{Duration, SystemTime};

    pub fn serialize<S: Serializer>(t: &Option<SystemTime>, s: S) -> Result<S::Ok, S::Error> {
        match t {
            Some(t) => t
                .duration_since(SystemTime::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0)
                .serialize(s),
            None => s.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<SystemTime>, D::Error> {
        let millis: Option<u64> = Option::deserialize(d)?;
        Ok(millis.map(|m| SystemTime::UNIX_EPOCH + Duration::from_millis(m)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn spec() -> ToolSpec {
        ToolSpec {
            name: "file_read".into(),
            description: "read".into(),
            input_schema: json!({
                "type": "object",
                "required": ["path"],
                "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}}
            }),
            output_schema: json!({"type": "object"}),
            permission: PermissionClass::ReadOnly,
            side_effects: SideEffects::default(),
            timeout: Duration::from_secs(10),
            cancellable: true,
        }
    }

    #[test]
    fn event_ordering_fields_present() {
        let e = HarnessEvent::new("s1", 7, EventKind::SessionStarted);
        assert_eq!(e.seq, 7);
        assert_eq!(e.session_id, "s1");
        assert!(e.ts.is_some());
        assert!(!e.id.is_empty());
    }

    #[test]
    fn event_serializes_tagged() {
        let e = HarnessEvent::new(
            "s1",
            1,
            EventKind::ToolCompleted {
                call_id: "c1".into(),
                duration_ms: 12,
                summary: "ok".into(),
            },
        );
        let v = serde_json::to_value(&e).unwrap();
        assert_eq!(v["kind"]["type"], "tool_completed");
        assert_eq!(v["seq"], 1);
    }

    #[test]
    fn validate_args_accepts_and_rejects() {
        let s = spec();
        assert!(validate_args(&s, &json!({"path": "a.rs"})).is_ok());
        assert!(validate_args(&s, &json!({"path": "a.rs", "offset": 3})).is_ok());
        assert!(validate_args(&s, &json!({})).is_err());
        assert!(validate_args(&s, &json!({"path": 3})).is_err());
        assert!(validate_args(&s, &json!("not-object")).is_err());
    }

    #[test]
    fn budget_default_matches_brief() {
        let b = Budget::default();
        assert_eq!(b.max_tool_calls, 8);
        assert_eq!(b.max_retries, 2);
    }
}

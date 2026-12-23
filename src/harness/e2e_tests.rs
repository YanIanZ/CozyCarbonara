//! E2E test for the CozyHarness agent loop (runs inside the binary crate
//! so `crate::harness` resolves).
//!
//! A scripted ModelClient plays the model: it requests one real tool call,
//! ingests the tool result, then answers. Verifies the full path
//! loop -> registry -> permission -> tool -> events. The HTTP/llama-server
//! layer of the real adapter is NOT covered here, and CozyQwen native
//! tool-calling remains unverified against real weights (honesty rule).

use serde_json::{Value, json};
use std::time::Duration;

/// Scripted model backend implementing ModelClient directly: first call
/// emits the given tool_calls, every later call returns a final answer.
/// No HTTP involved -- the loop/registry/permission/tool path is the unit
/// under test; real CozyQwen tool-calling stays unverified by design
/// (brief honesty rule).
pub struct ScriptedModel {
    pub calls: Vec<Value>,
    pub turns: std::cell::RefCell<usize>,
}

impl crate::harness::model::ModelClient for ScriptedModel {
    fn complete(
        &mut self,
        _messages: &[Value],
        _tools: &Value,
        _timeout: Duration,
    ) -> impl std::future::Future<Output = anyhow::Result<crate::harness::model::Completion>> + Send
    {
        let turn = {
            let mut t = self.turns.borrow_mut();
            *t += 1;
            *t
        };
        async move {
            if turn == 1 && !self.calls.is_empty() {
                Ok(crate::harness::model::Completion {
                    text: String::new(),
                    tool_calls: crate::harness::model::ToolCallParse::Calls(
                        self.calls
                            .iter()
                            .filter_map(|c| {
                                let name = c["function"]["name"].as_str()?.to_string();
                                let args = c["function"]["arguments"].as_str().unwrap_or("{}");
                                Some(crate::harness::model::ParsedToolCall {
                                    id: c["id"].as_str().unwrap_or_default().to_string(),
                                    name,
                                    arguments: serde_json::from_str(args).ok()?,
                                })
                            })
                            .collect(),
                    ),
                    finish_reason: "tool_calls".into(),
                    prompt_tokens: 20,
                    completion_tokens: 8,
                })
            } else {
                Ok(crate::harness::model::Completion {
                    text: "Selesai. File terbaca.".into(),
                    tool_calls: crate::harness::model::ToolCallParse::None,
                    finish_reason: "stop".into(),
                    prompt_tokens: 10,
                    completion_tokens: 5,
                })
            }
        }
    }
}

#[tokio::test]
async fn full_loop_tool_call_then_answer() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_path_buf();
    std::fs::write(root.join("note.txt"), "isi catatan").unwrap();

    let mut model = ScriptedModel {
        calls: vec![json!({
            "id": "call_1", "type": "function",
            "function": {"name": "file_read", "arguments": "{\"path\": \"note.txt\"}"}
        })],
        turns: std::cell::RefCell::new(0),
    };
    let session_dir = tempfile::tempdir().unwrap();
    let mut run =
        crate::harness::agent::AgentRun::new("baca note.txt", &root, session_dir.path()).unwrap();
    run.registry = crate::harness::default_registry(&root);
    let outcome = run.run(&mut model).await.unwrap();

    match outcome {
        crate::harness::agent::RunOutcome::Completed { answer, tool_calls } => {
            assert_eq!(tool_calls, 1, "exactly one tool call");
            assert!(answer.contains("Selesai"), "final answer: {answer}");
        }
        other => panic!("expected Completed, got {other:?}"),
    }

    // H5 audit trail: the executed call produced one durable ToolAudited
    // record, and secrets injected into tool output would be redacted on
    // disk by SessionManager::append (covered in session tests).
    let session_id = run.session.session_id().to_string();
    let records =
        crate::harness::session::SessionManager::replay(session_dir.path(), &session_id).unwrap();
    let audited: Vec<_> = records
        .iter()
        .filter(|r| r.payload.get("type").and_then(|t| t.as_str()) == Some("tool_audited"))
        .collect();
    assert_eq!(audited.len(), 1, "one audit record: {audited:?}");
    assert_eq!(audited[0].payload["tool"], "file_read");
    assert_eq!(audited[0].payload["ok"], true);
    assert!(
        audited[0].payload["args_digest"]
            .as_str()
            .map(|d| d.len() == 16)
            .unwrap_or(false),
        "16-hex args digest present"
    );
}

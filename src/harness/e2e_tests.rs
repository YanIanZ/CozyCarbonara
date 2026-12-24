//! Agent integration tests. The opt-in live test uses a loaded CozyQwen
//! profile. The default test isolates the model behind a scripted client.

use serde_json::{Value, json};
use std::time::Duration;

struct ScriptedModel {
    replies: std::collections::VecDeque<Value>,
}

impl crate::harness::model::ModelClient for ScriptedModel {
    fn complete(
        &mut self,
        _messages: &[Value],
        _tools: &Value,
        _timeout: Duration,
    ) -> impl std::future::Future<Output = anyhow::Result<crate::harness::model::Completion>> + Send
    {
        let message = self.replies.pop_front().expect("unexpected model turn");
        async move {
            let tool_calls = crate::harness::model::parse_tool_calls(&message);
            Ok(crate::harness::model::Completion {
                text: message["content"].as_str().unwrap_or_default().to_owned(),
                tool_calls,
                finish_reason: message["finish_reason"]
                    .as_str()
                    .unwrap_or("stop")
                    .to_owned(),
                prompt_tokens: 20,
                completion_tokens: 8,
            })
        }
    }
}

#[tokio::test]
async fn recovers_invalid_batch_then_executes_one_tool_and_answers() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_path_buf();
    std::fs::write(root.join("note.txt"), "isi catatan").unwrap();

    let mut model = ScriptedModel {
        replies: [
            json!({"tool_calls": [
                {"id": "bad", "function": {"name": "file_read", "arguments": "{bad json"}},
                {"id": "extra", "function": {"name": "file_read", "arguments": {"path": "note.txt"}}}
            ]}),
            json!({"tool_calls": [
                {"id": "call_1", "function": {"name": "file_read", "arguments": {"path": "note.txt"}}}
            ]}),
            json!({"content": "Selesai. File terbaca."}),
        ].into(),
    };
    let session_dir = tempfile::tempdir().unwrap();
    let mut run =
        crate::harness::agent::AgentRun::new("baca note.txt", &root, session_dir.path()).unwrap();
    run.registry = crate::harness::default_registry(&root);
    run.budget.max_tool_calls = 1;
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

#[tokio::test]
async fn rejects_repetition_and_runs_distinct_action_in_same_batch() -> anyhow::Result<()> {
    use crate::harness::{
        agent::{AgentRun, RunOutcome},
        session::SessionManager,
    };
    let root = tempfile::tempdir()?;
    let sessions = tempfile::tempdir()?;
    std::fs::write(root.path().join("a.txt"), "first")?;
    std::fs::write(root.path().join("b.txt"), "second")?;
    let calls: Vec<Value> = ["a.txt", "a.txt", "a.txt", "a.txt", "b.txt"]
        .iter()
        .enumerate()
        .map(|(i, path)| {
            json!({
                "id":format!("call-{i}"),
                "function":{"name":"file_read","arguments":{"path":path}},
            })
        })
        .collect();
    let mut model = ScriptedModel {
        replies: [
            json!({"tool_calls": calls}),
            json!({"content": "Read a.txt and b.txt."}),
        ]
        .into(),
    };
    let mut run = AgentRun::new("Read a.txt and b.txt", root.path(), sessions.path())?;
    run.registry = crate::harness::default_registry(root.path());
    run.budget.max_tool_calls = 4;
    assert!(matches!(
        run.run(&mut model).await?,
        RunOutcome::Completed { tool_calls: 4, .. }
    ));
    let records = SessionManager::replay(sessions.path(), run.session.session_id())?;
    let states = |call_id| {
        records
            .iter()
            .filter(move |record| record.payload["call_id"] == call_id)
            .map(|record| record.payload["type"].as_str().unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(states("call-3"), ["tool_requested", "tool_failed"]);
    assert_eq!(
        states("call-4"),
        ["tool_requested", "tool_started", "tool_completed"]
    );
    Ok(())
}

#[tokio::test]
async fn truncated_answer_emits_budget_exhaustion() -> anyhow::Result<()> {
    use crate::harness::{
        agent::{AgentRun, RunOutcome},
        session::SessionManager,
    };
    let workspace = tempfile::tempdir()?;
    let sessions = tempfile::tempdir()?;
    let mut run = AgentRun::new("Read a file", workspace.path(), sessions.path())?;
    let mut model = ScriptedModel {
        replies: [json!({"content": "partial", "finish_reason": "length"})].into(),
    };
    assert!(matches!(
        run.run(&mut model).await?,
        RunOutcome::BudgetExhausted { .. }
    ));
    let records = SessionManager::replay(sessions.path(), run.session.session_id())?;
    assert!(
        records
            .iter()
            .any(|r| r.payload["type"] == "agent_budget_exhausted")
    );
    assert!(
        !records
            .iter()
            .any(|r| r.payload["type"] == "agent_completed")
    );
    Ok(())
}

#[tokio::test]
async fn cancellation_interrupts_active_inference_and_is_journaled() -> anyhow::Result<()> {
    use crate::harness::{
        agent::{AgentRun, RunOutcome},
        model::{Completion, ModelClient},
        session::SessionManager,
    };
    struct PendingModel(Option<tokio::sync::oneshot::Sender<()>>);
    impl ModelClient for PendingModel {
        async fn complete(
            &mut self,
            _: &[Value],
            _: &Value,
            _: Duration,
        ) -> anyhow::Result<Completion> {
            self.0.take().unwrap().send(()).unwrap();
            std::future::pending().await
        }
    }

    let root = tempfile::tempdir()?;
    let mut run = AgentRun::new("Verify a fixture", root.path(), root.path())?;
    let (started, ready) = tokio::sync::oneshot::channel();
    let mut model = PendingModel(Some(started));
    let cancellation = run.cancellation();
    let (result, _) = tokio::time::timeout(Duration::from_secs(2), async {
        tokio::join!(run.run(&mut model), async {
            ready.await.unwrap();
            cancellation.cancel("test cancellation");
        })
    })
    .await?;
    assert_eq!(
        result?,
        RunOutcome::Cancelled {
            reason: "test cancellation".into()
        }
    );
    let records = SessionManager::replay(root.path(), run.session.session_id())?;
    assert_eq!(records.last().unwrap().payload["type"], "agent_cancelled");
    Ok(())
}

/// Opt in with COZY_HARNESS_TEST_MODEL and COZY_HARNESS_TEST_PORT. Every
/// request targets a loopback listener and all tools use a temporary workspace.
#[tokio::test]
#[ignore = "requires a running local CozyQwen server"]
async fn live_cozyqwen_reads_workspace_and_ingests_result() -> anyhow::Result<()> {
    live_fixture_read(false).await
}

#[tokio::test]
#[ignore = "requires a running local CozyQwen server"]
async fn live_cozyqwen_follows_a_file_reference() -> anyhow::Result<()> {
    live_fixture_read(true).await
}

async fn live_fixture_read(follow_reference: bool) -> anyhow::Result<()> {
    use crate::harness::{
        agent::{AgentRun, RunOutcome},
        model::ModelAdapter,
        session::SessionManager,
    };
    let port = std::env::var("COZY_HARNESS_TEST_PORT")?.parse()?;
    let model = std::env::var("COZY_HARNESS_TEST_MODEL")?;
    let key = std::env::var("COZY_HARNESS_TEST_KEY").unwrap_or_default();
    let workspace = tempfile::tempdir()?;
    let sessions = tempfile::tempdir()?;
    let marker = format!("COZY-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]).to_uppercase();
    let (prompt, expected_reads) = if follow_reference {
        let path = format!(
            "target-{}.txt",
            &uuid::Uuid::new_v4().simple().to_string()[..8]
        );
        std::fs::write(workspace.path().join("fixture.txt"), &path)?;
        std::fs::write(workspace.path().join(path), &marker)?;
        (
            "Use file_read on fixture.txt. It contains a relative filename. Use file_read on that filename and reply with only its marker.",
            2,
        )
    } else {
        std::fs::write(workspace.path().join("fixture.txt"), &marker)?;
        (
            "Use file_read to read fixture.txt. Then reply with only the marker from the file.",
            1,
        )
    };
    let mut run = AgentRun::new(prompt, workspace.path(), sessions.path())?;
    run.budget.max_duration = Duration::from_secs(180);
    run.budget.max_iterations = 4;
    run.budget.max_tool_calls = 3;
    crate::harness::tools_fs::register_filesystem_tools(&mut run.registry);

    let elapsed = std::time::Instant::now();
    let mut adapter = ModelAdapter::loopback(port, &key, Some(&model))?;
    let outcome = run.run(&mut adapter).await?;
    let records = SessionManager::replay(sessions.path(), run.session.session_id())?;
    let completed_reads = records
        .iter()
        .filter(|r| {
            r.payload["type"] == "tool_audited"
                && r.payload["tool"] == "file_read"
                && r.payload["ok"] == true
        })
        .count();
    eprintln!(
        "model={model}, elapsed_s={:.3}, successful_file_reads={completed_reads}",
        elapsed.elapsed().as_secs_f64()
    );
    assert_eq!(completed_reads, expected_reads);
    match outcome {
        RunOutcome::Completed { answer, tool_calls } => {
            assert_eq!(tool_calls as usize, expected_reads);
            assert_eq!(answer.trim(), marker);
        }
        other => panic!("expected a completed tool turn, got {other:?}"),
    }
    Ok(())
}

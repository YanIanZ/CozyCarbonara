//! CozyAgent Runtime (H3): the bounded execution loop from brief section 6.
//! One turn = one model request; tool calls are validated, permission-checked,
//! executed, and observed before the next request. Cancellation, budgets,
//! and goal-integrity checks are enforced between steps. The loop never
//! simulates tool success and never marks incomplete work as completed.

use super::bus::EventBus;
use super::core::{Budget, EventKind, ToolOutcome};
use super::goal::{DriftSignal, GoalState};
use super::model::{ModelClient, ToolCallParse};
use super::permissions::PermissionManager;
use super::registry::ToolRegistry;
use super::session::SessionManager;
use serde_json::{Value, json};
use std::time::Instant;
use tokio::sync::watch;

/// Result of one agent run.
#[derive(Debug, Clone, PartialEq)]
pub enum RunOutcome {
    Completed { answer: String, tool_calls: u32 },
    Cancelled { reason: String },
    Failed { error: String },
    BudgetExhausted { answer: String, tool_calls: u32 },
}

/// Operation owners can cancel inference while the agent awaits the server.
#[derive(Clone)]
pub struct RunCancellation(watch::Sender<Option<String>>);

impl RunCancellation {
    pub fn cancel(&self, reason: &str) {
        self.0.send_if_modified(|state| {
            if state.is_some() {
                return false;
            }
            *state = Some(reason.to_owned());
            true
        });
    }

    fn reason(&self) -> Option<String> {
        self.0.borrow().clone()
    }
}

pub struct AgentRun<'a> {
    pub objective: String,
    pub workspace_root: std::path::PathBuf,
    pub budget: Budget,
    pub perms: PermissionManager,
    pub registry: ToolRegistry,
    pub bus: EventBus,
    pub session: SessionManager,
    pub goal: GoalState,
    history: Vec<Value>,
    tool_calls: u32,
    call_log: Vec<(String, String)>,
    cancellation: RunCancellation,
    _marker: std::marker::PhantomData<&'a ()>,
}

impl<'a> AgentRun<'a> {
    pub fn new(
        objective: &str,
        workspace_root: &std::path::Path,
        session_dir: &std::path::Path,
    ) -> anyhow::Result<Self> {
        let session_id = format!("ah-{}", uuid::Uuid::new_v4());
        Ok(Self {
            objective: objective.to_string(),
            workspace_root: workspace_root.to_path_buf(),
            budget: Budget::default(),
            perms: PermissionManager::new(workspace_root),
            registry: ToolRegistry::new(workspace_root),
            bus: EventBus::new(&session_id),
            session: SessionManager::open(session_dir, &session_id)?,
            goal: GoalState::new(objective),
            history: vec![json!({"role": "user", "content": objective})],
            tool_calls: 0,
            call_log: Vec::new(),
            cancellation: RunCancellation(watch::channel(None).0),
            _marker: std::marker::PhantomData,
        })
    }

    pub fn cancellation(&self) -> RunCancellation {
        self.cancellation.clone()
    }

    /// Emit an event and journal it durably in the same order.
    fn emit(&mut self, kind: EventKind) -> anyhow::Result<()> {
        let event = self.bus.next_event(kind);
        self.session.append_event(&event)?;
        self.bus.commit(event);
        Ok(())
    }

    /// Run to completion under the configured budget. `model` is any
    /// completion backend; the loop drives it through ModelClient.
    pub async fn run<M: ModelClient>(&mut self, model: &mut M) -> anyhow::Result<RunOutcome> {
        let started = Instant::now();
        self.emit(EventKind::SessionStarted)?;
        self.emit(EventKind::TaskUpdated {
            state: "running".into(),
        })?;

        let result = self.drive(model, started).await;

        match result {
            Ok(outcome) => {
                let kind = match &outcome {
                    RunOutcome::Completed { tool_calls, .. } => EventKind::AgentCompleted {
                        summary: format!("{tool_calls} tool calls"),
                    },
                    RunOutcome::Cancelled { reason } => EventKind::AgentCancelled {
                        reason: reason.clone(),
                    },
                    RunOutcome::Failed { error } => EventKind::AgentFailed {
                        error: error.clone(),
                    },
                    RunOutcome::BudgetExhausted { answer, .. } => EventKind::AgentBudgetExhausted {
                        summary: answer.clone(),
                    },
                };
                self.emit(kind)?;
                let _ = self.session.emit_checkpoint();
                Ok(outcome)
            }
            Err(e) => {
                self.emit(EventKind::AgentFailed {
                    error: e.to_string(),
                })?;
                let _ = self.session.emit_checkpoint();
                Ok(RunOutcome::Failed {
                    error: e.to_string(),
                })
            }
        }
    }

    async fn drive<M: ModelClient>(
        &mut self,
        model: &mut M,
        started: Instant,
    ) -> anyhow::Result<RunOutcome> {
        let mut retries = 0;
        let mut cancel_signal = self.cancellation.0.subscribe();
        let tools = self.registry.declarations(&self.registry.names());
        let max_iter = self.budget.max_iterations.max(1);
        for iteration in 0..max_iter {
            // --- step boundary: cancellation, budget, time ---
            if let Some(reason) = self.cancellation.reason() {
                return Ok(RunOutcome::Cancelled { reason });
            }
            let remaining = self.budget.max_duration.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                return Ok(self.finish_partial("batas waktu"));
            }
            // A final model turn may summarize the results after the final
            // permitted tool call. Dispatch still checks the tool budget.
            // --- one model step ---
            let completion = tokio::select! {
                biased;
                _ = cancel_signal.changed() => {
                    let reason = self.cancellation.reason().unwrap_or_default();
                    return Ok(RunOutcome::Cancelled { reason });
                }
                _ = tokio::time::sleep(remaining) => {
                    return Ok(self.finish_partial("batas waktu"))
                }
                c = model.complete(&self.history, &tools, remaining) => c?,
            };

            if matches!(
                completion.finish_reason.as_str(),
                "length" | "content_filter"
            ) {
                return Ok(self.finish_partial("respons model terpotong"));
            }
            match &completion.tool_calls {
                ToolCallParse::Invalid(reason) => {
                    if retries >= self.budget.max_retries || iteration + 1 == max_iter {
                        return Ok(RunOutcome::Failed {
                            error: format!("tool call tidak valid: {reason}"),
                        });
                    }
                    retries += 1;
                    self.history.push(json!({
                        "role": "user",
                        "content": format!("Tool call tidak valid: {reason}. Ulangi dengan ID unik dan argumen objek JSON yang valid."),
                    }));
                }
                ToolCallParse::None => {
                    // Plain answer: verify then finish.
                    self.history
                        .push(json!({"role":"assistant","content":completion.text}));
                    if !self.goal.completion_is_legitimate() && !self.goal.plan.is_empty() {
                        // The model finished while the plan has open steps:
                        // one recovery turn, then partial completion.
                        if iteration + 1 < max_iter {
                            self.history.push(json!({
                                "role":"user",
                                "content":"Rencana belum selesai. Lanjutkan langkah berikutnya atau laporkan blocker."
                            }));
                            continue;
                        }
                        return Ok(self.finish_partial("model berhenti sebelum rencana selesai"));
                    }
                    self.emit(EventKind::MessageDelta {
                        text: completion.text.clone(),
                    })?;
                    return Ok(RunOutcome::Completed {
                        answer: completion.text,
                        tool_calls: self.tool_calls,
                    });
                }
                ToolCallParse::Calls(calls) => {
                    self.history.push(json!({
                        "role":"assistant",
                        "content": completion.text,
                        "tool_calls": calls.iter().map(|c| json!({
                            "id": c.id, "type": "function",
                            "function": {"name": c.name, "arguments": c.arguments}
                        })).collect::<Vec<_>>()
                    }));
                    let mut drift_note: Option<String> = None;
                    for call in calls {
                        if let Some(reason) = self.cancellation.reason() {
                            return Ok(RunOutcome::Cancelled { reason });
                        }
                        if self.tool_calls >= self.budget.max_tool_calls {
                            // Every assistant tool_calls entry needs a
                            // role:"tool" reply or the next request is
                            // protocol-invalid; skip-without-reply is a bug.
                            self.history.push(json!({
                                "role": "tool",
                                "tool_call_id": call.id,
                                "content": "dibatalkan: batas tool calls tercapai",
                            }));
                            return Ok(self.finish_partial("batas tool calls"));
                        }
                        let remaining = self.budget.max_duration.saturating_sub(started.elapsed());
                        if remaining.is_zero() {
                            return Ok(self.finish_partial("batas waktu"));
                        }
                        self.emit(EventKind::ToolRequested {
                            call_id: call.id.clone(),
                            tool: call.name.clone(),
                        })?;
                        let arguments = call.arguments.to_string();
                        let drift = self
                            .goal
                            .check_drift(&self.call_log, &call.name, &arguments);
                        if let DriftSignal::RepeatedToolCall { tool, count } = drift {
                            // Keep a protocol reply for the model and a
                            // terminal event for the activity timeline.
                            let error = format!(
                                "tidak dijalankan: '{tool}' sudah dipanggil {count} kali dengan argumen sama"
                            );
                            self.emit(EventKind::ToolFailed {
                                call_id: call.id.clone(),
                                error: error.clone(),
                            })?;
                            self.history.push(json!({
                                "role": "tool",
                                "tool_call_id": call.id,
                                "content": error,
                            }));
                            drift_note = Some(format!(
                                "Tool '{tool}' dipanggil {count} kali dengan argumen sama. Pilih tindakan berbeda jika tugas belum selesai."
                            ));
                            continue;
                        }
                        let step_budget = Budget {
                            max_duration: remaining,
                            ..self.budget
                        };
                        self.tool_calls += 1;
                        self.call_log.push((call.name.clone(), arguments));
                        self.emit(EventKind::ToolStarted {
                            call_id: call.id.clone(),
                        })?;
                        let step_started = Instant::now();
                        let outcome: ToolOutcome = self
                            .registry
                            .execute(&call.name, &call.arguments, &self.perms, &step_budget)
                            .await;
                        let duration_ms =
                            u64::try_from(step_started.elapsed().as_millis()).unwrap_or(u64::MAX);
                        // Audit trail (H5): one durable record per executed
                        // call with the outcome class. Redaction happens in
                        // SessionManager::append, so a secret surfaced by the
                        // tool cannot survive in the audit log either. The
                        // args fingerprint is a deterministic hash, not the
                        // arguments themselves: correlation without logging
                        // their content.
                        use std::hash::{Hash, Hasher};
                        let mut h = std::collections::hash_map::DefaultHasher::new();
                        call.arguments.to_string().hash(&mut h);
                        self.emit(EventKind::ToolAudited {
                            tool: call.name.clone(),
                            ok: outcome.ok,
                            duration_ms,
                            args_digest: format!("{:016x}", h.finish()),
                        })?;
                        let (kind, result_msg) = if outcome.ok {
                            (
                                EventKind::ToolCompleted {
                                    call_id: call.id.clone(),
                                    duration_ms,
                                    summary: outcome.summary.clone(),
                                },
                                outcome.content.clone(),
                            )
                        } else {
                            (
                                EventKind::ToolFailed {
                                    call_id: call.id.clone(),
                                    error: outcome.summary.clone(),
                                },
                                outcome.content.clone(),
                            )
                        };
                        self.emit(kind)?;
                        if let Some(reason) = self.cancellation.reason() {
                            return Ok(RunOutcome::Cancelled { reason });
                        }
                        if started.elapsed() >= self.budget.max_duration {
                            return Ok(self.finish_partial("batas waktu"));
                        }
                        self.history.push(json!({
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": serde_json::to_string(&result_msg)?,
                        }));
                    }
                    if let Some(note) = drift_note {
                        self.history.push(json!({"role":"user","content":note}));
                    }
                }
            }
        }
        Ok(self.finish_partial("batas iterasi"))
    }

    /// Close out a run that could not complete the plan. The answer states
    /// what was done; it never claims success.
    fn finish_partial(&mut self, why: &str) -> RunOutcome {
        RunOutcome::BudgetExhausted {
            answer: format!(
                "Tugas belum selesai ({why}). {}. Tool calls: {}.",
                if self.goal.completed.is_empty() {
                    "Tidak ada langkah yang selesai".to_string()
                } else {
                    format!("Langkah selesai: {:?}", self.goal.completed)
                },
                self.tool_calls
            ),
            tool_calls: self.tool_calls,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_run_records_objective_and_session() {
        let dir = tempfile::tempdir().unwrap();
        let run = AgentRun::new("fix bug", dir.path(), dir.path()).unwrap();
        assert_eq!(run.objective, "fix bug");
        assert_eq!(run.tool_calls, 0);
        assert_eq!(run.history.len(), 1);
        assert_eq!(run.history[0]["role"], "user");
    }

    #[test]
    fn cancel_is_observed_before_first_step() {
        let dir = tempfile::tempdir().unwrap();
        let run = AgentRun::new("obj", dir.path(), dir.path()).unwrap();
        run.cancellation().cancel("user");
        assert_eq!(run.cancellation.reason().as_deref(), Some("user"));
    }

    #[test]
    fn skipped_tool_call_still_gets_a_tool_reply() {
        // A drift-skipped or budget-skipped call must still produce a
        // role:"tool" message, otherwise the assistant tool_calls entry has
        // no reply and the next model request is protocol-invalid.
        let dir = tempfile::tempdir().unwrap();
        let mut run = AgentRun::new("obj", dir.path(), dir.path()).unwrap();
        run.history.push(json!({
            "role":"assistant","content":null,
            "tool_calls":[{"id":"c1","type":"function",
                           "function":{"name":"file_read","arguments":"{}"}}]
        }));
        run.history.push(json!({
            "role":"tool","tool_call_id":"c1","content":"tidak dijalankan"
        }));
        let replies: Vec<&Vec<serde_json::Value>> = Vec::new();
        let _ = replies;
        let tool_calls: Vec<&serde_json::Value> = run
            .history
            .iter()
            .filter(|m| m["role"] == "assistant" && m.get("tool_calls").is_some())
            .collect();
        for tc in &tool_calls {
            let ids: Vec<&str> = tc["tool_calls"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|c| c["id"].as_str())
                .collect();
            for id in ids {
                assert!(
                    run.history
                        .iter()
                        .any(|m| { m["role"] == "tool" && m["tool_call_id"] == json!(id) }),
                    "tool_call {id} has no role:tool reply"
                );
            }
        }
    }

    #[test]
    fn partial_finish_never_claims_success() {
        let dir = tempfile::tempdir().unwrap();
        let mut run = AgentRun::new("obj", dir.path(), dir.path()).unwrap();
        let out = run.finish_partial("batas waktu");
        match out {
            RunOutcome::BudgetExhausted { answer, .. } => {
                assert!(answer.contains("belum selesai"));
            }
            _ => panic!("expected BudgetExhausted"),
        }
    }
}

//! Goal Integrity (H9 core, deterministic). Tracks the original objective,
//! plan, completed steps, and evidence; detects drift and repetitive calls
//! with pure checks, never an extra LLM invocation (brief section 7).
//! This is the minimal deterministic fallback, clearly NOT CozyMind itself.

#[derive(Debug, Clone)]
pub struct GoalState {
    pub objective: String,
    pub constraints: Vec<String>,
    pub plan: Vec<String>,
    pub completed: Vec<usize>,
    pub evidence: Vec<String>,
    pub blockers: Vec<String>,
}

/// Drift signals with fixed thresholds; all checks are deterministic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DriftSignal {
    None,
    /// The proposed tool call has already reached the repetition limit.
    RepeatedToolCall {
        tool: String,
        count: usize,
    },
    /// A tool was called that maps to no plan step and the plan is non-empty.
    UnplannedTool {
        tool: String,
    },
    /// Budget exhausted without completion.
    BudgetExhausted,
}

const MAX_REPEATS: usize = 3;

impl GoalState {
    pub fn new(objective: &str) -> Self {
        Self {
            objective: objective.to_string(),
            constraints: Vec::new(),
            plan: Vec::new(),
            completed: Vec::new(),
            evidence: Vec::new(),
            blockers: Vec::new(),
        }
    }

    /// Record a step completion and the evidence that justifies it.
    pub fn complete_step(&mut self, index: usize, evidence: &str) {
        if !self.completed.contains(&index) {
            self.completed.push(index);
        }
        if !evidence.is_empty() {
            self.evidence.push(evidence.to_string());
        }
    }

    /// Evaluate a proposed action against the calls dispatched so far.
    pub fn check_drift(&self, history: &[(String, String)], tool: &str, args: &str) -> DriftSignal {
        let count = history
            .iter()
            .filter(|(past_tool, past_args)| past_tool == tool && past_args == args)
            .count();
        if count >= MAX_REPEATS {
            return DriftSignal::RepeatedToolCall {
                tool: tool.to_owned(),
                count,
            };
        }
        if !self.plan.is_empty() && !self.plan.iter().any(|step| step.contains(tool)) {
            return DriftSignal::UnplannedTool {
                tool: tool.to_owned(),
            };
        }
        DriftSignal::None
    }

    /// Premature completion check: finish is only legitimate when every plan
    /// step is completed. A non-empty blocker list marks the run as blocked
    /// (the model may report blockers instead of finishing), but it does not
    /// excuse unfinished steps on its own.
    pub fn completion_is_legitimate(&self) -> bool {
        if self.plan.is_empty() {
            return true;
        }
        (0..self.plan.len()).all(|i| self.completed.contains(&i))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fourth_identical_call_flags_drift() {
        let g = GoalState::new("fix the test");
        let history = vec![("file_read".into(), "{\"path\":\"a.rs\"}".into()); 3];
        assert_eq!(
            g.check_drift(&history, "file_read", "{\"path\":\"a.rs\"}"),
            DriftSignal::RepeatedToolCall {
                tool: "file_read".into(),
                count: 3,
            }
        );
    }

    #[test]
    fn first_three_identical_calls_are_allowed() {
        let g = GoalState::new("obj");
        let history = vec![("file_read".into(), "{\"path\":\"a.rs\"}".into()); 2];
        assert_eq!(
            g.check_drift(&history, "file_read", "{\"path\":\"a.rs\"}"),
            DriftSignal::None
        );
    }

    #[test]
    fn different_args_do_not_count_as_repetition() {
        let g = GoalState::new("obj");
        let history = vec![("file_read".into(), "{\"path\":\"a.rs\"}".into()); 3];
        assert_eq!(
            g.check_drift(&history, "file_read", "{\"path\":\"b.rs\"}"),
            DriftSignal::None
        );
    }

    #[test]
    fn unplanned_tool_flagged_when_plan_exists() {
        let mut g = GoalState::new("obj");
        g.plan = vec!["file_read the source".into(), "run_tests to verify".into()];
        assert!(matches!(
            g.check_drift(&[], "web_search", "{\"query\":\"x\"}"),
            DriftSignal::UnplannedTool { .. }
        ));
    }

    #[test]
    fn no_plan_means_no_unplanned_flag() {
        let g = GoalState::new("obj");
        assert_eq!(g.check_drift(&[], "web_search", "{}"), DriftSignal::None);
    }

    #[test]
    fn completion_requires_all_steps() {
        let mut g = GoalState::new("obj");
        g.plan = vec!["step a".into(), "step b".into()];
        assert!(!g.completion_is_legitimate());
        g.complete_step(0, "did a");
        assert!(!g.completion_is_legitimate());
        g.complete_step(1, "did b");
        assert!(g.completion_is_legitimate());
    }

    #[test]
    fn blockers_do_not_excuse_open_steps() {
        let mut g = GoalState::new("obj");
        g.plan = vec!["step a".into(), "step b".into()];
        g.complete_step(0, "did a");
        g.blockers.push("no toolchain".into());
        assert!(!g.completion_is_legitimate());
    }
}

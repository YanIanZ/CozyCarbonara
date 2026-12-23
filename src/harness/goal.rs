//! Goal Integrity (H9 core, deterministic). Tracks the original objective,
//! plan, completed steps, and evidence; detects drift and repetitive calls
//! with pure checks, never an extra LLM invocation (brief section 7).
//! This is the minimal deterministic fallback, clearly NOT CozyMind itself.

use std::collections::HashMap;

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
    /// Same tool+args repeated more than `MAX_REPEATS` times.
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

    /// Pure drift check over the recent call history. `history` is the
    /// sequence of (tool, args-json) pairs already executed this session.
    pub fn check_drift(&self, history: &[(String, String)]) -> DriftSignal {
        // Repetition: exact (tool, args) seen more than MAX_REPEATS times.
        let mut counts: HashMap<(String, String), usize> = HashMap::new();
        for (tool, args) in history {
            let key = (tool.clone(), args.clone());
            let c = counts.entry(key).or_insert(0);
            *c += 1;
            if *c > MAX_REPEATS {
                return DriftSignal::RepeatedToolCall {
                    tool: tool.clone(),
                    count: *c,
                };
            }
        }
        // Unplanned tool: only when a plan exists and the tool is not the
        // terminal reporting step.
        if !self.plan.is_empty() && !history.is_empty() {
            let last = history.last().unwrap();
            let known = self.plan.iter().any(|step| step.contains(&last.0));
            if !known {
                return DriftSignal::UnplannedTool {
                    tool: last.0.clone(),
                };
            }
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
    fn repeats_beyond_threshold_flag_drift() {
        let g = GoalState::new("fix the test");
        let history = vec![
            ("file_read".into(), "{\"path\":\"a.rs\"}".into()),
            ("file_read".into(), "{\"path\":\"a.rs\"}".into()),
            ("file_read".into(), "{\"path\":\"a.rs\"}".into()),
            ("file_read".into(), "{\"path\":\"a.rs\"}".into()),
        ];
        assert!(matches!(
            g.check_drift(&history),
            DriftSignal::RepeatedToolCall { .. }
        ));
    }

    #[test]
    fn three_repeats_are_still_fine() {
        let g = GoalState::new("obj");
        let history: Vec<(String, String)> = (0..3)
            .map(|_| ("file_read".into(), "{\"path\":\"a.rs\"}".into()))
            .collect();
        assert_eq!(g.check_drift(&history), DriftSignal::None);
    }

    #[test]
    fn different_args_do_not_count_as_repetition() {
        let g = GoalState::new("obj");
        let history = (0..5)
            .map(|i| ("file_read".into(), format!("{{\"path\":\"{i}.rs\"}}")))
            .collect::<Vec<_>>();
        assert_eq!(g.check_drift(&history), DriftSignal::None);
    }

    #[test]
    fn unplanned_tool_flagged_when_plan_exists() {
        let mut g = GoalState::new("obj");
        g.plan = vec!["file_read the source".into(), "run_tests to verify".into()];
        let history = vec![("web_search".into(), "{\"query\":\"x\"}".into())];
        assert!(matches!(
            g.check_drift(&history),
            DriftSignal::UnplannedTool { .. }
        ));
    }

    #[test]
    fn no_plan_means_no_unplanned_flag() {
        let g = GoalState::new("obj");
        let history = vec![("web_search".into(), "{}".into())];
        assert_eq!(g.check_drift(&history), DriftSignal::None);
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

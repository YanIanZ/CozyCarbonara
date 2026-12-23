//! CozyHarness module root (H1-H4 vertical slice).
//!
//! Logical components and where they live:
//! - CozyHarness Core      -> [core]    event/tool contract types, budgets
//! - CozyEvent Bus         -> [bus]     ordered broadcast + reconnect replay
//! - CozySession Manager   -> [session] durable JSONL logs + checkpoints
//! - CozyPermission Mgr    -> [permissions] deny-by-default, sandbox checks
//! - CozyTool Registry     -> [registry] schema-validated guarded execution
//! - CozyAgent Runtime     -> [agent]   bounded execution loop
//! - Goal Integrity        -> [goal]    deterministic drift checks (the
//!   CozyMind fallback, NOT CozyMind itself)
//! - CozyQwen adapter      -> [model]   llama-server protocol + tool-call parse
//! - Built-in tools        -> [tools_fs] filesystem toolset (H4 first slice)

pub mod agent;
pub mod bus;
pub mod cli;
pub mod core;
pub mod goal;
pub mod model;
pub mod permissions;
pub mod registry;
pub mod session;
pub mod tools_fs;

#[cfg(test)]
mod e2e_tests;

/// Assemble a registry with the built-in tools registered for `root`.
pub fn default_registry(root: &std::path::Path) -> registry::ToolRegistry {
    let mut reg = registry::ToolRegistry::new(root);
    tools_fs::register_filesystem_tools(&mut reg);
    reg
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_registry_exposes_builtin_tools() {
        let dir = tempfile::tempdir().unwrap();
        let reg = default_registry(dir.path());
        let names = reg.names();
        assert!(names.contains(&"file_read"));
        assert!(names.contains(&"file_write"));
        assert!(names.contains(&"directory_list"));
        assert!(names.contains(&"file_search"));
    }

    #[test]
    fn declarations_only_include_builtins() {
        let dir = tempfile::tempdir().unwrap();
        let reg = default_registry(dir.path());
        let decls = reg.declarations(&reg.names());
        assert_eq!(decls.as_array().unwrap().len(), 4);
        assert_eq!(decls[0]["type"], "function");
    }
}

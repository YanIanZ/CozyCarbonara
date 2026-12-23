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
//! - Built-in tools        -> [tools_fs] filesystem toolset (H4)
//! - Shell tools           -> [tools_shell] bounded command execution (H4, escalated)
//! - Git tools             -> [tools_git] read-only repo inspection (H4, escalated)
//! - Security              -> [security] secret redaction + network guard (H5)
//! - Network tool          -> [tools_net] SSRF-guarded web_fetch (H5, escalated)
//! - Cozy Web agent mode   -> [web]     loopback run endpoint wiring (H6)
//! - MCP client            -> [mcp]     opt-in external tool servers (H7)

pub mod agent;
pub mod bus;
pub mod cli;
pub mod core;
pub mod goal;
pub mod mcp;
pub mod model;
mod model_stream;
pub mod permissions;
pub mod registry;
pub mod security;
pub mod session;
pub mod tools_fs;
pub mod tools_git;
pub mod tools_net;
pub mod tools_shell;
pub mod web;

#[cfg(test)]
mod e2e_tests;

/// Assemble a registry with the built-in tools registered for `root`.
pub fn default_registry(root: &std::path::Path) -> registry::ToolRegistry {
    let mut reg = registry::ToolRegistry::new(root);
    tools_fs::register_filesystem_tools(&mut reg);
    tools_shell::register_shell_tools(&mut reg);
    tools_git::register_git_tools(&mut reg);
    tools_net::register_net_tools(&mut reg);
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
        assert!(names.contains(&"shell_run"));
        assert!(names.contains(&"git_status"));
        assert!(names.contains(&"git_diff"));
        assert!(names.contains(&"git_log"));
    }

    #[test]
    fn declarations_only_include_builtins() {
        let dir = tempfile::tempdir().unwrap();
        let reg = default_registry(dir.path());
        let decls = reg.declarations(&reg.names());
        assert_eq!(decls.as_array().unwrap().len(), 9);
        assert_eq!(decls[0]["type"], "function");
    }
}

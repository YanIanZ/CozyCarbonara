//! Git tools (H4): read-only repository inspection inside the workspace.
//! Escalated permission class (repository content can contain secrets), so
//! approval is required before first use. Only three subcommands are
//! exposed: status, diff, log. Everything else is refused -- no commit, no
//! push, no destructive git operations from the agent loop.

use super::core::{PermissionClass, SideEffects};
use super::registry::ToolRegistry;
use serde_json::json;
use std::process::Stdio;
use std::time::Duration;

const MAX_OUTPUT_BYTES: usize = 64 * 1024;
const GIT_TIMEOUT: Duration = Duration::from_secs(30);

fn run_git(root: &std::path::Path, args: &[&str]) -> Result<serde_json::Value, String> {
    let mut cmd = std::process::Command::new("git");
    cmd.args(args)
        .current_dir(root)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(Stdio::null())
        .env_clear()
        .env("PATH", "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin")
        .env(
            "HOME",
            std::env::var("HOME").unwrap_or_else(|_| "/tmp".into()),
        )
        // Never inherit the user's git identity: the agent must not be able
        // to attribute anything to the user.
        .env_remove("GIT_AUTHOR_NAME")
        .env_remove("GIT_AUTHOR_EMAIL")
        .env_remove("GIT_COMMITTER_NAME")
        .env_remove("GIT_COMMITTER_EMAIL");
    let out = cmd.output().map_err(|e| format!("git spawn gagal: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let mut stdout = stdout.to_string();
    let truncated = stdout.len() > MAX_OUTPUT_BYTES;
    if truncated {
        stdout.truncate(MAX_OUTPUT_BYTES);
    }
    let code = out.status.code().unwrap_or(-1);
    if code != 0 && stdout.is_empty() && !stderr.is_empty() {
        return Err(format!("git {} gagal: {}", args[0], stderr.trim()));
    }
    Ok(json!({
        "ok": code == 0,
        "exit_code": code,
        "stdout": stdout,
        "stderr": stderr.to_string(),
        "truncated": truncated,
    }))
}

pub fn register_git_tools(reg: &mut ToolRegistry) {
    let root = reg.workspace_root.clone();
    reg.register(
        "git_status",
        "Show the working tree status of the git repository in the workspace. Read-only.",
        json!({"type":"object","properties":{}}),
        json!({"type":"object"}),
        PermissionClass::Escalated,
        SideEffects::default(),
        GIT_TIMEOUT,
        move |args| {
            let _ = args;
            run_git(&root, &["status", "--porcelain=v1", "-b"])
        },
    );

    let root = reg.workspace_root.clone();
    reg.register(
        "git_diff",
        "Show uncommitted changes (working tree vs HEAD) as a unified diff. Read-only.",
        json!({"type":"object","properties":{}}),
        json!({"type":"object"}),
        PermissionClass::Escalated,
        SideEffects::default(),
        GIT_TIMEOUT,
        move |args| {
            let _ = args;
            run_git(&root, &["diff", "HEAD"])
        },
    );

    let root = reg.workspace_root.clone();
    reg.register(
        "git_log",
        "Show the most recent commits (hash, author date, subject), newest first. Read-only.",
        json!({
            "type":"object",
            "properties":{
                "limit":{"type":"integer","description":"max commits (1-50, default 10)"}
            }
        }),
        json!({"type":"object"}),
        PermissionClass::Escalated,
        SideEffects::default(),
        GIT_TIMEOUT,
        move |args| {
            let limit = args["limit"].as_u64().unwrap_or(10).clamp(1, 50);
            let arg = format!("-{limit}");
            run_git(&root, &["log", &arg, "--format=%h %as %s"])
        },
    );
}

#[cfg(test)]
mod tests {
    use super::super::core::Budget;
    use super::super::permissions::{PermissionLevel, PermissionManager};
    use super::*;

    fn setup_with_repo() -> (tempfile::TempDir, ToolRegistry, PermissionManager) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let _ = std::process::Command::new("git")
            .args(["init", "-q"])
            .current_dir(&root)
            .status();
        std::fs::write(root.join("a.txt"), "hello").unwrap();
        let mut reg = ToolRegistry::new(&root);
        register_git_tools(&mut reg);
        let perms = PermissionManager::new(&root);
        (dir, reg, perms)
    }

    #[tokio::test]
    async fn git_requires_explicit_grant() {
        let (_d, reg, perms) = setup_with_repo();
        let out = reg
            .execute("git_status", &json!({}), &perms, &Budget::default())
            .await;
        assert!(!out.ok);
        assert_eq!(out.content["approval_required"], true);
    }

    #[tokio::test]
    async fn git_status_after_grant() {
        let (_d, reg, mut perms) = setup_with_repo();
        perms.grant("git_status", PermissionLevel::AllowThisSession);
        let out = reg
            .execute("git_status", &json!({}), &perms, &Budget::default())
            .await;
        assert!(out.ok, "{:?}", out.content);
        let stdout = out.content["stdout"].as_str().unwrap();
        assert!(stdout.contains("a.txt"), "untracked file listed: {stdout}");
    }

    #[tokio::test]
    async fn git_diff_after_grant() {
        let (_d, reg, mut perms) = setup_with_repo();
        perms.grant("git_diff", PermissionLevel::AllowThisSession);
        let out = reg
            .execute("git_diff", &json!({}), &perms, &Budget::default())
            .await;
        // In a repo with no commits, diff HEAD fails; the tool reports the
        // git error instead of pretending it succeeded.
        assert!(
            out.content["exit_code"].as_i64() == Some(0)
                || !out.content["error"].is_null()
                || out.content["stderr"]
                    .as_str()
                    .map(|s| !s.is_empty())
                    .unwrap_or(false),
            "diff reports a real result: {:?}",
            out.content
        );
    }

    #[tokio::test]
    async fn git_log_after_grant() {
        let (_d, reg, mut perms) = setup_with_repo();
        perms.grant("git_log", PermissionLevel::AllowThisSession);
        let _ = std::process::Command::new("git")
            .args(["add", "."])
            .current_dir(_d.path())
            .status();
        let _ = std::process::Command::new("git")
            .args([
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "commit",
                "-qm",
                "init",
            ])
            .current_dir(_d.path())
            .status();
        let out = reg
            .execute("git_log", &json!({}), &perms, &Budget::default())
            .await;
        assert!(out.ok, "{:?}", out.content);
        assert!(
            out.content["stdout"].as_str().unwrap().contains("init"),
            "commit subject shown"
        );
    }
}

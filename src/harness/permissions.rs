//! CozyPermission Manager: deny-by-default policy for tool execution.
//! Four levels per brief section 13. Escalated tools always require an
//! explicit grant; workspace writes are allowed only for sessions that
//! opted in; reads are allowed inside the sandbox root only.

use super::core::PermissionClass;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionLevel {
    Denied,
    AskEveryTime,
    AllowThisSession,
    AllowWorkspace,
}

/// The decision returned for a requested action.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    Allowed,
    /// Caller must surface an approval request to the user and re-invoke
    /// with a grant before executing.
    ApprovalRequired {
        reason: String,
    },
    Denied {
        reason: String,
    },
}

#[derive(Debug, Clone)]
pub struct PermissionManager {
    workspace_root: PathBuf,
    session_grants: Vec<ToolGrant>,
    workspace_grants: Vec<ToolGrant>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolGrant {
    pub tool: String,
}

impl PermissionManager {
    pub fn new(workspace_root: &Path) -> Self {
        Self {
            workspace_root: workspace_root.to_path_buf(),
            session_grants: Vec::new(),
            workspace_grants: Vec::new(),
        }
    }

    /// Resolve a permission request. Read-only tools inside the workspace run
    /// without friction; writes need a session or workspace grant; anything
    /// escalated (network, host, destructive) is ask-or-deny by default.
    pub fn check(&self, tool: &str, class: PermissionClass, target: Option<&Path>) -> Decision {
        match class {
            PermissionClass::ReadOnly => match self.sandbox_violation(target) {
                Some(why) => Decision::Denied { reason: why },
                None => Decision::Allowed,
            },
            PermissionClass::WorkspaceWrite => {
                if let Some(why) = self.sandbox_violation(target) {
                    return Decision::Denied { reason: why };
                }
                if self.granted(tool) {
                    Decision::Allowed
                } else {
                    Decision::ApprovalRequired {
                        reason: format!("tulis workspace '{tool}' butuh izin"),
                    }
                }
            }
            PermissionClass::Escalated => {
                if self.granted(tool) {
                    Decision::Allowed
                } else {
                    Decision::ApprovalRequired {
                        reason: format!("operasi eskalasi '{tool}' butuh izin eksplisit"),
                    }
                }
            }
        }
    }

    /// Record a user approval. `AllowWorkspace` persists for the workspace
    /// lifetime of the manager; `AllowThisSession` for the session only.
    pub fn grant(&mut self, tool: &str, level: PermissionLevel) {
        let g = ToolGrant {
            tool: tool.to_string(),
        };
        match level {
            PermissionLevel::AllowThisSession => {
                if !self.session_grants.contains(&g) {
                    self.session_grants.push(g);
                }
            }
            PermissionLevel::AllowWorkspace => {
                if !self.workspace_grants.contains(&g) {
                    self.workspace_grants.push(g);
                }
            }
            PermissionLevel::Denied | PermissionLevel::AskEveryTime => {
                self.session_grants.retain(|g| g.tool != tool);
                self.workspace_grants.retain(|g| g.tool != tool);
            }
        }
    }

    fn granted(&self, tool: &str) -> bool {
        self.session_grants.iter().any(|g| g.tool == tool)
            || self.workspace_grants.iter().any(|g| g.tool == tool)
    }

    /// Path traversal and symlink-escape check: the canonical target must
    /// stay inside the canonical workspace root. For not-yet-existing files
    /// (the write case) the deepest existing ancestor is canonicalized and
    /// the remainder checked lexically, so `deep/new.rs` passes while
    /// `../../etc/passwd` fails. `None` targets (non-filesystem tools) never
    /// violate the sandbox.
    fn sandbox_violation(&self, target: Option<&Path>) -> Option<String> {
        let target = target?;
        let Ok(root) = self.workspace_root.canonicalize() else {
            return Some("workspace root tidak dapat diselesaikan".into());
        };
        let absolute = if target.is_absolute() {
            target.to_path_buf()
        } else {
            self.workspace_root.join(target)
        };
        // Canonicalize the deepest existing ancestor; keep the lexical tail.
        let mut ancestor = absolute.clone();
        let mut tail = Vec::new();
        loop {
            match ancestor.canonicalize() {
                Ok(canon) => {
                    let mut resolved = canon;
                    for part in tail.iter().rev() {
                        resolved.push(part);
                    }
                    return if resolved.starts_with(&root) {
                        None
                    } else {
                        Some(format!("path '{target:?}' di luar workspace"))
                    };
                }
                Err(_) => {
                    let last = ancestor.file_name()?.to_owned();
                    tail.push(last);
                    if !ancestor.pop() {
                        return Some(format!("path '{target:?}' tidak dapat diselesaikan"));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn fixture() -> (tempfile::TempDir, PermissionManager) {
        let dir = tempfile::tempdir().unwrap();
        let mgr = PermissionManager::new(dir.path());
        (dir, mgr)
    }

    #[test]
    fn read_inside_workspace_allowed() {
        let (dir, mgr) = fixture();
        let f = dir.path().join("a.rs");
        fs::write(&f, "fn x() {}").unwrap();
        assert_eq!(
            mgr.check("file_read", PermissionClass::ReadOnly, Some(&f)),
            Decision::Allowed
        );
    }

    #[test]
    fn read_outside_workspace_denied() {
        let (_dir, mgr) = fixture();
        let outside = std::env::temp_dir().join("cozy-outside-probe.txt");
        let _ = fs::write(&outside, "x");
        assert!(matches!(
            mgr.check("file_read", PermissionClass::ReadOnly, Some(&outside)),
            Decision::Denied { .. }
        ));
        let _ = fs::remove_file(&outside);
    }

    #[test]
    fn traversal_denied() {
        let (dir, mgr) = fixture();
        let sneaky = dir.path().join("../../etc/passwd");
        assert!(matches!(
            mgr.check("file_read", PermissionClass::ReadOnly, Some(&sneaky)),
            Decision::Denied { .. }
        ));
    }

    #[test]
    fn write_requires_approval_then_session_grant() {
        let (dir, mut mgr) = fixture();
        let f = dir.path().join("new.rs");
        let d = mgr.check("file_write", PermissionClass::WorkspaceWrite, Some(&f));
        assert!(matches!(d, Decision::ApprovalRequired { .. }));
        mgr.grant("file_write", PermissionLevel::AllowThisSession);
        assert_eq!(
            mgr.check("file_write", PermissionClass::WorkspaceWrite, Some(&f)),
            Decision::Allowed
        );
    }

    #[test]
    fn escalation_needs_explicit_grant_even_in_workspace() {
        let (dir, mut mgr) = fixture();
        let f = dir.path().join("x");
        assert!(matches!(
            mgr.check("terminal_execute", PermissionClass::Escalated, Some(&f)),
            Decision::ApprovalRequired { .. }
        ));
        mgr.grant("terminal_execute", PermissionLevel::AllowWorkspace);
        assert_eq!(
            mgr.check("terminal_execute", PermissionClass::Escalated, Some(&f)),
            Decision::Allowed
        );
    }

    #[test]
    fn symlink_pointing_outside_is_denied() {
        let (dir, mgr) = fixture();
        let outside = std::env::temp_dir().join("cozy-symlink-target.txt");
        std::fs::write(&outside, "secret").unwrap();
        let link = dir.path().join("evil.txt");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, &link).unwrap();
        #[cfg(not(unix))]
        std::os::windows::fs::symlink_file(&outside, &link).unwrap();
        let d = mgr.check("file_read", PermissionClass::ReadOnly, Some(&link));
        assert!(matches!(d, Decision::Denied { .. }), "got {d:?}");
        let _ = std::fs::remove_file(&outside);
    }

    #[test]
    fn symlinked_dir_with_new_file_is_denied() {
        let (dir, mgr) = fixture();
        let outside_dir = std::env::temp_dir().join("cozy-symlink-dir-target");
        let _ = std::fs::remove_dir_all(&outside_dir);
        std::fs::create_dir_all(&outside_dir).unwrap();
        let link = dir.path().join("sub");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside_dir, &link).unwrap();
        #[cfg(not(unix))]
        std::os::windows::fs::symlink_dir(&outside_dir, &link).unwrap();
        // The file itself does not exist yet; the ancestor chain resolves
        // through the symlink, so this must be caught.
        let d = mgr.check(
            "file_write",
            PermissionClass::WorkspaceWrite,
            Some(link.join("new.txt").as_path()),
        );
        assert!(matches!(d, Decision::Denied { .. }), "got {d:?}");
        let _ = std::fs::remove_dir_all(&outside_dir);
    }

    #[test]
    fn deny_revokes_existing_grants() {
        let (dir, mut mgr) = fixture();
        let f = dir.path().join("y");
        mgr.grant("file_write", PermissionLevel::AllowWorkspace);
        mgr.grant("file_write", PermissionLevel::Denied);
        assert!(matches!(
            mgr.check("file_write", PermissionClass::WorkspaceWrite, Some(&f)),
            Decision::ApprovalRequired { .. }
        ));
    }
}

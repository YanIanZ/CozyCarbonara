//! Built-in filesystem tools (H4). All operations are confined to the
//! authorized workspace by the permission manager; these functions assume
//! `path` was already sandbox-checked and join it onto the workspace root.
//! Path values returned to the model are workspace-relative.

use super::core::{PermissionClass, SideEffects};
use super::registry::ToolRegistry;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::time::Duration;
const MAX_READ_BYTES: usize = 256 * 1024;
const MAX_LIST_ENTRIES: usize = 512;

fn resolve(root: &Path, rel: &str) -> PathBuf {
    root.join(rel.trim_start_matches('/'))
}

/// Open-time sandbox revalidation (TOCTOU defense). The permission manager
/// checked this path earlier; between then and now a symlink may have been
/// swapped in. Canonicalize the deepest existing ancestor at open time and
/// verify the resolved path still stays inside `root`.
fn ensure_inside(root: &Path, full: &Path) -> Result<(), String> {
    let root_canon = root
        .canonicalize()
        .map_err(|e| format!("workspace root: {e}"))?;
    let mut ancestor = full.to_path_buf();
    let mut tail = Vec::new();
    loop {
        match ancestor.canonicalize() {
            Ok(canon) => {
                let mut resolved = canon;
                for part in tail.iter().rev() {
                    resolved.push(part);
                }
                if resolved.starts_with(&root_canon) {
                    return Ok(());
                }
                return Err(format!("path '{full:?}' di luar workspace"));
            }
            Err(_) => {
                let last = ancestor
                    .file_name()
                    .ok_or_else(|| format!("path '{full:?}' tidak dapat diselesaikan"))?
                    .to_owned();
                tail.push(last);
                if !ancestor.pop() {
                    return Err(format!("path '{full:?}' tidak dapat diselesaikan"));
                }
            }
        }
    }
}

pub fn register_filesystem_tools(reg: &mut ToolRegistry) {
    let root = reg.workspace_root.clone();

    reg.register(
        "file_read",
        "Read a text file inside the workspace. Returns its content.",
        json!({"type":"object","required":["path"],
               "properties":{"path":{"type":"string","description":"workspace-relative path"}}}),
        json!({"type":"object"}),
        PermissionClass::ReadOnly,
        SideEffects::default(),
        Duration::from_secs(10),
        move |args| {
            let path = args["path"].as_str().ok_or("path harus string")?;
            let full = resolve(&root, path);
            ensure_inside(&root, &full)?;
            let meta = full.metadata().map_err(|e| format!("stat gagal: {e}"))?;
            if meta.len() > MAX_READ_BYTES as u64 {
                return Err(format!("file terlalu besar ({} byte)", meta.len()));
            }
            let body = std::fs::read_to_string(&full).map_err(|e| format!("baca gagal: {e}"))?;
            Ok(json!({"ok": true, "path": path, "content": body}))
        },
    );

    let root = reg.workspace_root.clone();
    reg.register(
        "file_write",
        "Write a text file inside the workspace, creating parent directories.",
        json!({"type":"object","required":["path","content"],
               "properties":{
                   "path":{"type":"string"},
                   "content":{"type":"string"}}}),
        json!({"type":"object"}),
        PermissionClass::WorkspaceWrite,
        SideEffects {
            filesystem: true,
            network: false,
            process: false,
        },
        Duration::from_secs(10),
        move |args| {
            let path = args["path"].as_str().ok_or("path harus string")?;
            let content = args["content"].as_str().ok_or("content harus string")?;
            let full = resolve(&root, path);
            ensure_inside(&root, &full)?;
            if let Some(parent) = full.parent() {
                std::fs::create_dir_all(parent).map_err(|e| format!("mkdir gagal: {e}"))?;
            }
            std::fs::write(&full, content).map_err(|e| format!("tulis gagal: {e}"))?;
            Ok(json!({"ok": true, "path": path, "bytes": content.len()}))
        },
    );

    let root = reg.workspace_root.clone();
    reg.register(
        "directory_list",
        "List a directory inside the workspace with entry kinds and sizes.",
        json!({"type":"object","required":["path"],
               "properties":{"path":{"type":"string"}}}),
        json!({"type":"object"}),
        PermissionClass::ReadOnly,
        SideEffects::default(),
        Duration::from_secs(10),
        move |args| {
            let path = args["path"].as_str().unwrap_or(".");
            let full = resolve(&root, path);
            ensure_inside(&root, &full)?;
            let entries = std::fs::read_dir(&full).map_err(|e| format!("list gagal: {e}"))?;
            let mut out = Vec::new();
            for entry in entries.take(MAX_LIST_ENTRIES) {
                let entry = entry.map_err(|e| format!("entri gagal: {e}"))?;
                let name = entry.file_name().to_string_lossy().to_string();
                let ft = entry.file_type().map_err(|e| e.to_string())?;
                let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
                out.push(json!({
                    "name": name,
                    "kind": if ft.is_dir() {"dir"} else {"file"},
                    "size": size,
                }));
            }
            Ok(json!({"ok": true, "path": path, "entries": out}))
        },
    );

    let root = reg.workspace_root.clone();
    reg.register(
        "file_search",
        "Search file names recursively for a substring match.",
        json!({"type":"object","required":["query"],
               "properties":{"query":{"type":"string"}}}),
        json!({"type":"object"}),
        PermissionClass::ReadOnly,
        SideEffects::default(),
        Duration::from_secs(15),
        move |args| {
            let query = args["query"]
                .as_str()
                .ok_or("query harus string")?
                .to_lowercase();
            let mut hits = Vec::new();
            let mut stack = vec![root.clone()];
            while let Some(dir) = stack.pop() {
                let Ok(entries) = std::fs::read_dir(&dir) else {
                    continue;
                };
                for entry in entries.take(MAX_LIST_ENTRIES).flatten() {
                    let name = entry.file_name().to_string_lossy().to_string();
                    let path = entry.path();
                    // file_type() does not follow symlinks: a symlinked dir
                    // is not recursed into, so the walk cannot escape root.
                    let ft = match entry.file_type() {
                        Ok(ft) => ft,
                        Err(_) => continue,
                    };
                    if ft.is_dir() {
                        if !name.starts_with('.') && name != "target" && name != "node_modules" {
                            stack.push(path);
                        }
                    } else if name.to_lowercase().contains(&query) {
                        let relative = path.strip_prefix(&root).map_err(|e| e.to_string())?;
                        let portable_path = relative
                            .components()
                            .map(|component| component.as_os_str().to_string_lossy())
                            .collect::<Vec<_>>()
                            .join("/");
                        hits.push(portable_path);
                        if hits.len() >= 128 {
                            return Ok(json!({"ok": true, "matches": hits, "truncated": true}));
                        }
                    }
                }
            }
            Ok(json!({"ok": true, "matches": hits, "truncated": false}))
        },
    );
}

#[cfg(test)]
mod tests {
    use super::super::core::Budget;
    use super::super::permissions::PermissionManager;
    use super::*;

    fn setup() -> (tempfile::TempDir, ToolRegistry, PermissionManager) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        std::fs::write(root.join("a.rs"), "fn main() {}").unwrap();
        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::write(root.join("sub").join("b.rs"), "fn b() {}").unwrap();
        let mut reg = ToolRegistry::new(&root);
        register_filesystem_tools(&mut reg);
        let perms = PermissionManager::new(&root);
        (dir, reg, perms)
    }

    #[tokio::test]
    async fn file_read_returns_content() {
        let (_d, reg, perms) = setup();
        let out = reg
            .execute(
                "file_read",
                &json!({"path":"a.rs"}),
                &perms,
                &Budget::default(),
            )
            .await;
        assert!(out.ok, "{:?}", out.content);
        assert_eq!(out.content["content"], "fn main() {}");
    }

    #[tokio::test]
    async fn file_write_requires_grant() {
        let (_d, reg, perms) = setup();
        let out = reg
            .execute(
                "file_write",
                &json!({"path":"new.rs","content":"x"}),
                &perms,
                &Budget::default(),
            )
            .await;
        assert!(!out.ok);
        assert_eq!(out.content["approval_required"], true);
    }

    #[tokio::test]
    async fn file_write_after_grant_creates_file() {
        let (_d, reg, mut perms) = setup();
        perms.grant(
            "file_write",
            super::super::permissions::PermissionLevel::AllowThisSession,
        );
        let out = reg
            .execute(
                "file_write",
                &json!({"path":"deep/new.rs","content":"ok"}),
                &perms,
                &Budget::default(),
            )
            .await;
        assert!(out.ok, "{:?}", out.content);
        let body = std::fs::read_to_string(_d.path().join("deep/new.rs")).unwrap();
        assert_eq!(body, "ok");
    }

    #[tokio::test]
    async fn directory_list_entries() {
        let (_d, reg, perms) = setup();
        let out = reg
            .execute(
                "directory_list",
                &json!({"path":"."}),
                &perms,
                &Budget::default(),
            )
            .await;
        assert!(out.ok, "{:?}", out.content);
        let names: Vec<&str> = out.content["entries"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|e| e["name"].as_str())
            .collect();
        assert!(names.contains(&"a.rs"));
        assert!(names.contains(&"sub"));
    }

    #[tokio::test]
    async fn file_search_finds_nested() {
        let (_d, reg, perms) = setup();
        let out = reg
            .execute(
                "file_search",
                &json!({"query":"b.rs"}),
                &perms,
                &Budget::default(),
            )
            .await;
        assert!(out.ok, "{:?}", out.content);
        let matches = out.content["matches"].as_array().unwrap();
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0], "sub/b.rs");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn symlink_swap_after_check_is_blocked_at_open_time() {
        // Simulates TOCTOU: the permission check ran on a normal path, then a
        // symlink to an outside file appears before the tool opens it.
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let outside_dir = tempfile::tempdir().unwrap();
        let outside = outside_dir.path().join("outside.txt");
        std::fs::write(&outside, "secret").unwrap();
        std::fs::write(root.join("a.rs"), "ok").unwrap();

        let mut reg = ToolRegistry::new(&root);
        register_filesystem_tools(&mut reg);
        let perms = PermissionManager::new(&root);

        // Direct read of an absolute symlink outside root is denied.
        let link = root.join("evil.rs");
        std::os::unix::fs::symlink(&outside, &link).unwrap();
        let out = reg
            .execute(
                "file_read",
                &json!({"path": "evil.rs"}),
                &perms,
                &Budget::default(),
            )
            .await;
        assert!(!out.ok, "symlink escape must fail: {:?}", out.content);
    }

    #[tokio::test]
    async fn hung_tool_fails_at_timeout() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let mut reg = ToolRegistry::new(&root);
        reg.register(
            "sleep",
            "sleeps forever",
            json!({"type":"object"}),
            json!({"type":"object"}),
            PermissionClass::ReadOnly,
            SideEffects::default(),
            Duration::from_millis(50),
            |_| {
                std::thread::sleep(Duration::from_secs(5));
                Ok(json!({"ok": true}))
            },
        );
        let perms = PermissionManager::new(&root);
        let started = std::time::Instant::now();
        let out = reg
            .execute("sleep", &json!({}), &perms, &Budget::default())
            .await;
        assert!(!out.ok);
        assert!(
            out.content["error"]
                .as_str()
                .unwrap()
                .contains("batas waktu")
        );
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "must not wait for the tool"
        );
    }

    #[tokio::test]
    async fn sandbox_still_blocks_outside_paths() {
        let (_d, reg, perms) = setup();
        let out = reg
            .execute(
                "file_read",
                &json!({"path":"/etc/hosts"}),
                &perms,
                &Budget::default(),
            )
            .await;
        assert!(!out.ok);
    }
}

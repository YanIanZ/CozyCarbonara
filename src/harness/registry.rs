//! CozyTool Registry: registration, schema validation, and guarded execution.
//! Tools are declared with full contracts (brief section 8) and executed
//! through the permission manager. Unregistered tools never execute.

use super::core::{Budget, PermissionClass, SideEffects, ToolOutcome, ToolSpec, validate_args};
use super::permissions::{Decision, PermissionManager};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

type ToolFn = std::sync::Arc<dyn Fn(&Value) -> Result<Value, String> + Send + Sync>;

pub struct RegisteredTool {
    pub spec: ToolSpec,
    run: ToolFn,
}

#[derive(Default)]
pub struct ToolRegistry {
    tools: BTreeMap<String, RegisteredTool>,
    pub workspace_root: PathBuf,
}

impl ToolRegistry {
    pub fn new(workspace_root: &std::path::Path) -> Self {
        Self {
            tools: BTreeMap::new(),
            workspace_root: workspace_root.to_path_buf(),
        }
    }

    #[allow(clippy::too_many_arguments)] // mirrors ToolSpec 1:1
    pub fn register(
        &mut self,
        name: &str,
        description: &str,
        input_schema: serde_json::Value,
        output_schema: serde_json::Value,
        permission: PermissionClass,
        side_effects: SideEffects,
        timeout: Duration,
        run: impl Fn(&Value) -> Result<Value, String> + Send + Sync + 'static,
    ) {
        let spec = ToolSpec {
            name: name.to_string(),
            description: description.to_string(),
            input_schema,
            output_schema,
            permission,
            side_effects,
            timeout,
            cancellable: false,
        };
        self.tools.insert(
            name.to_string(),
            RegisteredTool {
                spec,
                run: std::sync::Arc::new(run),
            },
        );
    }

    pub fn get(&self, name: &str) -> Option<&RegisteredTool> {
        self.tools.get(name)
    }

    pub fn names(&self) -> Vec<&str> {
        self.tools.keys().map(|k| k.as_str()).collect()
    }

    /// OpenAI-style tool declarations for prompt injection. Only tools
    /// relevant to the current mode are injected by the caller (brief
    /// section 14: "Only inject tool schemas relevant to the request").
    pub fn declarations(&self, names: &[&str]) -> serde_json::Value {
        serde_json::Value::Array(
            names
                .iter()
                .filter_map(|n| self.tools.get(*n))
                .map(|t| {
                    serde_json::json!({
                        "type": "function",
                        "function": {
                            "name": t.spec.name,
                            "description": t.spec.description,
                            "parameters": t.spec.input_schema,
                        }
                    })
                })
                .collect(),
        )
    }

    /// Validate, permission-check, then execute one call. Returns a
    /// `ToolOutcome` instead of Result so model-facing failures stay
    /// structured and the loop can recover (brief section 6: invalid
    /// argument recovery, never simulate success).
    pub async fn execute(
        &self,
        name: &str,
        args: &serde_json::Value,
        perms: &PermissionManager,
        budget: &Budget,
    ) -> ToolOutcome {
        let fail = |error: String| ToolOutcome {
            ok: false,
            content: serde_json::json!({ "error": error }),
            summary: format!("{name} gagal"),
        };
        let Some(tool) = self.tools.get(name) else {
            return fail(format!("tool '{name}' tidak terdaftar"));
        };
        if let Err(e) = validate_args(&tool.spec, args) {
            return fail(e);
        }
        let target = args.get("path").and_then(|p| p.as_str()).map(PathBuf::from);
        let decision = perms.check(name, tool.spec.permission, target.as_deref());
        let error = match decision {
            Decision::Allowed => None,
            Decision::Denied { reason } => Some(reason),
            Decision::ApprovalRequired { reason } => {
                return ToolOutcome {
                    ok: false,
                    content: serde_json::json!({
                        "error": reason,
                        "approval_required": true,
                        "tool": name,
                    }),
                    summary: format!("{name} menunggu izin"),
                };
            }
        };
        if let Some(error) = error {
            return fail(error);
        }
        // Bounded execution: the tool body is synchronous, so it runs on a
        // blocking thread with a timeout. Real cancellation lands with the
        // terminal tools in H4 (they own child processes).
        let run = tool.run.clone();
        let args = args.clone();
        let timeout = tool.spec.timeout.max(Duration::from_millis(1));
        // Race the tool against its timeout: a hung tool returns a failure
        // promptly instead of hanging the loop. The losing blocking thread
        // cannot be killed and finishes in the background (bounded by the
        // tool's own work); its result is discarded.
        let task = tokio::task::spawn_blocking(move || run(&args));
        let result = match tokio::time::timeout(timeout, task).await {
            Ok(joined) => joined.unwrap_or_else(|e| Err(format!("tool panic: {e}"))),
            Err(_) => Err(format!("tool melebihi batas waktu {timeout:?}")),
        };
        let _ = budget;
        match result {
            Ok(content) => {
                let summary = content
                    .get("summary")
                    .and_then(|s| s.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("{name} selesai"));
                ToolOutcome {
                    ok: true,
                    content,
                    summary,
                }
            }
            Err(e) => fail(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn executes_registered_tool() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        std::fs::write(root.join("a.rs"), "fn main() {}").unwrap();
        let reg = ToolRegistry::new(&root);
        let mut reg = reg;
        let leak = root.clone();
        reg.register(
            "file_read",
            "read",
            json!({"type":"object","required":["path"],"properties":{"path":{"type":"string"}}}),
            json!({"type":"object"}),
            PermissionClass::ReadOnly,
            SideEffects::default(),
            Duration::from_secs(5),
            move |args| {
                let p = leak.join(args["path"].as_str().unwrap());
                let body = std::fs::read_to_string(p).map_err(|e| e.to_string())?;
                Ok(json!({"ok": true, "content": body}))
            },
        );
        let perms = PermissionManager::new(&root);
        let out = reg
            .execute(
                "file_read",
                &json!({"path": "a.rs"}),
                &perms,
                &Budget::default(),
            )
            .await;
        assert!(out.ok, "expected success, got {:?}", out.content);
        assert_eq!(out.content["content"], "fn main() {}");
    }

    #[tokio::test]
    async fn unknown_tool_fails_structured() {
        let dir = tempfile::tempdir().unwrap();
        let reg = ToolRegistry::new(dir.path());
        let perms = PermissionManager::new(dir.path());
        let out = reg
            .execute("nope", &json!({}), &perms, &Budget::default())
            .await;
        assert!(!out.ok);
        assert!(
            out.content["error"]
                .as_str()
                .unwrap()
                .contains("tidak terdaftar")
        );
    }

    #[tokio::test]
    async fn bad_args_fail_validation() {
        let dir = tempfile::tempdir().unwrap();
        let reg = ToolRegistry::new(dir.path());
        let mut reg = reg;
        reg.register(
            "file_read",
            "read",
            json!({"type":"object","required":["path"],"properties":{"path":{"type":"string"}}}),
            json!({"type":"object"}),
            PermissionClass::ReadOnly,
            SideEffects::default(),
            Duration::from_secs(5),
            |_| Ok(json!({"ok": true})),
        );
        let perms = PermissionManager::new(dir.path());
        let out = reg
            .execute("file_read", &json!({}), &perms, &Budget::default())
            .await;
        assert!(!out.ok);
        assert!(out.content["error"].as_str().unwrap().contains("wajib"));
    }

    #[test]
    fn declarations_filter_to_requested_tools() {
        let mut reg = ToolRegistry::new(std::path::Path::new("."));
        reg.register(
            "t1",
            "one",
            json!({"type":"object"}),
            json!({"type":"object"}),
            PermissionClass::ReadOnly,
            SideEffects::default(),
            Duration::from_secs(1),
            |_| Ok(json!({})),
        );
        reg.register(
            "t2",
            "two",
            json!({"type":"object"}),
            json!({"type":"object"}),
            PermissionClass::ReadOnly,
            SideEffects::default(),
            Duration::from_secs(1),
            |_| Ok(json!({})),
        );
        let decls = reg.declarations(&["t1"]);
        assert_eq!(decls.as_array().unwrap().len(), 1);
        assert_eq!(decls[0]["function"]["name"], "t1");
    }
}

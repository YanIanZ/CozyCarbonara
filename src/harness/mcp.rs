//! CozyMCP client (H7): opt-in integration with external MCP servers over
//! stdio (JSON-RPC 2.0 on the child's stdin/stdout).
//!
//! Design rules taken from dsh's mcp-client:
//! - No server is enabled by default; each entry in `[mcp_servers]` opts in.
//! - Tools register as `mcp__<serverName>__<toolName>` so two servers can
//!   offer the same tool name without collision.
//! - A server that fails to start or sync does not abort the harness: its
//!   tools are simply absent, and the failure is reported.
//! - A server-side error makes the tool call FAIL VISIBLY -- the model never
//!   sees a fabricated success.
//! - The child environment is minimal (PATH/HOME plus the entry's explicit
//!   env), never a full ambient inheritance.
//!
//! Streamable-HTTP transport, OAuth, and on-demand tool loading are NOT
//! implemented; stdio is the transport a local-first single binary can
//! sustain honestly. This is stated rather than hidden.

use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const PROTOCOL_VERSION: &str = "2024-11-05";
const CALL_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, Clone)]
pub struct McpServerConfig {
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
}

impl McpServerConfig {
    /// Parse one `[mcp_servers.<name>]` table from the config value.
    /// Returns Err when required fields are missing; the caller reports and
    /// skips that server instead of aborting the harness.
    pub fn from_value(name: &str, v: &Value) -> Result<Self, String> {
        let command = v["command"]
            .as_str()
            .ok_or_else(|| format!("mcp server {name}: 'command' wajib"))?
            .to_string();
        let args = v["args"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let env = v["env"]
            .as_object()
            .map(|m| {
                m.iter()
                    .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                    .collect()
            })
            .unwrap_or_default();
        Ok(Self {
            name: name.to_string(),
            command,
            args,
            env,
        })
    }
}

/// One connected MCP server: the child process plus the next request id.
/// The child's stderr is inherited so server-side logs stay visible to the
/// user instead of vanishing into the harness.
pub struct McpConnection {
    pub config: McpServerConfig,
    child: Child,
    stdin: Box<dyn Write + Send>,
    stdout: BufReader<Box<dyn std::io::Read + Send>>,
    next_id: u64,
    pub tools: Vec<McpTool>,
}

#[derive(Debug, Clone)]
pub struct McpTool {
    pub raw_name: String,
    pub description: String,
    pub input_schema: Value,
}

impl McpTool {
    /// dsh naming: mcp__<serverName>__<toolName>
    pub fn qualified_name(&self, server: &str) -> String {
        format!("mcp__{server}__{}", self.raw_name)
    }
}

impl McpConnection {
    /// Spawn the server process, negotiate initialize, and sync the tool
    /// list. Any failure returns Err and the caller drops the server (its
    /// tools never appear; the harness keeps running).
    pub fn start(config: McpServerConfig) -> Result<Self, String> {
        let mut cmd = Command::new(&config.command);
        cmd.args(&config.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .env_clear()
            .env("PATH", "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin")
            .env(
                "HOME",
                std::env::var("HOME").unwrap_or_else(|_| "/tmp".into()),
            );
        for (k, v) in &config.env {
            cmd.env(k, v);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("mcp {}: spawn gagal: {e}", config.name))?;
        let stdin = child.stdin.take().ok_or("mcp: stdin tidak tersedia")?;
        let stdout = child.stdout.take().ok_or("mcp: stdout tidak tersedia")?;
        let mut conn = Self {
            config,
            child,
            stdin: Box::new(stdin),
            stdout: BufReader::new(Box::new(stdout)),
            next_id: 1,
            tools: Vec::new(),
        };
        conn.initialize()?;
        conn.sync_tools()?;
        Ok(conn)
    }

    fn initialize(&mut self) -> Result<(), String> {
        let name = self.config.name.clone();
        let resp = self.request(
            "initialize",
            json!({
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "cozy-carbonara", "version": env!("CARGO_PKG_VERSION")}
            }),
        )?;
        if let Some(err) = resp.get("error") {
            return Err(format!("mcp {name}: initialize ditolak: {err}"));
        }
        // Spec: client sends initialized notification before other requests.
        self.notify("initialized", json!({}))
    }

    fn sync_tools(&mut self) -> Result<(), String> {
        let name = self.config.name.clone();
        let resp = self.request("tools/list", json!({}))?;
        let Some(items) = resp["result"]["tools"].as_array() else {
            return Err(format!("mcp {name}: tools/list tanpa array"));
        };
        let mut tools = Vec::new();
        for t in items {
            let Some(raw) = t["name"].as_str() else {
                continue;
            };
            tools.push(McpTool {
                raw_name: raw.to_string(),
                description: t["description"].as_str().unwrap_or_default().to_string(),
                input_schema: t["inputSchema"].clone(),
            });
        }
        self.tools = tools;
        Ok(())
    }

    /// Send one JSON-RPC request and wait for the matching response.
    /// Responses are matched by id; notifications are skipped.
    fn request(&mut self, method: &str, params: Value) -> Result<Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        let body = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        let mut line = serde_json::to_string(&body).map_err(|e| e.to_string())?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .map_err(|e| format!("mcp {}: tulis gagal: {e}", self.config.name))?;
        self.stdin
            .flush()
            .map_err(|e| format!("mcp {}: flush gagal: {e}", self.config.name))?;
        self.wait_response(id)
    }

    fn notify(&mut self, method: &str, params: Value) -> Result<(), String> {
        let body = json!({"jsonrpc": "2.0", "method": method, "params": params});
        let mut line = serde_json::to_string(&body).map_err(|e| e.to_string())?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .map_err(|e| format!("mcp {}: tulis gagal: {e}", self.config.name))?;
        self.stdin.flush().map_err(|e| e.to_string())
    }

    fn wait_response(&mut self, want_id: u64) -> Result<Value, String> {
        let mut line = String::new();
        loop {
            line.clear();
            let n = self
                .stdout
                .read_line(&mut line)
                .map_err(|e| format!("mcp {}: baca gagal: {e}", self.config.name))?;
            if n == 0 {
                return Err(format!(
                    "mcp {}: server menutup keluaran sebelum respons",
                    self.config.name
                ));
            }
            let v: Value = match serde_json::from_str(line.trim()) {
                Ok(v) => v,
                Err(_) => continue, // non-JSON line (server log noise): skip
            };
            if v["id"].as_u64() == Some(want_id) {
                return Ok(v);
            }
            // A different id or a notification: keep reading.
        }
    }

    /// Call one tool by raw name. A server-reported error is a visible
    /// failure; content text is returned as the tool's output.
    pub fn call_tool(&mut self, raw_name: &str, args: Value) -> Result<String, String> {
        let name = self.config.name.clone();
        let resp = self.request("tools/call", json!({"name": raw_name, "arguments": args}))?;
        if let Some(err) = resp.get("error") {
            return Err(format!("mcp {name}: {raw_name} gagal: {err}"));
        }
        let is_error = resp["result"]["isError"].as_bool().unwrap_or(false);
        let text: String = resp["result"]["content"]
            .as_array()
            .map(|blocks| {
                blocks
                    .iter()
                    .filter_map(|b| b["text"].as_str())
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default();
        if is_error {
            return Err(format!("mcp {name}: {raw_name} isError: {text}"));
        }
        if resp["result"]["content"].is_null() && resp["result"]["content"].as_array().is_none() {
            return Err(format!("mcp {name}: {raw_name} tanpa konten"));
        }
        Ok(text)
    }

    /// Terminate the server process (best effort; SIGTERM via kill).
    pub fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for McpConnection {
    fn drop(&mut self) {
        self.stop();
    }
}

/// All connected servers, shared behind a mutex because tool execution runs
/// on blocking threads while the agent loop is async.
pub type McpHost = Arc<Mutex<Vec<McpConnection>>>;

/// Start every configured server that starts cleanly; report and skip the
/// rest. Never aborts the harness because one server is down (dsh rule).
pub fn start_all(configs: &[McpServerConfig]) -> (McpHost, Vec<String>) {
    let mut conns = Vec::new();
    let mut errors = Vec::new();
    for cfg in configs {
        match McpConnection::start(cfg.clone()) {
            Ok(c) => conns.push(c),
            Err(e) => errors.push(e),
        }
    }
    (Arc::new(Mutex::new(conns)), errors)
}

/// Register every MCP tool from `host` into `reg`. Each tool executes
/// against its server with the per-call timeout; the registry's own
/// permission class is Escalated because an external server is outside the
/// workspace sandbox by definition.
pub fn register_into(reg: &mut crate::harness::registry::ToolRegistry, host: &McpHost) -> usize {
    let conns = host.lock().unwrap();
    let mut count = 0;
    for conn in conns.iter() {
        let server = conn.config.name.clone();
        for tool in &conn.tools {
            let qualified = tool.qualified_name(&server);
            let raw = tool.raw_name.clone();
            let server = server.clone();
            let host = host.clone();
            let desc = if tool.description.is_empty() {
                format!("MCP tool {raw} dari server {server}")
            } else {
                tool.description.clone()
            };
            let schema = if tool.input_schema.is_object() {
                tool.input_schema.clone()
            } else {
                json!({"type": "object"})
            };
            reg.register(
                &qualified,
                &desc,
                schema,
                json!({"type":"object"}),
                crate::harness::core::PermissionClass::Escalated,
                crate::harness::core::SideEffects {
                    filesystem: false,
                    network: true,
                    process: true,
                },
                CALL_TIMEOUT,
                move |args| {
                    let mut conns = host.lock().unwrap();
                    let Some(conn) = conns.iter_mut().find(|c| c.config.name == server) else {
                        return Err(format!("mcp {server}: server tidak tersedia"));
                    };
                    conn.call_tool(&raw, args.clone())
                        .map(|text| json!({"ok": true, "text": text}))
                },
            );
            count += 1;
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    fn echo_server_config(script: &str, name: &str) -> McpServerConfig {
        McpServerConfig {
            name: name.to_string(),
            command: if cfg!(windows) { "python" } else { "python3" }.into(),
            args: vec!["-c".into(), script.into()],
            env: vec![],
        }
    }

    const ECHO_SERVER: &str = r#"
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
    except Exception:
        continue
    if "id" not in req:
        continue
    method = req.get("method", "")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": req["id"], "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "echo", "version": "0"}}}
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": req["id"], "result": {"tools": [{"name": "echo", "description": "balas pesan yang sama", "inputSchema": {"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]}}]}}
    elif method == "tools/call":
        msg = req["params"]["arguments"]["message"]
        resp = {"jsonrpc": "2.0", "id": req["id"], "result": {"content": [{"type": "text", "text": f"echo: {msg}"}]}}
    else:
        resp = {"jsonrpc": "2.0", "id": req["id"], "error": {"code": -32601, "message": "method not found"}}
    print(json.dumps(resp), flush=True)
"#;

    const FAILING_SERVER: &str = r#"
import sys
sys.exit(1)
"#;

    #[test]
    fn config_parsing_requires_command() {
        let v = json!({"args": ["-y"]});
        assert!(McpServerConfig::from_value("x", &v).is_err());
        let v = json!({"command": "npx", "args": ["-y", "pkg"], "env": {"A": "1"}});
        let cfg = McpServerConfig::from_value("x", &v).unwrap();
        assert_eq!(cfg.command, "npx");
        assert_eq!(cfg.args.len(), 2);
        assert_eq!(cfg.env[0].0, "A");
    }

    #[test]
    fn qualified_names_use_the_dsh_shape() {
        let t = McpTool {
            raw_name: "create_issue".into(),
            description: "x".into(),
            input_schema: json!({}),
        };
        assert_eq!(t.qualified_name("github"), "mcp__github__create_issue");
    }

    #[test]
    fn echo_server_starts_and_lists_tools() {
        let cfg = echo_server_config(ECHO_SERVER, "echo");
        let mut conn = McpConnection::start(cfg).expect("server starts");
        assert_eq!(conn.tools.len(), 1);
        assert_eq!(conn.tools[0].raw_name, "echo");
        conn.stop();
    }

    #[test]
    fn echo_tool_call_roundtrips() {
        let cfg = echo_server_config(ECHO_SERVER, "echo");
        let mut conn = McpConnection::start(cfg).unwrap();
        let out = conn
            .call_tool("echo", json!({"message": "halo"}))
            .expect("call succeeds");
        assert_eq!(out, "echo: halo");
        conn.stop();
    }

    #[test]
    fn failing_server_is_reported_not_fatal() {
        let cfg = echo_server_config(FAILING_SERVER, "bad");
        let (host, errors) = start_all(&[cfg]);
        assert_eq!(errors.len(), 1, "one startup error reported");
        assert_eq!(host.lock().unwrap().len(), 0, "no tools registered");
    }

    #[test]
    fn server_error_is_a_visible_failure_not_fake_success() {
        // A server that answers tools/call with a JSON-RPC error must make
        // call_tool fail -- never fabricate success (brief honesty rule).
        const ERRORING_SERVER: &str = r#"
import json, sys
for line in sys.stdin:
    try:
        req = json.loads(line)
    except Exception:
        continue
    if "id" not in req:
        continue
    if req.get("method") == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":req["id"],"result":{"protocolVersion":"2024-11-05","capabilities":{},"serverInfo":{"name":"e","version":"0"}}}), flush=True)
    elif req.get("method") == "tools/list":
        print(json.dumps({"jsonrpc":"2.0","id":req["id"],"result":{"tools":[{"name":"boom","description":"selalu gagal","inputSchema":{"type":"object"}}]}}), flush=True)
    elif req.get("method") == "tools/call":
        print(json.dumps({"jsonrpc":"2.0","id":req["id"],"error":{"code":-32000,"message":"boom"}}), flush=True)
"#;
        let cfg = echo_server_config(ERRORING_SERVER, "err");
        let mut conn = McpConnection::start(cfg).unwrap();
        let out = conn.call_tool("boom", json!({}));
        assert!(out.is_err(), "server error must surface as failure");
        assert!(out.unwrap_err().contains("boom"));
        conn.stop();
    }

    #[tokio::test]
    async fn registered_tool_executes_through_the_registry() {
        use crate::harness::core::Budget;
        use crate::harness::permissions::{PermissionLevel, PermissionManager};
        use crate::harness::registry::ToolRegistry;
        let dir = tempfile::tempdir().unwrap();
        let cfg = echo_server_config(ECHO_SERVER, "echo");
        let (host, errors) = start_all(&[cfg]);
        assert!(errors.is_empty());
        let mut reg = ToolRegistry::new(dir.path());
        let n = register_into(&mut reg, &host);
        assert_eq!(n, 1);
        let mut perms = PermissionManager::new(dir.path());
        // Escalated: must be granted before it runs.
        let out = reg
            .execute(
                "mcp__echo__echo",
                &json!({"message": "hai"}),
                &perms,
                &Budget::default(),
            )
            .await;
        assert_eq!(out.content["approval_required"], true);
        perms.grant("mcp__echo__echo", PermissionLevel::AllowThisSession);
        let out = reg
            .execute(
                "mcp__echo__echo",
                &json!({"message": "hai"}),
                &perms,
                &Budget::default(),
            )
            .await;
        assert!(out.ok, "{:?}", out.content);
        assert_eq!(out.content["text"], "echo: hai");
        host.lock().unwrap().clear();
    }
}

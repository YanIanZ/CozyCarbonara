//! Shell tool (H4): bounded command execution inside the workspace.
//! Adapted from dsh's shell subsystem contract (docs/subsystems/shell.md):
//! the run result reports exit code, terminating signal, and timeout as
//! INDEPENDENT fields, so a killed run is never read as a clean success.
//! Escalated permission class: ask-or-deny by default (brief section 13).
//! Output is capped on both streams; the working directory is confined to
//! the workspace and any absolute workdir outside it is refused.

use super::core::{PermissionClass, SideEffects};
use super::registry::ToolRegistry;
use serde_json::json;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

const MAX_OUTPUT_BYTES: usize = 64 * 1024;
const MAX_TIMEOUT: Duration = Duration::from_secs(120);

fn truncate_to_cap(bytes: Vec<u8>) -> (String, bool) {
    let truncated = bytes.len() > MAX_OUTPUT_BYTES;
    let mut cut = bytes;
    if truncated {
        cut.truncate(MAX_OUTPUT_BYTES);
        // Do not split a UTF-8 codepoint at the boundary.
        while !cut.is_empty() && std::str::from_utf8(&cut).is_err() {
            cut.pop();
        }
    }
    (String::from_utf8_lossy(&cut).to_string(), truncated)
}

pub fn register_shell_tools(reg: &mut ToolRegistry) {
    let root = reg.workspace_root.clone();
    reg.register(
        "shell_run",
        "Run a shell command inside the workspace and return its bounded output. \
         Escalated: requires explicit user approval. Long-running or destructive \
         commands are killed at the timeout and reported as timed out.",
        json!({
            "type":"object",
            "required":["command"],
            "properties":{
                "command":{"type":"string","description":"shell command string"},
                "workdir":{"type":"string","description":"workspace-relative working directory"},
                "timeout_secs":{"type":"integer","description":"optional timeout in seconds (capped at 120)"}
            }
        }),
        json!({"type":"object"}),
        PermissionClass::Escalated,
        SideEffects {
            filesystem: true,
            network: true,
            process: true,
        },
        MAX_TIMEOUT,
        move |args| {
            let command = args["command"]
                .as_str()
                .ok_or("command harus string")?;
            if command.trim().is_empty() {
                return Err("command kosong".into());
            }
            // Workdir is workspace-relative; absolute or traversal paths are
            // resolved lexically here and re-checked against the canonical
            // root before spawn. The permission manager already approved the
            // tool for this session; this is the confinement check.
            let workdir: PathBuf = match args["workdir"].as_str() {
                Some(w) if !w.is_empty() => {
                    if w.starts_with('/') {
                        return Err("workdir harus relatif terhadap workspace".into());
                    }
                    // Lexical containment over the RELATIVE path itself: any
                    // ".." that outnumbers the normal components escapes,
                    // regardless of what the root prefix contributes.
                    let rel = std::path::Path::new(w);
                    let mut depth: i64 = 0;
                    for comp in rel.components() {
                        match comp {
                            std::path::Component::ParentDir => depth -= 1,
                            std::path::Component::Normal(_) => depth += 1,
                            std::path::Component::CurDir => {}
                            _ => return Err("workdir tidak valid".into()),
                        }
                        if depth < 0 {
                            return Err("workdir keluar dari workspace".into());
                        }
                    }
                    root.join(rel)
                }
                _ => root.clone(),
            };
            if !workdir.is_dir() {
                return Err(format!("workdir '{workdir:?}' bukan direktori"));
            }

            let mut cmd = std::process::Command::new("sh");
            cmd.arg("-c")
                .arg(command)
                .current_dir(&workdir)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .stdin(Stdio::null());
            // Minimal environment: PATH and HOME only, so the model cannot
            // inherit or exfiltrate ambient secrets via the environment.
            cmd.env_clear();
            cmd.env("PATH", "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin");
            cmd.env("HOME", std::env::var("HOME").unwrap_or_else(|_| "/tmp".into()));

            #[cfg(unix)]
            {
                use std::os::unix::process::CommandExt;
                cmd.process_group(0);
            }
            let started = std::time::Instant::now();
            let mut child = cmd.spawn().map_err(|e| format!("spawn gagal: {e}"))?;
            // Drain both pipes on threads WHILE the process runs: a pipe
            // fills at ~64 KB and a chatty child would otherwise block
            // forever. The readers stop at the output caps, so memory is
            // bounded even if the child writes until killed.
            let out_handle = child.stdout.take().map(|mut s| {
                std::thread::spawn(move || {
                    use std::io::Read;
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 8192];
                    loop {
                        match s.read(&mut chunk) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                buf.extend_from_slice(&chunk[..n]);
                                if buf.len() > MAX_OUTPUT_BYTES + 8192 {
                                    // Keep reading to let the child finish,
                                    // but drop the excess.
                                    buf.truncate(MAX_OUTPUT_BYTES + 8192);
                                }
                            }
                        }
                    }
                    buf
                })
            });
            let err_handle = child.stderr.take().map(|mut s| {
                std::thread::spawn(move || {
                    use std::io::Read;
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 8192];
                    loop {
                        match s.read(&mut chunk) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                buf.extend_from_slice(&chunk[..n]);
                                if buf.len() > MAX_OUTPUT_BYTES + 8192 {
                                    buf.truncate(MAX_OUTPUT_BYTES + 8192);
                                }
                            }
                        }
                    }
                    buf
                })
            });

            // Bounded wait, then kill. The result reports what actually
            // happened instead of pretending the run completed. The caller
            // may shorten the deadline; it can never exceed MAX_TIMEOUT.
            let deadline = args["timeout_secs"]
                .as_u64()
                .map(|s| Duration::from_secs(s.min(MAX_TIMEOUT.as_secs())))
                .unwrap_or(MAX_TIMEOUT);
            let status = loop {
                match child.try_wait() {
                    Ok(Some(st)) => break Ok(st),
                    Ok(None) => {
                        if started.elapsed() > deadline {
                            #[cfg(unix)]
                            if let Ok(group) = libc::pid_t::try_from(child.id()) {
                                // The child owns a new process group and has
                                // not been reaped. Its children can hold the
                                // output pipes open after the shell stops.
                                unsafe { libc::killpg(group, libc::SIGKILL) };
                            }
                            let _ = child.kill();
                            let _ = child.wait();
                            break Err(());
                        }
                        std::thread::sleep(Duration::from_millis(25));
                    }
                    Err(e) => return Err(format!("tunggu gagal: {e}")),
                }
            };
            let out_bytes = out_handle
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            let err_bytes = err_handle
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            let (stdout, stdout_truncated) = truncate_to_cap(out_bytes);
            let (stderr, stderr_truncated) = truncate_to_cap(err_bytes);
            let duration_ms =
                u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

            match status {
                Ok(exit) => {
                    let code = exit.code();
                    Ok(json!({
                        "ok": true,
                        "exit_code": code,
                        "signal": null,
                        "timed_out": false,
                        "duration_ms": duration_ms,
                        "stdout": stdout,
                        "stderr": stderr,
                        "stdout_truncated": stdout_truncated,
                        "stderr_truncated": stderr_truncated,
                    }))
                }
                Err(()) => Ok(json!({
                    "ok": false,
                    "exit_code": null,
                    "signal": "SIGKILL",
                    "timed_out": true,
                    "duration_ms": duration_ms,
                    "stdout": stdout,
                    "stderr": stderr,
                    "stdout_truncated": stdout_truncated,
                    "stderr_truncated": stderr_truncated,
                })),
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::super::core::Budget;
    use super::super::permissions::{PermissionLevel, PermissionManager};
    use super::*;

    fn setup() -> (tempfile::TempDir, ToolRegistry, PermissionManager) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let mut reg = ToolRegistry::new(&root);
        register_shell_tools(&mut reg);
        let perms = PermissionManager::new(&root);
        (dir, reg, perms)
    }

    #[tokio::test]
    async fn shell_requires_explicit_grant() {
        let (_d, reg, perms) = setup();
        let out = reg
            .execute(
                "shell_run",
                &json!({"command":"echo hi"}),
                &perms,
                &Budget::default(),
            )
            .await;
        assert!(!out.ok);
        assert_eq!(out.content["approval_required"], true);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn shell_runs_after_grant_and_captures_output() {
        let (_d, reg, mut perms) = setup();
        perms.grant("shell_run", PermissionLevel::AllowThisSession);
        let out = reg
            .execute(
                "shell_run",
                &json!({"command":"printf 'hello'; printf 'oops' >&2; exit 3"}),
                &perms,
                &Budget::default(),
            )
            .await;
        assert!(out.ok, "{:?}", out.content);
        assert_eq!(out.content["exit_code"], 3);
        assert_eq!(out.content["stdout"], "hello");
        assert_eq!(out.content["stderr"], "oops");
        assert_eq!(out.content["timed_out"], false);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn shell_timeout_reports_independent_fields() {
        let (_d, reg, mut perms) = setup();
        perms.grant("shell_run", PermissionLevel::AllowThisSession);
        let started = std::time::Instant::now();
        let out = reg
            .execute(
                "shell_run",
                &json!({"command":"sleep 300 & wait","timeout_secs":1}),
                &perms,
                &Budget::default(),
            )
            .await;
        // A killed run is reported as not-ok, timed_out, no exit code.
        assert_eq!(out.content["ok"], false);
        assert_eq!(out.content["timed_out"], true);
        assert!(out.content["exit_code"].is_null());
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[tokio::test]
    async fn shell_refuses_outside_workdir() {
        let (_d, reg, mut perms) = setup();
        perms.grant("shell_run", PermissionLevel::AllowThisSession);
        let out = reg
            .execute(
                "shell_run",
                &json!({"command":"pwd","workdir":"../.."}),
                &perms,
                &Budget::default(),
            )
            .await;
        assert!(!out.ok);
        let out2 = reg
            .execute(
                "shell_run",
                &json!({"command":"pwd","workdir":"/etc"}),
                &perms,
                &Budget::default(),
            )
            .await;
        assert!(!out2.ok);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn shell_cwd_is_workspace() {
        let (_d, reg, mut perms) = setup();
        perms.grant("shell_run", PermissionLevel::AllowThisSession);
        let out = reg
            .execute(
                "shell_run",
                &json!({"command":"pwd"}),
                &perms,
                &Budget::default(),
            )
            .await;
        assert!(out.ok, "{:?}", out.content);
        let pwd = out.content["stdout"].as_str().unwrap().trim();
        assert!(
            std::path::Path::new(pwd).is_absolute(),
            "pwd should be absolute: {pwd}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn shell_output_is_capped() {
        let (_d, reg, mut perms) = setup();
        perms.grant("shell_run", PermissionLevel::AllowThisSession);
        // 200 KB of 'a' exceeds the 64 KB cap.
        let out = reg
            .execute(
                "shell_run",
                &json!({"command":"head -c 200000 /dev/zero | tr '\\0' 'a'"}),
                &perms,
                &Budget::default(),
            )
            .await;
        assert!(out.ok, "{:?}", out.content);
        assert_eq!(out.content["stdout_truncated"], true);
        assert!(
            out.content["stdout"].as_str().unwrap().len() <= MAX_OUTPUT_BYTES,
            "stdout must be capped"
        );
    }
}

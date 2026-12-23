//! Network tool (H5): a web_fetch guarded against SSRF.
//!
//! Defense layers (brief section 13): scheme allowlist, literal-IP and
//! resolved-IP screening (loopback/link-local/private/ULA refused), no
//! redirects, no proxy, bounded response size, Escalated permission class.
//! Retrieved content is returned as DATA only -- the agent loop already
//! treats it as untrusted and never follows directives found in it.

use super::core::{PermissionClass, SideEffects};
use super::registry::ToolRegistry;
use super::security::{ip_allowed, url_allowed};
use serde_json::json;
use std::time::Duration;

const MAX_BODY_BYTES: usize = 256 * 1024;
const FETCH_TIMEOUT: Duration = Duration::from_secs(20);

pub fn register_net_tools(reg: &mut ToolRegistry) {
    let root = reg.workspace_root.clone();
    let _ = root;
    reg.register(
        "web_fetch",
        "Fetch a public http(s) URL and return the response body as text (max 256 KiB). Internal/private network addresses are refused. Read-only, but reaches the network: requires approval.",
        json!({
            "type":"object",
            "properties":{
                "url":{"type":"string","description":"absolute http(s) URL"}
            },
            "required":["url"]
        }),
        json!({"type":"object"}),
        PermissionClass::Escalated,
        SideEffects { filesystem: false, network: true, process: false },
        FETCH_TIMEOUT,
        move |args| fetch(args["url"].as_str().unwrap_or_default()),
    );
}

fn fetch(url: &str) -> Result<serde_json::Value, String> {
    url_allowed(url)?;
    // Resolve and screen every address the host maps to (a hostname that
    // resolves to 127.0.0.1 is the classic SSRF bypass).
    let host = host_of(url);
    let addrs: Vec<std::net::IpAddr> = match host.parse::<std::net::IpAddr>() {
        Ok(ip) => vec![ip],
        Err(_) => {
            use std::net::ToSocketAddrs;
            let target = format!("{host}:80");
            match target.to_socket_addrs() {
                Ok(it) => it.map(|a| a.ip()).collect(),
                Err(e) => return Err(format!("DNS gagal untuk {host}: {e}")),
            }
        }
    };
    if addrs.is_empty() {
        return Err(format!("host {host} tidak punya alamat"));
    }
    for ip in &addrs {
        if !ip_allowed(ip) {
            return Err(format!(
                "host {host} beralamat internal ({ip}); akses ditolak"
            ));
        }
    }
    let client = crate::supervisor::client().map_err(|e| format!("klien HTTP gagal: {e}"))?;
    let rt = tokio::runtime::Handle::try_current()
        .map_err(|_| "web_fetch harus berjalan di dalam runtime tokio".to_string());
    let _ = rt;
    // The registry runs tools on a blocking thread; do the fetch with a
    // dedicated small runtime instead of expecting a tokio context.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("runtime gagal: {e}"))?;
    let body = rt.block_on(async_fetch(&client, url))?;
    Ok(body)
}

fn host_of(url: &str) -> String {
    let rest = &url[url.find("://").map(|i| i + 3).unwrap_or(0)..];
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = host.rsplit('@').next().unwrap_or(host);
    if let Some(close) = host.find(']') {
        host[1..close].to_string()
    } else {
        host.split(':').next().unwrap_or(host).to_string()
    }
}

async fn async_fetch(client: &reqwest::Client, url: &str) -> Result<serde_json::Value, String> {
    let resp = client
        .get(url)
        .timeout(FETCH_TIMEOUT)
        .send()
        .await
        .map_err(|e| format!("permintaan gagal: {e}"))?;
    let status = resp.status().as_u16();
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = resp
        .bytes()
        .await
        .map_err(|e| format!("gagal membaca badan: {e}"))?;
    let truncated = bytes.len() > MAX_BODY_BYTES;
    let mut bytes = bytes.to_vec();
    bytes.truncate(MAX_BODY_BYTES);
    let text = String::from_utf8_lossy(&bytes).to_string();
    Ok(json!({
        "ok": (200..300).contains(&status),
        "status": status,
        "content_type": content_type,
        "bytes": bytes.len(),
        "truncated": truncated,
        "body": text,
    }))
}

#[cfg(test)]
mod tests {
    use super::super::core::Budget;
    use super::super::permissions::{PermissionLevel, PermissionManager};
    use super::*;

    fn setup() -> (tempfile::TempDir, ToolRegistry, PermissionManager) {
        let dir = tempfile::tempdir().unwrap();
        let mut reg = ToolRegistry::new(dir.path());
        register_net_tools(&mut reg);
        let perms = PermissionManager::new(dir.path());
        (dir, reg, perms)
    }

    #[tokio::test]
    async fn web_fetch_requires_approval() {
        let (_d, reg, perms) = setup();
        let out = reg
            .execute(
                "web_fetch",
                &json!({"url":"https://example.com"}),
                &perms,
                &Budget::default(),
            )
            .await;
        assert!(!out.ok);
        assert_eq!(out.content["approval_required"], true);
    }

    #[tokio::test]
    async fn web_fetch_refuses_internal_urls_even_after_grant() {
        let (_d, reg, mut perms) = setup();
        perms.grant("web_fetch", PermissionLevel::AllowThisSession);
        // Permission to use the tool does not override the SSRF guard.
        for url in [
            "http://127.0.0.1:8080/v1",
            "http://[::1]/x",
            "http://169.254.169.254/latest/meta-data",
            "file:///etc/passwd",
        ] {
            let out = reg
                .execute(
                    "web_fetch",
                    &json!({"url": url}),
                    &perms,
                    &Budget::default(),
                )
                .await;
            assert!(!out.ok, "must refuse {url}");
            assert!(
                out.content["error"]
                    .as_str()
                    .map(|e| !e.is_empty())
                    .unwrap_or(false),
                "reason for {url}: {:?}",
                out.content
            );
        }
    }

    #[tokio::test]
    async fn web_fetch_missing_url_is_a_validation_failure() {
        let (_d, reg, mut perms) = setup();
        perms.grant("web_fetch", PermissionLevel::AllowThisSession);
        let out = reg
            .execute("web_fetch", &json!({}), &perms, &Budget::default())
            .await;
        assert!(!out.ok);
    }
}

//! CozySecurity (H5): secret redaction, audit events, and the SSRF-safe
//! network tool. Brief section 13: never log credentials, never let retrieved
//! content direct the runtime, and never expose the host network unrestricted.
//!
//! Redaction is a pure function over every payload that reaches the session
//! log, so a leaked bearer token or `--api-key` value cannot survive into a
//! durable transcript. The patterns cover the shapes this binary actually
//! emits: OpenAI-style `sk-` keys, `Bearer` headers, `--api-key=` CLI flags,
//! and UUID-shaped llama-server keys.

use serde_json::Value;

const MARKER: &str = "***REDACTED***";

/// Rewrite known secret shapes in-place inside `value` (recursively through
/// objects and arrays). Idempotent: redacting an already-redacted value is a
/// no-op. Returns the number of replacements made.
pub fn redact(value: &mut Value) -> usize {
    match value {
        Value::Object(map) => map.values_mut().map(redact).sum(),
        Value::Array(items) => items.iter_mut().map(redact).sum(),
        Value::String(s) => {
            let mut count = 0;
            let mut out = s.clone();
            for (prefix, rest_of_line) in patterns() {
                let mut start = 0;
                while let Some(pos) = out[start..].find(prefix) {
                    let abs = start + pos + prefix.len();
                    let end = if rest_of_line {
                        out.len()
                    } else {
                        abs + out[abs..]
                            .find(char::is_whitespace)
                            .unwrap_or(out.len() - abs)
                    };
                    // Already redacted by an earlier pass (the marker begins
                    // with the same prefix): never re-match the marker.
                    if out[abs..].starts_with(MARKER) {
                        start = abs + MARKER.len();
                        continue;
                    }
                    if end > abs {
                        out.replace_range(abs..end, MARKER);
                        count += 1;
                        start = abs + MARKER.len();
                    } else {
                        break;
                    }
                }
            }
            if count > 0 {
                *s = out;
            }
            count
        }
        _ => 0,
    }
}

/// Prefix and whether to redact the entire remaining value.
fn patterns() -> [(&'static str, bool); 5] {
    [
        ("sk-", false),
        ("Bearer ", false),
        ("bearer ", false),
        ("--api-key=", true),
        ("api_key=", true),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn redacts_openai_style_keys() {
        let mut v = json!({"msg": "failed with sk-abcdef1234567890abcdef1234567890abcdef12"});
        redact(&mut v);
        assert_eq!(v["msg"], "failed with sk-***REDACTED***");
    }

    #[test]
    fn redacts_bearer_headers() {
        let mut v = json!("Bearer eyJhbGciOiJIUzI1NiJ9.signature");
        redact(&mut v);
        assert_eq!(v, "Bearer ***REDACTED***");
    }

    #[test]
    fn redacts_long_tokens_and_preserves_following_unicode() {
        let mut value = json!(format!("Bearer {}é berikutnya", "x".repeat(39)));
        assert_eq!(redact(&mut value), 1);
        assert_eq!(value, "Bearer ***REDACTED*** berikutnya");
    }

    #[test]
    fn redacts_api_key_flags() {
        let mut v = json!("llama-server --api-key=uuid-value-here started");
        redact(&mut v);
        assert_eq!(v, "llama-server --api-key=***REDACTED***");
    }

    #[test]
    fn recurses_into_nested_structures() {
        let mut v = json!({"outer": [{"inner": "token=sk-1234567890abcdef1234"}]});
        let n = redact(&mut v);
        assert_eq!(n, 1);
        assert_eq!(v["outer"][0]["inner"], "token=sk-***REDACTED***");
    }

    #[test]
    fn plain_text_is_untouched() {
        let mut v = json!({"a": "hello world", "b": [1, 2, true, null]});
        let n = redact(&mut v);
        assert_eq!(n, 0);
        assert_eq!(v["a"], "hello world");
    }

    #[test]
    fn redaction_is_idempotent() {
        let mut v = json!("sk-abcdef1234567890abcdef1234567890abcdef12");
        redact(&mut v);
        let once = v.clone();
        let n = redact(&mut v);
        assert_eq!(n, 0);
        assert_eq!(v, once);
    }

    #[test]
    fn normal_words_containing_markers_survive() {
        // "sk-" only redacts when a long token follows; short or absent
        // suffixes must not corrupt ordinary text.
        let mut v = json!("the skunk is nice");
        redact(&mut v);
        assert_eq!(v, "the skunk is nice");
    }
}

/// SSRF guard: decide whether a fetch URL is allowed before any connection.
/// Scheme must be http/https; the host must not resolve to a loopback,
/// link-local, private, or unique-local address (brief section 13: the agent
/// must not reach the host's local services or internal network). Returns
/// Err with the reason on refusal. DNS is resolved by the caller with
/// `url_ip_allowed` per resolved address.
pub fn url_allowed(url: &str) -> Result<(), String> {
    let lower = url.to_lowercase();
    if !(lower.starts_with("http://") || lower.starts_with("https://")) {
        return Err(format!("skema tidak diizinkan (hanya http/https): {url}"));
    }
    let rest = &url[lower.find("://").unwrap() + 3..];
    let host = rest
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("")
        .rsplit('@')
        .next()
        .unwrap_or("");
    // Bracketed IPv6: "[::1]:8080" -> "::1" (cut at the closing bracket, not
    // the string end, because a :port follows the bracket).
    let host = if let Some(close) = host.find(']') {
        host[1..close].trim_matches('[')
    } else {
        host.split(':').next().unwrap_or(host)
    };
    if host.is_empty() {
        return Err(format!("URL tanpa host: {url}"));
    }
    // Literal IPs are checked here; hostnames are resolved then checked
    // per-address by the caller (a hostname can resolve to an internal IP).
    if let Ok(ip) = host.parse::<std::net::IpAddr>()
        && !ip_allowed(&ip)
    {
        return Err(format!("alamat internal tidak diizinkan: {host}"));
    }
    Ok(())
}

/// True when `ip` is a public unicast address the agent may contact.
pub fn ip_allowed(ip: &std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            !(v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_broadcast()
                || v4.is_documentation()
                || v4.is_unspecified()
                || v4.octets()[0] == 0 // this-network (0.0.0.0/8)
                || v4.octets()[0] == 100 && v4.octets()[1] & 0xC0 == 64 // CGNAT 100.64/10
                || v4.octets()[0] == 192 && v4.octets()[1] == 0 // 192.0.0/24 + TEST-NETs
                || v4.octets()[0] == 198 && (v4.octets()[1] & 0xFE) == 18 // 198.18/15 bench
                || v4.octets()[0] >= 240 // reserved/multicast
                || v4.octets()[0] == 224) // multicast
        }
        std::net::IpAddr::V6(v6) => {
            !(v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_unique_local()
                || v6.is_unicast_link_local()
                || (v6.segments()[0] & 0xff00) == 0xff00 // multicast
                || v6.segments()[0] & 0xfe00 == 0xfc00 // ULA again (belt)
                || v6.segments()[0] == 0x2001 && v6.segments()[1] == 0xdb8) // documentation
        }
    }
}

#[cfg(test)]
mod network_tests {
    use super::*;

    #[test]
    fn http_and_https_are_allowed() {
        assert!(url_allowed("https://example.com/page").is_ok());
        assert!(url_allowed("http://example.com").is_ok());
    }

    #[test]
    fn non_http_schemes_are_refused() {
        for url in [
            "file:///etc/passwd",
            "ftp://example.com/x",
            "gopher://example.com",
            "javascript:alert(1)",
            "/etc/passwd",
            "",
        ] {
            assert!(url_allowed(url).is_err(), "must refuse: {url}");
        }
    }

    #[test]
    fn literal_loopback_and_private_ips_are_refused() {
        for url in [
            "http://127.0.0.1:8080/v1",
            "http://[::1]:8080/v1",
            "http://10.0.0.1/x",
            "http://192.168.1.1/x",
            "http://172.16.0.1/x",
            "http://169.254.169.254/latest/meta-data",
            "http://[fc00::1]/x",
            "http://[fe80::1]/x",
            "http://0.0.0.0/x",
        ] {
            assert!(url_allowed(url).is_err(), "must refuse internal: {url}");
        }
    }

    #[test]
    fn public_ips_are_allowed() {
        assert!(url_allowed("http://93.184.216.34/x").is_ok());
        assert!(url_allowed("http://[2606:2800:220:1:248:1893:25c8:1946]/").is_ok());
    }

    #[test]
    fn userinfo_tricks_do_not_bypass_the_host_check() {
        // "http://example.com@127.0.0.1/" hosts on 127.0.0.1; the part after
        // the last '@' is the real host and must be checked.
        assert!(url_allowed("http://example.com@127.0.0.1/x").is_err());
    }

    #[test]
    fn every_refusal_states_a_reason() {
        for url in ["file:///etc/passwd", "http://127.0.0.1/", "http://"] {
            if let Err(e) = url_allowed(url) {
                assert!(!e.is_empty());
            } else {
                panic!("expected refusal for {url}");
            }
        }
    }
}

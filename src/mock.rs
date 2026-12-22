// Mock provider: deterministic, offline, no network. M0 placeholder for M1 real inference.

pub fn detect_backend() -> &'static str {
    // M0: compile-time target only. M1 performs a real runtime probe.
    if cfg!(target_os = "macos") {
        "metal(auto-detect-pending)"
    } else {
        "cpu(auto-detect-pending)"
    }
}

#[derive(Debug, Clone)]
pub struct MockResponse {
    pub content: String,
    pub finish_reason: String,
}

/// Deterministic mock: returns echo of input for smoke tests. No randomness.
pub fn mock_generate(prompt: &str) -> MockResponse {
    MockResponse {
        content: format!("[mock] {}", prompt),
        finish_reason: "stop".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_is_deterministic() {
        let a = mock_generate("halo");
        let b = mock_generate("halo");
        assert_eq!(a.content, b.content);
        assert_eq!(a.finish_reason, "stop");
    }

    #[test]
    fn mock_echoes() {
        assert_eq!(mock_generate("tes").content, "[mock] tes");
    }
}

//! CozyQwen model adapter (H2). Speaks the existing local llama-server
//! OpenAI-compatible protocol through the Supervisor, exposing streaming
//! text and structured tool-call extraction.
//!
//! Honesty rule (brief section 5): CozyQwen's native tool-calling support is
//! NOT assumed. The adapter requests OpenAI-style `tools`/`tool_choice`; if
//! the runtime answers with plain text, the adapter reports
//! `ToolCallParse::None` and the agent loop treats the run as chat-only
//! rather than fabricating calls. Capability is probed at runtime.

use crate::supervisor::Supervisor;
use serde_json::{Value, json};

/// One parsed tool call from a model response.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

/// What a completion turned out to contain.
#[derive(Debug, Clone, PartialEq)]
pub enum ToolCallParse {
    None,
    Calls(Vec<ParsedToolCall>),
}

/// One assistant turn: text, parsed tool calls, finish reason, usage.
#[derive(Debug, Clone)]
pub struct Completion {
    pub text: String,
    pub tool_calls: ToolCallParse,
    pub finish_reason: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
}

pub struct ModelAdapter<'a> {
    sup: &'a mut Supervisor,
}

/// Backend-agnostic completion client. `AgentRun` depends on this trait, so
/// tests can drive the loop against a mock model instead of real weights.
pub trait ModelClient {
    fn complete(
        &mut self,
        messages: &[Value],
        tools: &Value,
        timeout: std::time::Duration,
    ) -> impl std::future::Future<Output = anyhow::Result<Completion>> + Send;
}

/// Extract OpenAI-style tool_calls from a response message. Returns
/// `ToolCallParse::None` for plain chat and for malformed entries, so the
/// caller never guesses.
pub fn parse_tool_calls(message: &Value) -> ToolCallParse {
    let Some(calls) = message.get("tool_calls").and_then(|c| c.as_array()) else {
        return ToolCallParse::None;
    };
    let mut out = Vec::new();
    for call in calls {
        let (Some(name), Some(args)) = (
            call.get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str()),
            call.get("function").and_then(|f| f.get("arguments")),
        ) else {
            continue;
        };
        // Arguments arrive as a JSON string in OpenAI protocol; accept a
        // pre-parsed object too, but never regex-scrape content text.
        let arguments = match args {
            Value::String(s) => match serde_json::from_str::<Value>(s) {
                Ok(v) => v,
                Err(_) => continue,
            },
            v @ Value::Object(_) => v.clone(),
            _ => continue,
        };
        out.push(ParsedToolCall {
            id: call
                .get("id")
                .and_then(|i| i.as_str())
                .unwrap_or_default()
                .to_string(),
            name: name.to_string(),
            arguments,
        });
    }
    if out.is_empty() {
        ToolCallParse::None
    } else {
        ToolCallParse::Calls(out)
    }
}

impl<'a> ModelAdapter<'a> {
    pub fn new(sup: &'a mut Supervisor) -> Self {
        Self { sup }
    }
}

impl ModelClient for ModelAdapter<'_> {
    fn complete(
        &mut self,
        messages: &[Value],
        tools: &Value,
        timeout: std::time::Duration,
    ) -> impl std::future::Future<Output = anyhow::Result<Completion>> + Send {
        self.complete_impl(messages, tools, timeout)
    }
}

impl ModelAdapter<'_> {
    /// One non-streaming completion against local CozyQwen. Tool schemas are
    /// injected only when `tools` is non-empty (brief section 14).
    async fn complete_impl(
        &mut self,
        messages: &[Value],
        tools: &Value,
        timeout: std::time::Duration,
    ) -> anyhow::Result<Completion> {
        let mut body = json!({ "messages": messages, "stream": false });
        if let Value::Array(items) = tools
            && !items.is_empty()
        {
            body["tools"] = tools.clone();
            body["tool_choice"] = json!("auto");
        }
        let url = format!("http://127.0.0.1:{}/v1/chat/completions", self.sup.port);
        let resp = crate::supervisor::client()?
            .post(&url)
            .bearer_auth(&self.sup.key)
            .json(&body)
            .timeout(timeout)
            .send()
            .await?;
        let status = resp.status();
        let payload: Value = resp.json().await?;
        if !status.is_success() {
            anyhow::bail!("llama-server {status}: {payload}");
        }
        let message = payload
            .pointer("/choices/0/message")
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("respons tanpa pesan"))?;
        let finish_reason = payload
            .pointer("/choices/0/finish_reason")
            .and_then(|f| f.as_str())
            .unwrap_or("stop")
            .to_string();
        let text = message
            .get("content")
            .and_then(|c| c.as_str())
            .unwrap_or("")
            .to_string();
        let tool_calls = parse_tool_calls(&message);
        Ok(Completion {
            text,
            tool_calls,
            finish_reason,
            prompt_tokens: payload["usage"]["prompt_tokens"].as_u64().unwrap_or(0),
            completion_tokens: payload["usage"]["completion_tokens"].as_u64().unwrap_or(0),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_text_parses_as_none() {
        let msg = json!({"role": "assistant", "content": "halo"});
        assert_eq!(parse_tool_calls(&msg), ToolCallParse::None);
    }

    #[test]
    fn well_formed_tool_calls_parse() {
        let msg = json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "file_read", "arguments": "{\"path\": \"a.rs\"}"}}
            ]
        });
        match parse_tool_calls(&msg) {
            ToolCallParse::Calls(calls) => {
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].name, "file_read");
                assert_eq!(calls[0].arguments["path"], "a.rs");
                assert_eq!(calls[0].id, "c1");
            }
            ToolCallParse::None => panic!("should parse"),
        }
    }

    #[test]
    fn malformed_arguments_are_skipped_not_fabricated() {
        let msg = json!({
            "role": "assistant",
            "tool_calls": [
                {"id": "c1", "function": {"name": "file_read", "arguments": "{not json"}},
                {"id": "c2", "function": {"name": "file_read", "arguments": "{\"path\": \"b.rs\"}"}}
            ]
        });
        match parse_tool_calls(&msg) {
            ToolCallParse::Calls(calls) => {
                assert_eq!(calls.len(), 1, "broken call dropped, valid kept");
                assert_eq!(calls[0].id, "c2");
            }
            ToolCallParse::None => panic!("valid call should survive"),
        }
    }

    #[test]
    fn object_arguments_accepted() {
        let msg = json!({
            "tool_calls": [
                {"id": "c", "function": {"name": "t", "arguments": {"path": "x"}}}
            ]
        });
        match parse_tool_calls(&msg) {
            ToolCallParse::Calls(calls) => assert_eq!(calls[0].arguments["path"], "x"),
            ToolCallParse::None => panic!("should parse"),
        }
    }

    #[test]
    fn empty_tool_array_is_none() {
        let msg = json!({"tool_calls": []});
        assert_eq!(parse_tool_calls(&msg), ToolCallParse::None);
    }
}

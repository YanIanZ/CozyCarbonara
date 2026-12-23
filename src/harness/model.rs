//! CozyQwen model adapter (H2). Speaks the existing local llama-server
//! OpenAI-compatible protocol through the Supervisor, extracting structured
//! tool calls from streamed completion messages.
//!
//! Honesty rule (brief section 5): CozyQwen's native tool-calling support is
//! NOT assumed. The adapter requests OpenAI-style `tools`/`tool_choice`; if
//! the runtime answers with plain text, the adapter reports a text turn.
//! Malformed batches are reported to the agent without executing any calls.

use crate::supervisor::Supervisor;
use serde_json::{Value, json};
use std::collections::HashSet;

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
    Invalid(&'static str),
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
    client: reqwest::Client,
    url: String,
    key: &'a str,
    model: Option<&'a str>,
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

/// Decode a complete batch atomically. Every call needs a unique correlation
/// ID and a JSON object that can be validated before dispatch.
pub fn parse_tool_calls(message: &Value) -> ToolCallParse {
    let field = &message["tool_calls"];
    if field.is_null() {
        return ToolCallParse::None;
    }
    let Some(calls) = field.as_array() else {
        return ToolCallParse::Invalid("tool_calls must be an array");
    };
    if calls.is_empty() {
        return ToolCallParse::None;
    }
    let mut out = Vec::with_capacity(calls.len());
    let mut ids = HashSet::with_capacity(calls.len());
    for call in calls {
        let Some(id) = call["id"].as_str().filter(|id| !id.trim().is_empty()) else {
            return ToolCallParse::Invalid("tool call ID missing");
        };
        if !ids.insert(id) {
            return ToolCallParse::Invalid("duplicate tool call ID");
        }
        if !call["type"].is_null() && call["type"] != "function" {
            return ToolCallParse::Invalid("unsupported tool call type");
        }
        let Some(name) = call["function"]["name"]
            .as_str()
            .filter(|name| !name.trim().is_empty())
        else {
            return ToolCallParse::Invalid("tool call function name missing");
        };
        let arguments = match &call["function"]["arguments"] {
            Value::String(raw) => serde_json::from_str(raw).unwrap_or(Value::Null),
            value => value.clone(),
        };
        if !arguments.is_object() {
            return ToolCallParse::Invalid("tool arguments must be a JSON object");
        }
        out.push(ParsedToolCall {
            id: id.to_owned(),
            name: name.to_owned(),
            arguments,
        });
    }
    ToolCallParse::Calls(out)
}

impl<'a> ModelAdapter<'a> {
    pub fn new(sup: &'a Supervisor) -> anyhow::Result<Self> {
        Self::loopback(sup.port, &sup.key, None)
    }

    pub(super) fn loopback(
        port: u16,
        key: &'a str,
        model: Option<&'a str>,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            client: crate::supervisor::client()?,
            url: format!("http://127.0.0.1:{port}/v1/chat/completions"),
            key,
            model,
        })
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
    /// Receive one completion over the local server's SSE transport.
    async fn complete_impl(
        &mut self,
        messages: &[Value],
        tools: &Value,
        timeout: std::time::Duration,
    ) -> anyhow::Result<Completion> {
        let mut body = json!({
            "messages": messages,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        if let Value::Array(items) = tools
            && !items.is_empty()
        {
            body["tools"] = tools.clone();
            body["tool_choice"] = json!("auto");
        }
        if let Some(model) = self.model {
            body["model"] = json!(model);
        }
        let mut request = self.client.post(&self.url);
        if !self.key.is_empty() {
            request = request.bearer_auth(self.key);
        }
        let resp = request.json(&body).timeout(timeout).send().await?;
        let status = resp.status();
        anyhow::ensure!(status.is_success(), "llama-server {status}");
        super::model_stream::read(resp).await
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
            other => panic!("expected calls, got {other:?}"),
        }
    }

    #[test]
    fn malformed_batch_never_partially_executes() {
        let msg = json!({
            "tool_calls": [
                {"id": "c1", "function": {"name": "file_read", "arguments": "{not json"}},
                {"id": "c2", "function": {"name": "file_read", "arguments": {"path": "b.rs"}}}
            ]
        });
        assert_eq!(
            parse_tool_calls(&msg),
            ToolCallParse::Invalid("tool arguments must be a JSON object")
        );
    }

    #[test]
    fn duplicate_ids_are_rejected() {
        let call = json!({"id": "same", "function": {"name": "file_read", "arguments": {}}});
        assert_eq!(
            parse_tool_calls(&json!({"tool_calls": [call.clone(), call]})),
            ToolCallParse::Invalid("duplicate tool call ID")
        );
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
            other => panic!("expected calls, got {other:?}"),
        }
    }

    #[test]
    fn empty_tool_array_is_none() {
        let msg = json!({"tool_calls": []});
        assert_eq!(parse_tool_calls(&msg), ToolCallParse::None);
    }
}

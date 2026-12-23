//! Incremental framing for llama-server's OpenAI-compatible SSE responses.

use super::model::{Completion, ToolCallParse, parse_tool_calls};
use anyhow::{Context, ensure};
use futures::StreamExt as _;
use serde_json::{Value, json};
use std::collections::BTreeMap;

const MAX_RESPONSE_BYTES: usize = 2 * 1024 * 1024;

#[derive(Default)]
struct ToolCall {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Default)]
struct CompletionStream {
    line: Vec<u8>,
    data: Vec<u8>,
    received: usize,
    calls: BTreeMap<u64, ToolCall>,
    text: String,
    finish_reason: Option<String>,
    usage: Value,
    done: bool,
}

pub(super) async fn read(response: reqwest::Response) -> anyhow::Result<Completion> {
    let mut bytes = response.bytes_stream();
    let mut completion = CompletionStream::default();
    while let Some(chunk) = bytes.next().await {
        completion.push(&chunk?)?;
        if completion.done {
            break;
        }
    }
    completion.finish()
}

impl CompletionStream {
    fn push(&mut self, bytes: &[u8]) -> anyhow::Result<()> {
        self.received = self.received.saturating_add(bytes.len());
        ensure!(
            self.received <= MAX_RESPONSE_BYTES,
            "llama-server SSE response too large"
        );
        for part in bytes.split_inclusive(|&b| b == b'\n') {
            self.line.extend_from_slice(part);
            if !part.ends_with(b"\n") {
                continue;
            }

            self.line.pop();
            let line = self.line.strip_suffix(b"\r").unwrap_or(&self.line);
            if line.is_empty() && !self.data.is_empty() {
                self.data.pop();
                let data = std::mem::take(&mut self.data);
                if data == b"[DONE]" {
                    self.done = true;
                    return Ok(());
                }
                self.ingest(
                    serde_json::from_slice(&data).context("invalid llama-server SSE JSON")?,
                )?;
            } else if let Some(data) = line.strip_prefix(b"data:") {
                self.data
                    .extend_from_slice(data.strip_prefix(b" ").unwrap_or(data));
                self.data.push(b'\n');
            }
            self.line.clear();
        }
        Ok(())
    }

    fn ingest(&mut self, event: Value) -> anyhow::Result<()> {
        ensure!(
            event["error"].is_null(),
            "llama-server returned a streaming error"
        );
        if event["usage"].is_object() {
            self.usage = event["usage"].clone();
        }
        let choice = &event["choices"][0];
        if let Some(reason) = choice["finish_reason"].as_str() {
            self.finish_reason = Some(reason.to_owned());
        }
        let delta = &choice["delta"];
        if let Some(content) = delta["content"].as_str() {
            self.text.push_str(content);
        }
        if let Some(calls) = delta["tool_calls"].as_array() {
            for call in calls {
                let index = call["index"].as_u64().context("tool delta has no index")?;
                ensure!(
                    call["type"].is_null() || call["type"] == "function",
                    "unsupported tool delta type"
                );
                let entry = self.calls.entry(index).or_default();
                entry.id.push_str(call["id"].as_str().unwrap_or_default());
                entry
                    .name
                    .push_str(call["function"]["name"].as_str().unwrap_or_default());
                entry
                    .arguments
                    .push_str(call["function"]["arguments"].as_str().unwrap_or_default());
            }
        } else {
            ensure!(delta["tool_calls"].is_null(), "invalid tool delta");
        }
        Ok(())
    }

    fn finish(self) -> anyhow::Result<Completion> {
        ensure!(self.done, "incomplete llama-server SSE response");
        let finish_reason = self
            .finish_reason
            .context("missing llama-server finish reason")?;
        let mut calls = Vec::with_capacity(self.calls.len());
        for (expected, (index, call)) in self.calls.into_iter().enumerate() {
            ensure!(index == expected as u64, "missing tool delta index");
            calls.push(json!({
                "id": call.id,
                "function": {"name": call.name, "arguments": call.arguments}
            }));
        }
        let mut tool_calls = parse_tool_calls(&json!({"tool_calls": calls}));
        if finish_reason == "tool_calls" && tool_calls == ToolCallParse::None {
            tool_calls = ToolCallParse::Invalid("tool call batch missing");
        }
        Ok(Completion {
            text: self.text,
            tool_calls,
            finish_reason,
            prompt_tokens: self.usage["prompt_tokens"].as_u64().unwrap_or(0),
            completion_tokens: self.usage["completion_tokens"].as_u64().unwrap_or(0),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reassembles_interleaved_calls_across_network_chunks() {
        let chunks = [
            json!({"choices":[{"delta":{"tool_calls":[
                {"index":1,"id":"c2","type":"function","function":{"name":"file_read","arguments":"{\"path\":\""}},
                {"index":0,"id":"c1","type":"function","function":{"name":"file_read","arguments":"{\"path\":\""}}
            ]}}]}),
            json!({"choices":[{"delta":{"tool_calls":[
                {"index":0,"function":{"arguments":"café.txt\"}"}},
                {"index":1,"function":{"arguments":"test.txt\"}"}}
            ]},"finish_reason":"tool_calls"}]}),
            json!({"choices":[],"usage":{"prompt_tokens":32,"completion_tokens":16}}),
        ];
        let mut wire: String = chunks
            .iter()
            .map(|chunk| format!("data: {chunk}\r\n\r\n"))
            .collect();
        wire.push_str("data: [DONE]\r\n\r\n");
        let mut stream = CompletionStream::default();
        for byte in wire.as_bytes() {
            stream.push(&[*byte]).unwrap();
        }
        let completion = stream.finish().unwrap();
        let ToolCallParse::Calls(calls) = completion.tool_calls else {
            panic!("expected structured tool calls");
        };
        assert_eq!(calls[0].id, "c1");
        assert_eq!(calls[0].arguments["path"], "café.txt");
        assert_eq!(calls[1].id, "c2");
        assert_eq!(calls[1].arguments["path"], "test.txt");
        assert_eq!(completion.prompt_tokens, 32);
        assert_eq!(completion.completion_tokens, 16);
    }

    #[test]
    fn rejects_disconnect_before_done() {
        let mut stream = CompletionStream::default();
        stream
            .push(b"data: {\"choices\":[{\"finish_reason\":\"tool_calls\"}]}\n\n")
            .unwrap();
        assert!(stream.finish().is_err());
    }
}

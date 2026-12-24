//! Real CLI process and loopback HTTP sockets. The tiny stand-in for llama-server
//! is built from this file without --test, with no model weights or dependencies.
#[cfg(not(test))]
fn main() -> std::io::Result<()> {
    use std::io::{Read, Write};
    use std::time::Duration;
    use std::{env, fs, net, thread};
    let option = |k: &str| env::args().skip_while(|a| a != k).nth(1).unwrap();
    assert!(env::args().any(|a| a == "--offline"));
    assert_eq!(option("--host"), "127.0.0.1");
    assert!(env::var_os("LLAMA_TEST_POISON").is_none());
    assert!(env::var_os("COZY_AGENT_TOKEN").is_none());
    let key = option("--api-key");
    fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open("starts.log")?
        .write_all(b"start\n")?;
    if fs::File::create_new("first-start").is_ok() {
        std::process::exit(9);
    }
    thread::spawn(|| {
        thread::sleep(Duration::from_secs(30));
        std::process::exit(8);
    });
    let server = net::TcpListener::bind(("127.0.0.1", option("--port").parse::<u16>().unwrap()))?;
    for incoming in server.incoming() {
        let mut conn = incoming?;
        conn.set_read_timeout(Some(Duration::from_secs(10)))?;
        let mut bytes = Vec::new();
        while !bytes.ends_with(b"\r\n\r\n") && bytes.len() < 8192 {
            let mut b = [0];
            conn.read_exact(&mut b)?;
            bytes.push(b[0]);
        }
        let headers = String::from_utf8(bytes).unwrap().to_ascii_lowercase();
        assert!(headers.contains(&format!("authorization: bearer {}", key)));
        if headers.starts_with("get /health ") {
            conn.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")?;
            continue;
        }
        assert!(headers.starts_with("post /v1/chat/completions "));
        let len = headers
            .lines()
            .find_map(|s| s.strip_prefix("content-length: "))
            .unwrap()
            .parse::<usize>()
            .unwrap();
        assert!(len < 16_384);
        let mut body = vec![0; len];
        conn.read_exact(&mut body)?;
        let body = String::from_utf8(body).unwrap();
        if body.contains("\"tools\":") {
            assert!(body.contains("\"stream\":true"));
            if body.contains("wait for cancellation") {
                fs::write("agent-started", b"ok")?;
                conn.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")?;
                match conn.read(&mut [0]) {
                    Ok(0) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => {}
                    _ => panic!("expected agent inference cancellation"),
                }
                fs::write("agent-cancelled", b"ok")?;
                continue;
            }
            let frames = if body.contains("\"role\":\"tool\"") {
                let evidence = fs::read_to_string("fixture.txt")?;
                assert!(body.contains(&evidence));
                [
                    r#"{"choices":[{"delta":{"content":"verified"},"finish_reason":null}]}"#,
                    r#"{"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
                ]
            } else {
                [
                    r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"file_read","arguments":"{\"path\":\"fixture.txt\"}"}}]},"finish_reason":null}]}"#,
                    r#"{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
                ]
            };
            conn.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
            )?;
            for frame in frames {
                write!(conn, "data: {frame}\n\n")?;
            }
            conn.write_all(b"data: [DONE]\n\n")?;
        } else if body.contains("\"stream\":true") {
            conn.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"id\":\"one\"}\n\n")?;
            match conn.read(&mut [0]) {
                Ok(0) => {}
                Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => {}
                _ => panic!("expected upstream cancellation"),
            }
            fs::write("cancelled", b"ok")?;
        } else {
            conn.write_all(b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\n\r\n{\"choices\":[{\"message\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}")?;
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::{fs, process::Command, time::Duration};
    use tokio::time::{sleep, timeout};

    #[tokio::test]
    async fn restart_stream_cancel_and_release_slot() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let home = temp.path();
        let mock = home.join(format!("mock runtime{}", std::env::consts::EXE_SUFFIX));
        let status = Command::new("rustc")
            .args(["--edition", "2024", file!(), "-o"])
            .arg(&mock)
            .status()?;
        assert!(status.success());

        let cache = if cfg!(target_os = "macos") {
            home.join("Library/Caches")
        } else {
            home.to_owned()
        }
        .join("cozycarbonara/models");
        fs::create_dir_all(&cache)?;
        let data = b"test-only";
        let alias = format!("{}.gguf", hex::encode(Sha256::digest(data)));
        fs::write(cache.join(&alias), data)?;
        fs::write(home.join("fixture.txt"), uuid::Uuid::new_v4().to_string())?;
        fs::write(
            home.join("cozy.toml"),
            format!("[local]\nmodel='{alias}'\nagent_workspace='.'\n"),
        )?;
        let port = std::net::TcpListener::bind(("127.0.0.1", 0))?
            .local_addr()?
            .port();
        let base = format!("http://127.0.0.1:{port}");
        let agent_token = uuid::Uuid::new_v4().simple().to_string();
        let mut gateway = tokio::process::Command::new(env!("CARGO_BIN_EXE_cozy"))
            .args(["serve", "--port", &port.to_string()])
            .current_dir(home)
            .env("HOME", home)
            .env("LOCALAPPDATA", home)
            .env("XDG_CACHE_HOME", home)
            .env("TMPDIR", home)
            .env("TMP", home)
            .env("TEMP", home)
            .env("COZY_LLAMA_SERVER", mock)
            .env("COZY_AGENT_TOKEN", &agent_token)
            .env("LLAMA_TEST_POISON", "unused")
            .env("HTTP_PROXY", "http://127.0.0.1:1")
            .env("NO_PROXY", "")
            .kill_on_drop(true)
            .spawn()?;
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(10))
            .build()?;
        timeout(Duration::from_secs(10), async {
            while client.get(format!("{base}/healthz")).send().await.is_err() {
                assert!(gateway.try_wait().unwrap().is_none());
                sleep(Duration::from_millis(50)).await;
            }
        })
        .await?;
        let chat = |stream: bool| {
            client
                .post(format!("{base}/v1/chat/completions"))
                .json(&json!({"messages":[{"role":"user","content":"ping"}],"stream":stream}))
                .send()
        };
        let first = chat(false).await?;
        assert_eq!(first.status(), 502);
        assert!(home.join("first-start").exists());
        assert_eq!(
            client.get(format!("{base}/readyz")).send().await?.status(),
            503
        );
        let mut stream = chat(true).await?.error_for_status()?;
        assert_eq!(stream.headers()["content-type"], "text/event-stream");
        let mut event = vec![];
        while !event.ends_with(b"\n\n") {
            event.extend_from_slice(&stream.chunk().await?.expect("SSE event"));
        }
        assert_eq!(event, b"data: {\"id\":\"one\"}\n\n");
        let busy = chat(false).await?;
        assert_eq!(busy.status(), 429);
        assert_ne!(
            busy.headers()["x-request-id"],
            stream.headers()["x-request-id"]
        );
        drop(stream);
        timeout(Duration::from_secs(5), async {
            while !home.join("cancelled").exists() {
                sleep(Duration::from_millis(50)).await;
            }
        })
        .await?;
        let agent_request = || {
            client
                .post(format!("{base}/v1/harness/run"))
                .json(&json!({"prompt":"read fixture.txt"}))
        };
        assert_eq!(agent_request().send().await?.status(), 401);
        assert_eq!(
            agent_request().bearer_auth("wrong").send().await?.status(),
            401
        );
        let agent = agent_request()
            .bearer_auth(&agent_token)
            .send()
            .await?
            .error_for_status()?
            .json::<serde_json::Value>()
            .await?;
        assert_eq!(agent["status"], "completed");
        assert_eq!(agent["answer"], "verified");
        assert_eq!(agent["tool_calls"], 1);
        let stream_request = |prompt| {
            client
                .post(format!("{base}/v1/harness/run"))
                .json(&json!({"prompt":prompt,"stream":true}))
        };
        assert_eq!(
            stream_request("read fixture.txt").send().await?.status(),
            401
        );
        let stream = stream_request("read fixture.txt")
            .bearer_auth(&agent_token)
            .send()
            .await?
            .error_for_status()?;
        assert_eq!(stream.headers()["content-type"], "text/event-stream");
        let text = stream.text().await?;
        let mut records = Vec::new();
        for frame in text.split("\n\n").filter(|frame| !frame.is_empty()) {
            let fields: std::collections::HashMap<_, _> = frame
                .lines()
                .filter_map(|line| line.split_once(": "))
                .collect();
            let event: serde_json::Value = serde_json::from_str(fields["data"])?;
            assert_eq!(event["id"], fields["id"]);
            assert_eq!(event["kind"], fields["event"]);
            assert_eq!(event["seq"], records.len() + 1);
            assert!(event["timestamp_ms"].is_number());
            records.push(event);
        }
        assert_eq!(records.first().unwrap()["kind"], "session_started");
        assert_eq!(records.last().unwrap()["kind"], "agent_completed");
        assert!(
            records
                .iter()
                .any(|event| event["kind"] == "tool_completed")
        );
        assert!(
            records
                .iter()
                .any(|event| event["payload"]["text"] == "verified")
        );
        assert!(
            records
                .iter()
                .all(|event| event["session_id"] == records[0]["session_id"])
        );

        let events_url = |id: &str| format!("{base}/v1/harness/sessions/{id}/events");
        let url = events_url(records[0]["session_id"].as_str().unwrap());
        assert_eq!(client.get(&url).send().await?.status(), 401);
        let replay = client
            .get(format!("{url}?after=2"))
            .bearer_auth(&agent_token)
            .send()
            .await?
            .error_for_status()?;
        assert_eq!(replay.headers()["cache-control"], "no-store");
        assert_eq!(
            replay.json::<serde_json::Value>().await?["events"],
            json!(records[2..])
        );
        assert_eq!(
            client
                .get(events_url("invalid"))
                .bearer_auth(&agent_token)
                .send()
                .await?
                .status(),
            404
        );

        let mut active = stream_request("wait for cancellation")
            .bearer_auth(&agent_token)
            .send()
            .await?
            .error_for_status()?;
        let mut start = Vec::new();
        while !start.windows(2).any(|pair| pair == b"\n\n") {
            start.extend_from_slice(&active.chunk().await?.expect("agent start event"));
        }
        let start = std::str::from_utf8(&start)?;
        let first: serde_json::Value = serde_json::from_str(
            start
                .lines()
                .find_map(|line| line.strip_prefix("data: "))
                .unwrap(),
        )?;
        let url = events_url(first["session_id"].as_str().unwrap());
        assert_eq!(chat(false).await?.status(), 429);
        timeout(Duration::from_secs(5), async {
            while !home.join("agent-started").exists() {
                sleep(Duration::from_millis(25)).await;
            }
        })
        .await?;
        drop(active);
        timeout(Duration::from_secs(5), async {
            loop {
                let events: serde_json::Value = client
                    .get(&url)
                    .bearer_auth(&agent_token)
                    .send()
                    .await?
                    .error_for_status()?
                    .json()
                    .await?;
                if home.join("agent-cancelled").exists()
                    && events["events"].as_array().unwrap().last().unwrap()["kind"]
                        == "agent_cancelled"
                {
                    return Ok::<(), reqwest::Error>(());
                }
                sleep(Duration::from_millis(50)).await;
            }
        })
        .await??;
        assert_eq!(
            fs::read_to_string(home.join("starts.log"))?,
            "start\nstart\n"
        );
        let result = chat(false)
            .await?
            .error_for_status()?
            .json::<serde_json::Value>()
            .await?;
        assert_eq!(result["choices"][0]["message"]["content"], "ok");
        gateway.kill().await?;
        Ok(())
    }
}

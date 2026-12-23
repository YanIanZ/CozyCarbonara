//! Loopback-only, single-flight inference. The response stream owns the permit.
use crate::{
    config::Config,
    models::registry::canonical_alias,
    supervisor::{Supervisor, client, pick_port},
};
use axum::{
    Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde_json::{Value, json};
use std::{sync::Arc, time::Duration};
use tokio::sync::{Mutex, Semaphore};

struct App {
    cfg: Config,
    runtime: Mutex<Option<Supervisor>>,
    slot: Arc<Semaphore>,
}

pub fn cmd_serve(host: &str, port: u16) -> anyhow::Result<()> {
    let ip: std::net::IpAddr = host.parse()?;
    anyhow::ensure!(ip.is_loopback(), "hanya loopback");
    let cfg = Config::current()?;
    tokio::runtime::Runtime::new()?.block_on(async {
        let listener = tokio::net::TcpListener::bind((ip, port)).await?;
        let state = Arc::new(App {
            cfg,
            runtime: Mutex::new(None),
            slot: Arc::new(Semaphore::new(1)),
        });
        let app = Router::new()
            .route(
                "/healthz",
                get(|| async { Json(json!({"version":env!("CARGO_PKG_VERSION")})) }),
            )
            .route("/readyz", get(ready))
            .route("/v1/models", get(models))
            .route("/v1/chat/completions", post(chat))
            .route("/v1/harness/run", post(harness_run))
            .layer(DefaultBodyLimit::max(1024 * 1024))
            .with_state(state.clone());
        tracing::info!("listening {}", listener.local_addr()?);
        tokio::select! {
        result=axum::serve(listener,app).into_future()=>result?,
        signal=tokio::signal::ctrl_c()=>signal?,
        _=terminate()=>{},
        }
        if let Some(mut child) = state
            .runtime
            .try_lock()
            .ok()
            .and_then(|mut guard| guard.take())
        {
            child.stop().await?;
        }
        Ok(())
    })
}
pub async fn terminate() {
    #[cfg(unix)]
    tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .unwrap()
        .recv()
        .await;
    #[cfg(not(unix))]
    std::future::pending::<()>().await;
}
async fn ready(State(app): State<Arc<App>>) -> Response {
    let ok = match app.runtime.lock().await.as_mut() {
        Some(s) => s.healthy().await,
        None => false,
    };
    (
        if ok {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        },
        Json(json!({"ready":ok})),
    )
        .into_response()
}
async fn models(State(app): State<Arc<App>>) -> Json<Value> {
    Json(
        json!({"object":"list","data":[{"id":app.cfg.local.model,"object":"model","owned_by":"local"}]}),
    )
}

/// H6: run one bounded agent turn. Loopback-only by the server's bind rule;
/// the workspace comes from config (never the request); the shell tool is
/// not registered for web runs. Single-flight is enforced by the same slot
/// the chat endpoint uses, so agent runs cannot pile up behind each other.
async fn harness_run(
    State(app): State<Arc<App>>,
    payload: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Ok(Json(body)) = payload else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "body JSON tidak valid"})),
        )
            .into_response();
    };
    let prompt = body["prompt"].as_str().unwrap_or_default().to_string();
    // Serialize with the chat slot: one inference at a time on this host.
    let _permit = match app.slot.try_acquire() {
        Ok(p) => p,
        Err(_) => {
            return (
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({"error": "sedang menjalankan tugas lain"})),
            )
                .into_response();
        }
    };
    let cfg = app.cfg.clone();
    match crate::harness::web::run_agent(cfg, &prompt).await {
        Ok(reply) => (StatusCode::OK, Json(reply)).into_response(),
        Err(e) => {
            let status = if e.contains("agent mode tidak aktif")
                || e.contains("agent_workspace tidak valid")
            {
                StatusCode::FORBIDDEN
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            (status, Json(json!({"error": e}))).into_response()
        }
    }
}

fn valid(body: &Value, alias: &str) -> bool {
    let Some(map) = body.as_object() else {
        return false;
    };
    map.keys().all(|k| {
        matches!(
            k.as_str(),
            "model"
                | "messages"
                | "stream"
                | "stream_options"
                | "tools"
                | "tool_choice"
                | "max_tokens"
                | "temperature"
                | "seed"
                | "top_p"
                | "stop"
        )
    }) && body
        .get("model")
        .is_none_or(|v| v.as_str().is_some_and(|id| canonical_alias(id) == alias))
        && body.get("stream").is_none_or(Value::is_boolean)
        && body
            .get("messages")
            .and_then(Value::as_array)
            .is_some_and(|ms| {
                !ms.is_empty()
                    && ms.iter().all(|m| {
                        matches!(
                            m["role"].as_str(),
                            Some("user" | "assistant" | "system" | "tool")
                        ) && (m["content"].is_string()
                            || (m["role"] == "assistant"
                                && m["content"].is_null()
                                && m["tool_calls"].is_array()))
                    })
            })
}

async fn chat(
    State(app): State<Arc<App>>,
    payload: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let id = uuid::Uuid::new_v4().to_string();
    let err = |status, msg: &str| {
        (
            status,
            Json(json!({"error":{"message":msg,"type":"request_error"},"request_id":id})),
        )
            .into_response()
    };
    let timeout = Duration::from_secs(app.cfg.reasoning.timeout_seconds);
    let mut response = match payload {
        Ok(Json(mut body)) if valid(&body, &app.cfg.local.model) => {
            body["model"] = json!(app.cfg.local.model);
            match app.slot.clone().try_acquire_owned() {
                Ok(permit) => {
                    match tokio::time::timeout(timeout, forward(&app, body, permit, timeout)).await
                    {
                        Ok(Ok(r)) => r,
                        Ok(Err(e)) => {
                            tracing::error!("forward failed: {e:#}");
                            err(StatusCode::BAD_GATEWAY, "local inference failed")
                        }
                        Err(_) => err(StatusCode::GATEWAY_TIMEOUT, "deadline exceeded"),
                    }
                }
                Err(_) => err(StatusCode::TOO_MANY_REQUESTS, "busy"),
            }
        }
        Err(e) => err(e.status(), "invalid JSON request"),
        _ => err(StatusCode::BAD_REQUEST, "unsupported model or request"),
    };
    response
        .headers_mut()
        .insert("x-request-id", id.parse().unwrap());
    response
}
async fn forward(
    app: &App,
    body: Value,
    permit: tokio::sync::OwnedSemaphorePermit,
    timeout: Duration,
) -> anyhow::Result<Response> {
    let start = tokio::time::Instant::now();
    use futures::StreamExt;
    let mut runtime = app.runtime.lock().await;
    let live = match runtime.as_mut() {
        Some(s) => s.healthy().await,
        None => false,
    };
    if !live {
        if let Some(mut s) = runtime.take() {
            s.stop().await?;
        }
        let port = pick_port(18200, 18300).await?;
        *runtime = Some(Supervisor::start(&app.cfg.local.model, port, &app.cfg.local).await?);
    }
    let s = runtime.as_ref().unwrap();
    let request = client()?
        .post(format!("http://127.0.0.1:{}/v1/chat/completions", s.port))
        .bearer_auth(&s.key)
        .timeout(timeout.saturating_sub(start.elapsed()))
        .json(&body);
    drop(runtime);
    let upstream = request.send().await?;
    anyhow::ensure!(upstream.status().is_success(), "backend error");
    let mime = if body["stream"] == true {
        "text/event-stream"
    } else {
        "application/json"
    };
    let stream = upstream.bytes_stream().map(move |chunk| {
        let _hold = &permit;
        chunk
    });
    Ok(Response::builder()
        .header("content-type", mime)
        .body(Body::from_stream(stream))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cozyqwen_api_compatibility() {
        for id in [
            crate::models::registry::COZY_QWEN,
            "CozyQwen",
            "qwen4-35b-a3b",
            "cozyqwen",
        ] {
            let body = json!({"model":id,"messages":[{"role":"user","content":"hello"}]});
            assert!(valid(&body, crate::models::registry::COZY_QWEN));
            assert!(!valid(&body, "qwen3-4b"));
        }
    }
    #[test]
    fn text_only() {
        let mut req = json!({"messages":[{"role":"user","content":"hi"}]});
        assert!(valid(&req, "x"));
        req["model"] = json!("y");
        assert!(!valid(&req, "x"));
        req["model"] = json!("x");
        req["messages"][0]["content"] = json!([{"type":"image_url"}]);
        assert!(!valid(&req, "x"));
    }
}

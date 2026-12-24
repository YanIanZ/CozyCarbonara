//! Loopback-only, single-flight inference. The response stream owns the permit.
use crate::{
    config::Config,
    models::registry::canonical_alias,
    supervisor::{Supervisor, client, pick_port},
};
use axum::{
    Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, Path, Query, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{sync::Arc, time::Duration};
use subtle::ConstantTimeEq;
use tokio::sync::{Mutex, Semaphore};

struct App {
    cfg: Config,
    agent_token: Option<String>,
    agent_sessions: Option<tempfile::TempDir>,
    runtime: Mutex<Option<Supervisor>>,
    slot: Arc<Semaphore>,
}

pub fn cmd_serve(host: &str, port: u16) -> anyhow::Result<()> {
    let ip: std::net::IpAddr = host.parse()?;
    anyhow::ensure!(ip.is_loopback(), "hanya loopback");
    let cfg = Config::current()?;
    tokio::runtime::Runtime::new()?.block_on(async {
        let listener = tokio::net::TcpListener::bind((ip, port)).await?;
        let agent_token = std::env::var("COZY_AGENT_TOKEN")
            .ok()
            .filter(|token| token.len() >= 32 && token.bytes().all(|byte| byte.is_ascii_graphic()));
        let agent_sessions = (agent_token.is_some() && cfg.local.agent_workspace.is_some())
            .then(crate::harness::web::create_session_dir)
            .transpose()?;
        let state = Arc::new(App {
            cfg,
            agent_token,
            agent_sessions,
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
            .route("/v1/harness/sessions/{id}/events", get(harness_events))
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
    headers: HeaderMap,
    payload: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Response {
    if let Some(response) = app.agent_auth_error(&headers) {
        return response;
    }
    let Ok(Json(body)) = payload else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "body JSON tidak valid"})),
        )
            .into_response();
    };
    let Some(prompt) = body["prompt"]
        .as_str()
        .map(str::trim)
        .filter(|p| !p.is_empty())
    else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "prompt wajib diisi"})),
        )
            .into_response();
    };
    let workspace = match crate::harness::web::configured_workspace(&app.cfg.local) {
        Ok(path) => path,
        Err(error) => {
            return (StatusCode::FORBIDDEN, Json(json!({"error": error}))).into_response();
        }
    };
    let sessions = app
        .agent_sessions
        .as_ref()
        .expect("configured agent sessions");
    // Serialize with the chat slot: one inference at a time on this host.
    if body.get("stream").is_some_and(|value| !value.is_boolean()) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "stream harus boolean"})),
        )
            .into_response();
    }
    let permit = match app.slot.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            return (
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({"error": "sedang menjalankan tugas lain"})),
            )
                .into_response();
        }
    };
    let result = async {
        let (port, key) = app.inference_endpoint().await?;
        let run = crate::harness::web::prepare_run(
            &workspace,
            sessions.path(),
            &app.cfg.reasoning,
            prompt,
        )?;
        let adapter = crate::harness::model::ModelAdapter::loopback(port, &key, None)?;
        if body["stream"] == true {
            return Ok(crate::harness::web::stream_run(run, adapter, permit).into_response());
        }
        let _permit = permit;
        let reply = crate::harness::web::run_agent(run, adapter, sessions.path()).await?;
        Ok::<_, anyhow::Error>(Json(reply).into_response())
    }
    .await;
    match result {
        Ok(response) => private_agent_response(response),
        Err(error) => {
            tracing::error!("harness failed: {error:#}");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": "agent lokal gagal"})),
            )
                .into_response()
        }
    }
}

#[derive(Deserialize)]
struct ReplayCursor {
    #[serde(default)]
    after: u64,
}

async fn harness_events(
    State(app): State<Arc<App>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(cursor): Query<ReplayCursor>,
) -> Response {
    if let Some(response) = app.agent_auth_error(&headers) {
        return response;
    }
    let not_found = || {
        (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "sesi tidak ditemukan"})),
        )
            .into_response()
    };
    let Some(sessions) = app.agent_sessions.as_ref() else {
        return not_found();
    };
    match crate::harness::web::replay_events(sessions.path(), &id, cursor.after) {
        Ok(Some(events)) => private_agent_response(Json(json!({"events": events})).into_response()),
        Ok(None) => not_found(),
        Err(error) => {
            tracing::error!("harness replay failed: {error:#}");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": "gagal membaca sesi"})),
            )
                .into_response()
        }
    }
}

fn private_agent_response(mut response: Response) -> Response {
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        axum::http::HeaderValue::from_static("no-store"),
    );
    response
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
    let (port, key) = app.inference_endpoint().await?;
    let request = client()?
        .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
        .bearer_auth(key)
        .timeout(timeout.saturating_sub(start.elapsed()))
        .json(&body);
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

impl App {
    fn agent_auth_error(&self, headers: &HeaderMap) -> Option<Response> {
        let Some(expected_token) = &self.agent_token else {
            return Some(
                (
                    StatusCode::FORBIDDEN,
                    Json(json!({"error": "agent mode membutuhkan COZY_AGENT_TOKEN"})),
                )
                    .into_response(),
            );
        };
        let authorized = headers
            .get(header::AUTHORIZATION)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.split_once(' '))
            .is_some_and(|(scheme, token)| {
                scheme.eq_ignore_ascii_case("Bearer")
                    && bool::from(token.as_bytes().ct_eq(expected_token.as_bytes()))
            });
        if !authorized {
            return Some(
                (
                    StatusCode::UNAUTHORIZED,
                    [(header::WWW_AUTHENTICATE, "Bearer")],
                    Json(json!({"error": "token agent tidak valid"})),
                )
                    .into_response(),
            );
        }
        None
    }

    /// The caller holds the shared inference permit. Release the runtime mutex
    /// before streaming so readiness checks can still probe the live child.
    async fn inference_endpoint(&self) -> anyhow::Result<(u16, String)> {
        let mut runtime = self.runtime.lock().await;
        let live = match runtime.as_mut() {
            Some(child) => child.healthy().await,
            None => false,
        };
        if !live {
            if let Some(mut child) = runtime.take() {
                child.stop().await?;
            }
            let port = pick_port(18200, 18300).await?;
            *runtime = Some(Supervisor::start(&self.cfg.local.model, port, &self.cfg.local).await?);
        }
        let child = runtime.as_ref().expect("live runtime is present");
        Ok((child.port, child.key.clone()))
    }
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

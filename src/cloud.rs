//! Explicit public chat only. Never infer consent from model availability.
//! The URL pin lives outside the workspace because cozy.toml may be untrusted.
use crate::config::Config;
use crate::models::registry::{COZY_QWEN, LEGACY_QWEN4, SHORT_ALIAS};
use anyhow::{Result, anyhow, ensure};
use reqwest::{Client, Url, redirect::Policy};
use serde_json::{Value, json};
use std::{env, time::Duration};

const TOKEN: &str = "COZY_STAGING_TOKEN";
const MAX_RESPONSE: usize = 1024 * 1024;

struct Session {
    profile: Option<String>,
    endpoint: Option<String>,
}

impl Session {
    fn current() -> Self {
        Self {
            profile: env::var("COZY_ALLOW_CLOUD").ok(),
            endpoint: env::var("COZY_STAGING_URL").ok(),
        }
    }

    fn authorize(&self, cfg: &Config, profile: &str) -> Result<Url> {
        ensure!(
            profile == "staging"
                && cfg.privacy.allow_cloud
                && self.profile.as_deref() == Some(profile),
            "izin cloud tidak aktif untuk profil ini"
        );
        let staging = cfg
            .cloud
            .staging
            .as_ref()
            .ok_or_else(|| anyhow!("profil staging tidak tersedia"))?;
        ensure!(
            staging.token_env == TOKEN
                && self.endpoint.as_deref() == Some(staging.base_url.as_str()),
            "profil harus sesuai COZY_STAGING_URL dan COZY_STAGING_TOKEN"
        );
        let url = Url::parse(&staging.base_url).map_err(|_| anyhow!("URL staging tidak valid"))?;
        ensure!(
            url.scheme() == "https"
                && url.has_host()
                && url.username().is_empty()
                && url.password().is_none()
                && url.query().is_none()
                && url.fragment().is_none()
                && url.path() == "/v1"
                && url.as_str() == staging.base_url,
            "gunakan URL HTTPS kanonik dengan path /v1"
        );
        Ok(url)
    }
}

// A user assertion is mandatory. Further limit this route to short plain
// language. These checks reject common inadvertent pastes, not arbitrary PII.
fn public_text(prompt: &str) -> Result<&str> {
    let text = prompt
        .strip_prefix("public: ")
        .ok_or_else(|| anyhow!("pesan publik wajib diawali 'public: '"))?
        .trim_matches(' ');
    let blocked = [
        "secret",
        "token",
        "password",
        "passwd",
        "private",
        "credential",
        "bearer",
        "api key",
        "apikey",
        "rahasia",
        "sandi",
        "kredensial",
        "privat",
        "confidential",
        "workspace",
        "tool result",
        "tool call",
        "memory",
        "memori",
        "ssh",
    ];
    let lower = text.to_ascii_lowercase();
    ensure!(
        !text.is_empty()
            && text.len() <= 512
            && text
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b" ,?!+-*".contains(&c))
            && text.split_ascii_whitespace().all(|s| s.len() <= 24)
            && !text
                .split(|ch: char| !ch.is_ascii_digit())
                .any(|s| s.len() > 6)
            && !blocked.iter().any(|word| lower.contains(word)),
        "pesan dibatasi untuk percakapan publik sederhana"
    );
    Ok(text)
}

fn plan<'a>(
    session: &Session,
    cfg: &Config,
    profile: Option<&str>,
    prompt: &'a str,
) -> Result<(Url, &'a str)> {
    let url = session.authorize(cfg, profile.unwrap_or(""))?;
    Ok((url, public_text(prompt)?))
}

pub fn chat(
    cfg: &Config,
    profile: Option<&str>,
    prompt: &str,
    hybrid: bool,
    explain: bool,
) -> Result<bool> {
    route(
        &Session::current(),
        cfg,
        profile,
        prompt,
        hybrid,
        explain,
        |url, text| call(cfg, url, Some(text)),
    )
}

fn route(
    session: &Session,
    cfg: &Config,
    profile: Option<&str>,
    prompt: &str,
    hybrid: bool,
    explain: bool,
    send: impl FnOnce(Url, &str) -> Result<()>,
) -> Result<bool> {
    let candidate = plan(session, cfg, profile, prompt);
    if explain {
        match candidate {
            Ok(_) => {
                println!("cloud staging (pesan publik diizinkan, ketersediaan belum diperiksa)")
            }
            Err(e) if hybrid => println!("local ({e})"),
            Err(e) => println!("ditolak ({e})"),
        }
        return Ok(true);
    }
    let (url, text) = match candidate {
        Ok(c) => c,
        Err(_) if hybrid => return Ok(false),
        Err(e) => return Err(e),
    };
    // Never silently retry on a different backend after contacting staging.
    send(url, text)?;
    Ok(true)
}

pub fn check(cfg: &Config, profile: &str) -> Result<()> {
    let url = Session::current().authorize(cfg, profile)?;
    call(cfg, url, None)
}

fn call(cfg: &Config, url: Url, text: Option<&str>) -> Result<()> {
    let deadline = Duration::from_secs(cfg.reasoning.timeout_seconds);
    tokio::runtime::Runtime::new()?.block_on(async{
        tokio::select!{
            _=tokio::signal::ctrl_c()=>Err(anyhow!("dibatalkan")),
            _=crate::server::terminate()=>Err(anyhow!("dibatalkan")),
            result=tokio::time::timeout(deadline,exchange(cfg,url,text))=>result.map_err(|_|anyhow!("batas waktu staging"))?,
        }
    })
}

fn credential(cfg: &Config, url: &Url) -> Result<String> {
    ensure!(
        Session::current().authorize(cfg, "staging")? == *url
            && Session::current().authorize(
                &Config::current().map_err(|_| anyhow!("konfigurasi staging tidak tersedia"))?,
                "staging"
            )? == *url,
        "izin berubah"
    );
    let token = env::var(TOKEN).map_err(|_| anyhow!("COZY_STAGING_TOKEN tidak tersedia"))?;
    ensure!(
        (32..=512).contains(&token.len()) && token.bytes().all(|b| b.is_ascii_graphic()),
        "token staging tidak valid"
    );
    Ok(token)
}

async fn exchange(cfg: &Config, url: Url, text: Option<&str>) -> Result<()> {
    let client = Client::builder()
        .https_only(true)
        .no_proxy()
        .redirect(Policy::none())
        .retry(reqwest::retry::never())
        .connect_timeout(Duration::from_secs(10))
        .build()?;
    request_model(&client, &url, text, || credential(cfg, &url)).await
}

fn staging_model(listing: &Value) -> Result<&'static str> {
    // Prefer the public name even when an older server lists its legacy ID first.
    [COZY_QWEN, SHORT_ALIAS, LEGACY_QWEN4]
        .into_iter()
        .find(|id| {
            listing["data"]
                .as_array()
                .is_some_and(|items| items.iter().any(|model| model["id"].as_str() == Some(*id)))
        })
        .ok_or_else(|| anyhow!("model {COZY_QWEN} staging tidak tersedia"))
}

async fn request_model(
    client: &Client,
    url: &Url,
    text: Option<&str>,
    authorize: impl Fn() -> Result<String>,
) -> Result<()> {
    let token = authorize()?;
    let listing = receive(client.get(url.join("/v1/models")?).bearer_auth(&token)).await?;
    let model = staging_model(&listing)?;
    if let Some(public) = text {
        let next_token = authorize()?;
        ensure!(
            next_token == token && !public.contains(&token),
            "izin berubah atau pesan ditolak"
        );
        let body = json!({"model":model,"messages":[{"role":"user","content":public}],"stream":false,"max_tokens":512});
        let response = receive(
            client
                .post(url.join("/v1/chat/completions")?)
                .bearer_auth(token)
                .json(&body),
        )
        .await?;
        let answer = response
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("respons staging tidak lengkap"))?;
        println!(
            "{}",
            answer
                .chars()
                .filter(|c| !c.is_control() || matches!(c, '\n' | '\t'))
                .collect::<String>()
        );
    } else {
        println!("staging: {model} terdaftar, inferensi belum diuji");
    }
    Ok(())
}

async fn receive(request: reqwest::RequestBuilder) -> Result<Value> {
    let mut response = request
        .send()
        .await
        .map_err(|_| anyhow!("koneksi staging gagal"))?;
    ensure!(
        response.status() == 200,
        "staging HTTP {}",
        response.status().as_u16()
    );
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| anyhow!("respons staging terputus"))?
    {
        ensure!(
            chunk.len() <= MAX_RESPONSE - bytes.len(),
            "respons staging terlalu besar"
        );
        bytes.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&bytes).map_err(|_| anyhow!("JSON staging tidak valid"))
}

#[cfg(test)]
mod tests {
    use super::*;
    const PROFILE: Option<&str> = Some("staging");
    const QUESTION: &str = "public: Hitung 17 kali 23";
    fn setup() -> (Config, Session) {
        let mut cfg = Config::default();
        cfg.privacy.allow_cloud = true;
        let endpoint = cfg.cloud.staging.as_ref().unwrap().base_url.clone();
        (
            cfg,
            Session {
                profile: Some("staging".into()),
                endpoint: Some(endpoint),
            },
        )
    }

    #[test]
    fn canary_never_reaches_transport_or_errors() {
        let (cfg, s) = setup();
        for private in [
            "CANARY_SECRET",
            "public: src/main.rs",
            "public: ~/.env",
            "public: api key xyz",
            "public: fn demo() {}",
            "public: hello\nprivate",
            "public: bob@example.org",
            "public: bearer xyz",
            "public: private CANARY-42",
            "public: 0123456789",
        ] {
            let result = route(&s, &cfg, PROFILE, private, false, false, |_, _| {
                panic!("sent private data")
            });
            assert!(!result.unwrap_err().to_string().contains(private));
            assert!(
                !route(&s, &cfg, PROFILE, private, true, false, |_, _| panic!(
                    "sent private data"
                ))
                .unwrap()
            );
        }
    }

    #[test]
    fn profile_pin_and_permissions_fail_closed() {
        let (mut cfg, mut s) = setup();
        assert!(plan(&s, &cfg, None, QUESTION).is_err());
        assert!(plan(&s, &cfg, Some("other"), QUESTION).is_err());
        cfg.privacy.allow_cloud = false;
        assert!(plan(&s, &cfg, PROFILE, QUESTION).is_err());
        cfg.privacy.allow_cloud = true;
        s.profile = None;
        assert!(plan(&s, &cfg, PROFILE, QUESTION).is_err());
        s.profile = Some("staging".into());
        let profile = cfg.cloud.staging.as_mut().unwrap();
        profile.token_env = "HOME".into();
        assert!(plan(&s, &cfg, PROFILE, QUESTION).is_err());
        cfg.cloud.staging.as_mut().unwrap().token_env = TOKEN.into();
        for bad in [
            "http://example.org/v1",
            "https://x:y@example.org/v1",
            "https://example.org/v1?q=1",
            "https://example.org/path",
            "https://example.org/v1#x",
        ] {
            cfg.cloud.staging.as_mut().unwrap().base_url = bad.into();
            s.endpoint = Some(bad.into());
            assert!(plan(&s, &cfg, PROFILE, QUESTION).is_err());
        }
        s.endpoint = Some("https://example.org/v1".into());
        cfg.cloud.staging.as_mut().unwrap().base_url = "https://other.example.org/v1".into();
        assert!(plan(&s, &cfg, PROFILE, QUESTION).is_err());
    }

    #[test]
    fn explain_is_pure_and_failed_delivery_is_not_replayed() {
        let (cfg, s) = setup();
        assert!(
            route(&s, &cfg, PROFILE, QUESTION, true, true, |_, _| panic!(
                "network"
            ))
            .unwrap()
        );
        let result = route(&s, &cfg, PROFILE, QUESTION, true, false, |_, text| {
            assert_eq!(text, "Hitung 17 kali 23");
            anyhow::bail!("HTTP 429")
        });
        assert_eq!(result.unwrap_err().to_string(), "HTTP 429");
    }

    #[test]
    fn staging_prefers_cozyqwen_and_only_accepts_its_legacy_id_as_fallback() {
        let both = json!({"data":[{"id":"qwen4-35b-a3b"},{"id":"CozyQwen"}]});
        assert_eq!(staging_model(&both).unwrap(), "CozyQwen");
        let all = json!({"data":[{"id":"CozyQwen"},{"id":COZY_QWEN}]});
        assert_eq!(staging_model(&all).unwrap(), COZY_QWEN);
        let legacy = json!({"data":[{"id":"qwen4-35b-a3b"}]});
        assert_eq!(staging_model(&legacy).unwrap(), "qwen4-35b-a3b");
        assert!(staging_model(&json!({"data":[{"id":"qwen3-4b"}]})).is_err());
        assert!(staging_model(&json!({"data":null})).is_err());
    }

    #[tokio::test]
    async fn mock_staging_rechecks_consent_before_chat() {
        use axum::{
            Json, Router,
            http::StatusCode,
            routing::{get, post},
        };
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        let payloads = Arc::new(AtomicUsize::new(0));
        let spy = payloads.clone();
        let app = Router::new()
            .route(
                "/v1/models",
                get(|| async { Json(json!({"data":[{"id":"CozyQwen"}]})) }),
            )
            .route(
                "/v1/chat/completions",
                post(move |Json(body): Json<Value>| async move {
                    assert_eq!(body["model"], "CozyQwen");
                    spy.fetch_add(1, Ordering::SeqCst);
                    assert_eq!(
                        body["messages"],
                        json!([{"role":"user","content":"Hitung 17 kali 23"}])
                    );
                    (StatusCode::TOO_MANY_REQUESTS, "PRIVATE-CANARY")
                }),
            );
        let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = Url::parse(&format!("http://{}/v1", socket.local_addr().unwrap())).unwrap();
        let mock = tokio::spawn(async move { axum::serve(socket, app).await.unwrap() });
        let client = Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();
        let public = Some(public_text(QUESTION).unwrap());
        let checks = AtomicUsize::new(0);
        let err = request_model(&client, &url, public, || {
            ensure!(checks.fetch_add(1, Ordering::SeqCst) == 0, "revoked");
            Ok("mock".into())
        })
        .await
        .unwrap_err();
        assert_eq!(err.to_string(), "revoked");
        assert_eq!(payloads.load(Ordering::SeqCst), 0);
        let err = request_model(&client, &url, public, || Ok("mock".into()))
            .await
            .unwrap_err();
        assert_eq!(err.to_string(), "staging HTTP 429");
        assert_eq!(payloads.load(Ordering::SeqCst), 1);
        mock.abort();
    }
}

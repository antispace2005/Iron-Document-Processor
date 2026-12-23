use super::Route;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    io::Write,
    process::{Command, Stdio},
};

pub struct RecognitionResponse {
    pub text: String,
    pub completion_tokens: Option<u64>,
    pub truncated: bool,
}
pub trait Recognizer {
    fn recognize(
        &mut self,
        prompt: &str,
        image_jpeg: &[u8],
        route: Route,
    ) -> Result<RecognitionResponse>;
}

/// HTTP client for a persistent llama.cpp server on the local device.
/// curl handles HTTP framing and request timeouts.
pub struct LocalRecognizer {
    pub port: u16,
    pub model: String,
}
impl Recognizer for LocalRecognizer {
    fn recognize(
        &mut self,
        prompt: &str,
        image_jpeg: &[u8],
        route: Route,
    ) -> Result<RecognitionResponse> {
        let max_tokens = match route {
            Route::Table | Route::Chart => 2048,
            _ => 1024,
        };
        let request = json!({
            "model": self.model, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role":"user","content":[
                {"type":"image_url","image_url":{"url":format!("data:image/jpeg;base64,{}",base64(image_jpeg))}},
                {"type":"text","text":prompt}
            ]}]
        });
        let mut child = Command::new("curl")
            .args([
                "--silent",
                "--show-error",
                "--fail-with-body",
                "--noproxy",
                "*",
                "--connect-timeout",
                "10",
                "--max-time",
                "600",
                "-H",
                "Content-Type: application/json",
                "--data-binary",
                "@-",
                &format!("http://127.0.0.1:{}/v1/chat/completions", self.port),
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        child
            .stdin
            .take()
            .context("curl stdin")?
            .write_all(&serde_json::to_vec(&request)?)?;
        let response = child.wait_with_output()?;
        ensure!(
            response.status.success(),
            "Recognition HTTP request failed: {} {}",
            String::from_utf8_lossy(&response.stderr),
            String::from_utf8_lossy(&response.stdout)
        );
        let body: Value = serde_json::from_slice(&response.stdout)?;
        let choice = &body["choices"][0];
        let text = choice["message"]["content"]
            .as_str()
            .context("No recognized content")?
            .to_owned();
        Ok(RecognitionResponse {
            text,
            completion_tokens: body["usage"]["completion_tokens"].as_u64(),
            truncated: choice["finish_reason"].as_str() == Some("length"),
        })
    }
}

fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut encoded = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for group in bytes.chunks(3) {
        let a = group[0] as usize;
        let b = group.get(1).copied().unwrap_or(0) as usize;
        let c = group.get(2).copied().unwrap_or(0) as usize;
        encoded.push(ALPHABET[a >> 2] as char);
        encoded.push(ALPHABET[(a & 3) << 4 | b >> 4] as char);
        encoded.push(if group.len() > 1 {
            ALPHABET[(b & 15) << 2 | c >> 6] as char
        } else {
            '='
        });
        encoded.push(if group.len() > 2 {
            ALPHABET[c & 63] as char
        } else {
            '='
        });
    }
    encoded
}

/// API result with optional remote GPU measurements from Iron's notebook server.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ApiRecognitionResponse {
    pub text: String,
    pub completion_tokens: Option<u64>,
    pub truncated: bool,
    #[serde(default)]
    pub raw_text: Option<String>,
    #[serde(default)]
    pub server: Value,
}

/// Configurable OpenAI-compatible recognition endpoint. The URL can identify
/// the server root, its /v1 base URL, or the chat completions endpoint.
pub struct ApiRecognizer {
    endpoint: String,
    pub model: String,
    api_key: Option<String>,
    colab_proxy_token: Option<String>,
}

fn colab_proxy_url(url: &str) -> bool {
    url.strip_prefix("https://")
        .and_then(|rest| rest.split('/').next())
        .is_some_and(|host| !host.contains('@') && host.ends_with(".colab.dev"))
}

fn curl_config_value(value: &str) -> String {
    format!("\"{}\"", value.replace('\\', "\\\\").replace('"', "\\\""))
}

impl ApiRecognizer {
    pub fn new(url: &str, model: String, api_key: Option<String>) -> Result<Self> {
        let url = url.trim().trim_end_matches('/');
        ensure!(
            url.starts_with("http://") || url.starts_with("https://"),
            "Enter an HTTP or HTTPS API URL"
        );
        ensure!(
            !url.contains('?') && !url.contains('#'),
            "API URL must have no query or fragment"
        );
        let endpoint = if url.ends_with("/chat/completions") {
            url.to_owned()
        } else if url.ends_with("/v1") {
            format!("{url}/chat/completions")
        } else {
            format!("{url}/v1/chat/completions")
        };
        let colab_proxy_token = std::env::var("IRON_COLAB_PROXY_TOKEN")
            .ok()
            .filter(|value| !value.is_empty());
        if let Some(token) = &colab_proxy_token {
            ensure!(
                colab_proxy_url(&endpoint),
                "The Colab proxy credential can only be sent to an HTTPS colab.dev hostname"
            );
            ensure!(
                !token.contains(['\r', '\n', ';']),
                "Invalid Colab proxy token"
            );
        }
        Ok(Self {
            endpoint,
            model,
            api_key,
            colab_proxy_token,
        })
    }

    pub fn recognize_image(
        &self,
        prompt: &str,
        image_jpeg: &[u8],
        max_tokens: u32,
    ) -> Result<ApiRecognitionResponse> {
        let request = json!({
            "model":self.model, "temperature":0, "max_tokens":max_tokens,
            "messages":[{"role":"user","content":[
                {"type":"image_url","image_url":{"url":format!("data:image/jpeg;base64,{}",base64(image_jpeg))}},
                {"type":"text","text":prompt}
            ]}]
        });
        // Pass both credentials via curl's stdin configuration so they are
        // absent from process command lines and benchmark output files.
        let mut config = String::new();
        if let Some(key) = &self.api_key {
            ensure!(!key.contains(['\r', '\n']), "Invalid API key");
            config.push_str(&format!(
                "header = {}\n",
                curl_config_value(&format!("Authorization: Bearer {key}"))
            ));
        }
        if let Some(token) = &self.colab_proxy_token {
            config.push_str(&format!(
                "cookie = {}\n",
                curl_config_value(&format!("colab-runtime-proxy-token={token}"))
            ));
        }
        config.push_str(&format!(
            "data-binary = {}\n",
            curl_config_value(&serde_json::to_string(&request)?)
        ));
        let mut child = Command::new("curl")
            .args([
                "--disable",
                "--silent",
                "--show-error",
                "--fail-with-body",
                "--connect-timeout",
                "20",
                "--max-time",
                "1800",
                "-H",
                "Content-Type: application/json",
                "--config",
                "-",
                "--url",
                &self.endpoint,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        child
            .stdin
            .take()
            .context("curl stdin")?
            .write_all(config.as_bytes())?;
        let response = child.wait_with_output()?;
        ensure!(
            response.status.success(),
            "API request failed: {} {}",
            String::from_utf8_lossy(&response.stderr),
            String::from_utf8_lossy(&response.stdout)
        );
        let body: Value = serde_json::from_slice(&response.stdout)?;
        let choice = &body["choices"][0];
        let text = choice["message"]["content"]
            .as_str()
            .context("API returned no content")?
            .to_owned();
        Ok(ApiRecognitionResponse {
            text,
            completion_tokens: body["usage"]["completion_tokens"].as_u64(),
            truncated: choice["finish_reason"].as_str() == Some("length"),
            raw_text: body["iron"]["raw_text"].as_str().map(str::to_owned),
            server: body["iron"]["metrics"].clone(),
        })
    }
}

impl Recognizer for ApiRecognizer {
    fn recognize(
        &mut self,
        prompt: &str,
        image_jpeg: &[u8],
        route: Route,
    ) -> Result<RecognitionResponse> {
        let limit = if matches!(route, Route::Table | Route::Chart) {
            4096
        } else {
            2048
        };
        let result = self.recognize_image(prompt, image_jpeg, limit)?;
        Ok(RecognitionResponse {
            text: result.text,
            completion_tokens: result.completion_tokens,
            truncated: result.truncated,
        })
    }
}

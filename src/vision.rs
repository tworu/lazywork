// ============================================================================
// vision.rs — LM Studio Vision API client
// ============================================================================
//
// Sends a cropped image region to LM Studio's OpenAI-compatible
// /v1/chat/completions endpoint with a vision model to get a
// natural-language description of what changed.

use anyhow::{Context, Result};
use base64::Engine;
use serde_json::json;

/// Send the cropped change region to the Vision API and get a description.
///
/// Uses an OpenAI-compatible chat completions API with an image_url
/// content block containing the base64-encoded PNG.
///
/// # Arguments
/// * `api_url` — Base URL of the Vision API (LM Studio, Ollama, etc.)
/// * `model` — Model name to use for vision (e.g. "llama3.2-vision")
/// * `image_png` — PNG-encoded image bytes of the changed region
///
/// # Returns
/// A short textual description of the change, or an error.
pub fn describe_change(api_url: &str, model: &str, image_png: &[u8]) -> Result<String> {
    // Encode image as base64 data URI
    let b64 = base64::engine::general_purpose::STANDARD.encode(image_png);
    let data_uri = format!("data:image/png;base64,{}", b64);

    // Build the request payload (OpenAI Vision API format)
    let payload = json!({
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are a concise visual change detector. Describe what changed in this screenshot region in 1-2 short sentences. Focus on what appeared, disappeared, or moved. Be specific but brief. Ignore things like taskbar, clock, and mouse cursor"
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": data_uri
                        }
                    },
                    {
                        "type": "text",
                        "text": "What changed in this region?"
                    }
                ]
            }
        ],
        "max_tokens": 150,
        "temperature": 0.3
    });

    let url = format!("{}/v1/chat/completions", api_url.trim_end_matches('/'));

    log::debug!("Sending image to Vision API ({}): {}", model, url);

    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(60))
        .build()
        .context("Failed to build HTTP client")?;

    let response = client
        .post(&url)
        .header("Content-Type", "application/json")
        .json(&payload)
        .send()
        .context("Failed to send request to Vision API")?;

    if !response.status().is_success() {
        let status = response.status();
        let body = response
            .text()
            .unwrap_or_else(|_| "<unreadable>".to_string());
        anyhow::bail!("Vision API returned {}: {}", status, body);
    }

    // Parse the response — extract assistant message content
    let body: serde_json::Value = response
        .json()
        .context("Failed to parse Vision API response as JSON")?;

    let description = body["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("(no description)")
        .trim()
        .to_string();

    log::info!("Vision AI description: {}", description);

    Ok(description)
}

// ============================================================================
// telegram.rs — Telegram Bot API client for sending photo alerts
// ============================================================================
//
// Uses reqwest to send annotated screenshots via the Telegram Bot API
// sendPhoto endpoint with multipart/form-data encoding.

use anyhow::{Context, Result};
use reqwest::blocking::multipart;

/// Telegram Bot API base URL.
const TELEGRAM_API: &str = "https://api.telegram.org";

/// Send an annotated screenshot to a Telegram chat.
///
/// # Arguments
/// * `token` — Bot API token from @BotFather
/// * `chat_id` — Target chat/group/channel ID
/// * `photo_png` — PNG-encoded image bytes (the annotated full screenshot)
/// * `caption` — Text caption (Vision AI description, max 1024 chars)
///
/// # Returns
/// `Ok(())` on success, or an error with details from Telegram.
pub fn send_photo(token: &str, chat_id: &str, photo_png: &[u8], caption: &str) -> Result<()> {
    let url = format!("{}/bot{}/sendPhoto", TELEGRAM_API, token);

    // Truncate caption to Telegram's 1024 character limit
    let caption = if caption.len() > 1024 {
        &caption[..1024]
    } else {
        caption
    };

    // Build multipart form:
    //   - chat_id: text field
    //   - caption: text field
    //   - photo: file upload (PNG bytes)
    let photo_part = multipart::Part::bytes(photo_png.to_vec())
        .file_name("change.png")
        .mime_str("image/png")
        .context("Failed to set MIME type for photo part")?;

    let form = multipart::Form::new()
        .text("chat_id", chat_id.to_string())
        .text("caption", caption.to_string())
        .part("photo", photo_part);

    log::debug!("Sending photo to Telegram chat {}", chat_id);

    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .context("Failed to build HTTP client")?;

    let response = client
        .post(&url)
        .multipart(form)
        .send()
        .context("Failed to send photo to Telegram")?;

    if !response.status().is_success() {
        let status = response.status();
        let body = response
            .text()
            .unwrap_or_else(|_| "<unreadable>".to_string());
        anyhow::bail!("Telegram API returned {}: {}", status, body);
    }

    log::info!("Photo sent successfully to Telegram chat {}", chat_id);
    Ok(())
}

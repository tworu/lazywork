// ============================================================================
// config.rs — Application configuration loaded from config.toml
// ============================================================================

use anyhow::{Context, Result};
use serde::Deserialize;
use std::fs;
use std::path::Path;

/// All configurable parameters for LazyWork.
#[derive(Debug, Deserialize)]
pub struct AppConfig {
    /// Telegram Bot API token (from @BotFather)
    pub telegram_bot_token: String,

    /// Telegram chat ID to send alerts to
    pub telegram_chat_id: String,

    /// Vision API base URL (e.g. "http://192.168.1.100:1234" for LM Studio
    /// or "http://localhost:11434" for Ollama)
    pub vision_api_url: String,

    /// Vision model name (e.g. "local-model" for LM Studio
    /// or "llama3.2-vision" for Ollama)
    pub vision_model: String,

    /// Interval between consecutive checks in seconds
    pub check_interval_seconds: u64,

    /// Substring to search for in window titles (case-sensitive).
    /// Used only if target_monitor_index is None.
    pub target_window_title: String,

    /// Index of the monitor to capture (0, 1, 2...).
    /// If Some, this overrides target_window_title and captures the whole monitor.
    /// This is robust on Wayland where window listing is limited.
    pub target_monitor_index: Option<usize>,

    /// Pixel difference threshold (0.0–1.0). Lower = more sensitive.
    /// Defaults to 0.02 if not specified in the config file.
    #[serde(default = "default_threshold")]
    pub diff_threshold: f32,
}

fn default_threshold() -> f32 {
    0.02
}

impl AppConfig {
    /// Load configuration from `config.toml` in the given directory.
    ///
    /// Typically called with the directory where the binary resides,
    /// or the current working directory.
    pub fn load(config_dir: &Path) -> Result<Self> {
        let config_path = config_dir.join("config.toml");
        let content = fs::read_to_string(&config_path)
            .with_context(|| format!("Failed to read {}", config_path.display()))?;

        let config: AppConfig = toml::from_str(&content)
            .with_context(|| format!("Failed to parse {}", config_path.display()))?;

        // Basic validation
        if config.telegram_bot_token.is_empty() || config.telegram_bot_token == "YOUR_BOT_TOKEN" {
            anyhow::bail!("telegram_bot_token is not configured — edit config.toml");
        }
        if config.telegram_chat_id.is_empty() || config.telegram_chat_id == "YOUR_CHAT_ID" {
            anyhow::bail!("telegram_chat_id is not configured — edit config.toml");
        }
        if config.target_window_title.is_empty() {
            anyhow::bail!("target_window_title must not be empty");
        }
        if !(0.0..=3.0).contains(&config.diff_threshold) {
            anyhow::bail!(
                "diff_threshold must be between 0.0 and 3.0, got {}",
                config.diff_threshold
            );
        }

        log::info!(
            "Config loaded: window={:?}, interval={}s, threshold={}, model={}",
            config.target_window_title,
            config.check_interval_seconds,
            config.diff_threshold,
            config.vision_model
        );

        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_valid_config() {
        let toml_str = r#"
            telegram_bot_token = "123:ABC"
            telegram_chat_id = "-100123"
            vision_api_url = "http://localhost:1234"
            vision_model = "local-model"
            check_interval_seconds = 10
            target_window_title = "Remote Desktop"
            target_monitor_index = 0
            diff_threshold = 0.05
        "#;

        let config: AppConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(config.telegram_bot_token, "123:ABC");
        assert_eq!(config.telegram_chat_id, "-100123");
        assert_eq!(config.check_interval_seconds, 10);
        assert_eq!(config.target_window_title, "Remote Desktop");
        assert_eq!(config.target_monitor_index, Some(0));
        assert!((config.diff_threshold - 0.05).abs() < f32::EPSILON);
    }

    #[test]
    fn test_default_threshold() {
        let toml_str = r#"
            telegram_bot_token = "123:ABC"
            telegram_chat_id = "-100123"
            vision_api_url = "http://localhost:1234"
            vision_model = "local-model"
            check_interval_seconds = 5
            target_window_title = "Test"
            # target_monitor_index omitted (should be None)
        "#;

        let config: AppConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(config.target_monitor_index, None);
        assert!((config.diff_threshold - 0.02).abs() < f32::EPSILON);
    }
}

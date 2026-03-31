// ============================================================================
// main.rs — LazyWork: GPU-accelerated window change monitor
// ============================================================================
//
// Entry point that ties together all modules:
//   1. Load config.toml
//   2. Initialize WGPU diff engine
//   3. Main loop: capture → compare → describe → notify
//
// Architecture overview:
//
//   ┌─────────────┐     ┌──────────┐     ┌──────────────┐
//   │ Window (X11/ │────▸│ GPU Diff  │────▸│ Bounding Box │
//   │ Wayland)     │     │ (WGPU)   │     │ Result       │
//   └─────────────┘     └──────────┘     └──────┬───────┘
//                                                │
//                                    ┌───────────┴───────────┐
//                                    ▼                       ▼
//                           ┌────────────────┐    ┌──────────────────┐
//                           │ Crop + Vision  │    │ Draw BBox on     │
//                           │ AI Description │    │ Full Screenshot  │
//                           └───────┬────────┘    └────────┬─────────┘
//                                   │                      │
//                                   └──────────┬───────────┘
//                                              ▼
//                                   ┌──────────────────┐
//                                   │ Telegram Alert   │
//                                   │ (photo + caption)│
//                                   └──────────────────┘

mod capture;
mod config;
mod gpu_diff;
mod image_processing;
mod telegram;
mod vision;

use anyhow::Result;
use std::thread;
use std::time::Duration;

fn main() -> Result<()> {
    // Initialize logging — set RUST_LOG=debug for verbose output
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .format_timestamp_millis()
        .init();

    log::info!("LazyWork v{} starting...", env!("CARGO_PKG_VERSION"));

    // ── Step 1: Load configuration ──────────────────────────────────────
    let config = config::AppConfig::load(std::path::Path::new("."))?;
    let interval = Duration::from_secs(config.check_interval_seconds);

    // ── Step 2: Initialize GPU diff engine ──────────────────────────────
    log::info!("Initializing WGPU compute engine...");
    let gpu = gpu_diff::GpuDiffEngine::new()?;
    log::info!("GPU engine ready — entering main loop (interval: {:?})", interval);

    // ── Step 3: Main monitoring loop ────────────────────────────────────
    let mut prev_frame: Option<image::RgbaImage> = None;

    loop {
        // Sleep first — gives the user time to arrange windows on first run
        thread::sleep(interval);

        // Capture the target window or monitor
        let curr_frame = match capture::capture_target(&config.target_window_title, config.target_monitor_index) {
            Ok(Some(frame)) => frame,
            Ok(None) => {
                // Window not found — prev_frame stays as-is, retry next cycle
                continue;
            }
            Err(e) => {
                log::error!("Capture error: {:#}", e);
                continue;
            }
        };

        // Compare with previous frame (skip if this is the first capture)
        if let Some(ref prev) = prev_frame {
            // Only compare if dimensions match (window might have been resized)
            if prev.dimensions() != curr_frame.dimensions() {
                log::warn!(
                    "Window resized from {}x{} to {}x{} — skipping comparison",
                    prev.width(),
                    prev.height(),
                    curr_frame.width(),
                    curr_frame.height()
                );
                prev_frame = Some(curr_frame);
                continue;
            }

            match process_change(&gpu, &config, prev, &curr_frame) {
                Ok(true) => {
                    log::info!("Change processed and notified successfully");
                }
                Ok(false) => {
                    log::debug!("No significant changes detected");
                }
                Err(e) => {
                    log::error!("Error processing change: {:#}", e);
                    // Continue the loop — don't crash on transient errors
                }
            }
        } else {
            log::info!("First frame captured ({}x{}) — will compare on next cycle",
                curr_frame.width(), curr_frame.height());
        }

        // Update previous frame for next comparison
        prev_frame = Some(curr_frame);
    }
}

/// Core processing pipeline for a single frame comparison.
///
/// Returns `Ok(true)` if a change was detected and notification sent,
/// `Ok(false)` if no change, or `Err` on failure.
fn process_change(
    gpu: &gpu_diff::GpuDiffEngine,
    config: &config::AppConfig,
    prev: &image::RgbaImage,
    curr: &image::RgbaImage,
) -> Result<bool> {
    // ── GPU diff: detect changed region ─────────────────────────────────
    let bbox = match gpu.compare(prev, curr, config.diff_threshold)? {
        Some(bbox) => bbox,
        None => return Ok(false), // No changes
    };

    log::info!(
        "Change detected! {} pixels in region ({},{})→({},{})",
        bbox.changed_count,
        bbox.min_x,
        bbox.min_y,
        bbox.max_x,
        bbox.max_y
    );

    // ── Crop changed region for Vision AI ───────────────────────────────
    let cropped = image_processing::crop_region(curr, &bbox);
    let cropped_png = image_processing::encode_png(&cropped);

    // ── Get description from Vision AI ──────────────────────────────────
    let description = match vision::describe_change(&config.vision_api_url, &config.vision_model, &cropped_png) {
        Ok(desc) => desc,
        Err(e) => {
            log::warn!("Vision AI failed (will send without description): {:#}", e);
            "⚠️ Change detected (Vision AI unavailable)".to_string()
        }
    };

    // ── Draw bounding box on full screenshot ────────────────────────────
    let mut annotated = curr.clone();
    image_processing::draw_bounding_box(&mut annotated, &bbox);
    let annotated_png = image_processing::encode_png(&annotated);

    // ── Send to Telegram ────────────────────────────────────────────────
    telegram::send_photo(
        &config.telegram_bot_token,
        &config.telegram_chat_id,
        &annotated_png,
        &description,
    )?;

    Ok(true)
}

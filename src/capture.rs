// ============================================================================
// capture.rs — Window/Monitor discovery and screenshot capture via xcap
// ============================================================================

use anyhow::Result;
use image::RgbaImage;
use xcap::{Monitor, Window};

/// Captures either a specific window (by title) or an entire monitor (by index).
pub fn capture_target(
    window_title: &str,
    monitor_index: Option<usize>,
) -> Result<Option<RgbaImage>> {
    if let Some(idx) = monitor_index {
        capture_monitor(idx)
    } else {
        capture_window(window_title)
    }
}

/// Finds the first window whose title contains `target_title` and captures it.
fn capture_window(target_title: &str) -> Result<Option<RgbaImage>> {
    let windows = Window::all().map_err(|e| anyhow::anyhow!("Failed to enumerate windows: {e}"))?;

    let target_lower = target_title.to_lowercase();
    let target = windows.iter().find(|w| {
        w.title()
            .unwrap_or_default()
            .to_lowercase()
            .contains(&target_lower)
    });

    let window = match target {
        Some(w) => w,
        None => {
            let all_titles: Vec<String> = windows
                .iter()
                .map(|w| w.title().unwrap_or_else(|_| "<unreadable>".to_string()))
                .collect();
            log::warn!(
                "No window found matching title {:?}. Available windows (X11/XWayland only): {:?}",
                target_title,
                all_titles
            );
            return Ok(None);
        }
    };

    let img = window
        .capture_image()
        .map_err(|e| anyhow::anyhow!("Failed to capture window: {e}"))?;

    let rgba = RgbaImage::from_raw(img.width(), img.height(), img.into_raw())
        .ok_or_else(|| anyhow::anyhow!("Failed to convert captured image to RgbaImage"))?;

    Ok(Some(rgba))
}

/// Captures the monitor at the specified index.
fn capture_monitor(index: usize) -> Result<Option<RgbaImage>> {
    let monitors =
        Monitor::all().map_err(|e| anyhow::anyhow!("Failed to enumerate monitors: {e}"))?;

    let monitor = match monitors.get(index) {
        Some(m) => m,
        None => {
            log::error!(
                "Monitor index {} not found. Available monitors: 0 to {}",
                index,
                monitors.len().saturating_sub(1)
            );
            return Ok(None);
        }
    };

    log::debug!("Capturing monitor {}: {}x{}", index, monitor.width().unwrap_or(0), monitor.height().unwrap_or(0));

    let img = monitor
        .capture_image()
        .map_err(|e| anyhow::anyhow!("Failed to capture monitor {}: {e}", index))?;

    let rgba = RgbaImage::from_raw(img.width(), img.height(), img.into_raw())
        .ok_or_else(|| anyhow::anyhow!("Failed to convert captured image to RgbaImage"))?;

    Ok(Some(rgba))
}

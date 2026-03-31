// ============================================================================
// image_processing.rs — CPU-side image manipulation: crop, draw bbox, encode
// ============================================================================

use crate::gpu_diff::BoundingBox;
use image::{Rgba, RgbaImage};
use std::io::Cursor;

/// Padding (in pixels) added around the bounding box when cropping.
const CROP_PADDING: u32 = 10;

/// Color for the bounding box overlay (bright red, full opacity).
const BBOX_COLOR: Rgba<u8> = Rgba([255, 0, 0, 255]);

/// Default line thickness for the bounding box rectangle.
const BBOX_THICKNESS: u32 = 3;

/// Crop the changed region from the image, with some padding.
///
/// Returns a new sub-image containing the bounding box area plus
/// `CROP_PADDING` pixels on each side (clamped to image bounds).
pub fn crop_region(img: &RgbaImage, bbox: &BoundingBox) -> RgbaImage {
    let (img_w, img_h) = img.dimensions();

    // Apply padding, clamped to image boundaries
    let x0 = bbox.min_x.saturating_sub(CROP_PADDING);
    let y0 = bbox.min_y.saturating_sub(CROP_PADDING);
    let x1 = (bbox.max_x + CROP_PADDING).min(img_w - 1);
    let y1 = (bbox.max_y + CROP_PADDING).min(img_h - 1);

    let crop_w = x1 - x0 + 1;
    let crop_h = y1 - y0 + 1;

    // Create the cropped sub-image
    let mut cropped = RgbaImage::new(crop_w, crop_h);
    for dy in 0..crop_h {
        for dx in 0..crop_w {
            let pixel = img.get_pixel(x0 + dx, y0 + dy);
            cropped.put_pixel(dx, dy, *pixel);
        }
    }

    cropped
}

/// Draw a bounding box rectangle on the image (in-place).
///
/// Draws a hollow rectangle with `BBOX_THICKNESS` pixels wide lines
/// in `BBOX_COLOR` (bright red). The rectangle is clamped to image bounds.
pub fn draw_bounding_box(img: &mut RgbaImage, bbox: &BoundingBox) {
    let (img_w, img_h) = img.dimensions();

    // Clamp bbox to image boundaries
    let x0 = bbox.min_x.min(img_w.saturating_sub(1));
    let y0 = bbox.min_y.min(img_h.saturating_sub(1));
    let x1 = bbox.max_x.min(img_w.saturating_sub(1));
    let y1 = bbox.max_y.min(img_h.saturating_sub(1));

    let thickness = BBOX_THICKNESS;

    // Top edge
    for t in 0..thickness {
        let y = y0.saturating_sub(t);
        if y < img_h {
            for x in x0.saturating_sub(thickness)..=(x1 + thickness).min(img_w - 1) {
                img.put_pixel(x, y, BBOX_COLOR);
            }
        }
    }

    // Bottom edge
    for t in 0..thickness {
        let y = (y1 + t).min(img_h - 1);
        for x in x0.saturating_sub(thickness)..=(x1 + thickness).min(img_w - 1) {
            img.put_pixel(x, y, BBOX_COLOR);
        }
    }

    // Left edge
    for t in 0..thickness {
        let x = x0.saturating_sub(t);
        if x < img_w {
            for y in y0..=y1 {
                img.put_pixel(x, y, BBOX_COLOR);
            }
        }
    }

    // Right edge
    for t in 0..thickness {
        let x = (x1 + t).min(img_w - 1);
        for y in y0..=y1 {
            img.put_pixel(x, y, BBOX_COLOR);
        }
    }
}

/// Encode an RGBA image as PNG bytes (suitable for HTTP upload).
pub fn encode_png(img: &RgbaImage) -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, image::ImageFormat::Png)
        .expect("PNG encoding should not fail for valid RgbaImage");
    buf.into_inner()
}

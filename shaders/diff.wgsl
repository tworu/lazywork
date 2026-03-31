// ============================================================================
// diff.wgsl — Compute shader for pixel-level image comparison with bounding box
// ============================================================================
//
// Compares two RGBA textures pixel-by-pixel. For each pixel whose color
// difference exceeds a configurable threshold, we atomically update a
// bounding box (min_x, min_y, max_x, max_y) and increment a change counter.
//
// The result buffer layout (5 × u32):
//   [0] min_x  — initialized to image width  (will shrink via atomicMin)
//   [1] min_y  — initialized to image height (will shrink via atomicMin)
//   [2] max_x  — initialized to 0            (will grow  via atomicMax)
//   [3] max_y  — initialized to 0            (will grow  via atomicMax)
//   [4] changed_count — initialized to 0     (incremented per changed pixel)

// Previous frame texture (read-only)
@group(0) @binding(0)
var tex_prev: texture_2d<f32>;

// Current frame texture (read-only)
@group(0) @binding(1)
var tex_curr: texture_2d<f32>;

// Bounding box result buffer (atomic read-write)
struct BBoxBuffer {
    min_x: atomic<u32>,
    min_y: atomic<u32>,
    max_x: atomic<u32>,
    max_y: atomic<u32>,
    changed_count: atomic<u32>,
}

@group(0) @binding(2)
var<storage, read_write> bbox: BBoxBuffer;

// Threshold uniform — pixels with a summed channel difference below this
// value are considered unchanged. Passed from Rust side.
struct Params {
    threshold: f32,
}

@group(0) @binding(3)
var<uniform> params: Params;

// 16×16 workgroup — 256 threads, well-suited for RTX 3080 Ti (SM86)
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;

    // Texel dimensions — guard against out-of-bounds threads in the last
    // workgroup dispatch when image dimensions aren't multiples of 16.
    let dims = textureDimensions(tex_prev);
    if x >= dims.x || y >= dims.y {
        return;
    }

    let coord = vec2<i32>(i32(x), i32(y));

    // Load pixels from both frames (mip level 0)
    let prev = textureLoad(tex_prev, coord, 0);
    let curr = textureLoad(tex_curr, coord, 0);

    // Per-channel absolute difference, summed across RGB (ignore alpha)
    let diff = abs(curr.rgb - prev.rgb);
    let total_diff = diff.r + diff.g + diff.b;

    // If difference exceeds the threshold → pixel changed
    if total_diff > params.threshold {
        // Expand bounding box to include this pixel
        atomicMin(&bbox.min_x, x);
        atomicMin(&bbox.min_y, y);
        atomicMax(&bbox.max_x, x);
        atomicMax(&bbox.max_y, y);
        atomicAdd(&bbox.changed_count, 1u);
    }
}

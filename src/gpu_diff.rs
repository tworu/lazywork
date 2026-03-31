// ============================================================================
// gpu_diff.rs — WGPU-based image comparison engine using compute shaders
// ============================================================================
//
// Uploads two RGBA images as GPU textures, dispatches a compute shader
// that compares them pixel-by-pixel, and reads back a bounding box of
// the changed region via atomic reduction.

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use image::RgbaImage;
use wgpu::util::DeviceExt;

/// Bounding box of the changed region (pixel coordinates).
#[derive(Debug, Clone, Copy)]
pub struct BoundingBox {
    pub min_x: u32,
    pub min_y: u32,
    pub max_x: u32,
    pub max_y: u32,
    pub changed_count: u32,
}

/// GPU-side bounding box buffer layout (must match WGSL struct).
/// We use raw u32 here because atomics in WGSL map to regular u32 on CPU.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuBBox {
    min_x: u32,
    min_y: u32,
    max_x: u32,
    max_y: u32,
    changed_count: u32,
}

/// Threshold uniform (must match WGSL `Params` struct).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    threshold: f32,
}

/// Holds all persistent WGPU state needed for diff operations.
pub struct GpuDiffEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl GpuDiffEngine {
    /// Initialize WGPU: request a high-performance GPU adapter, create a device,
    /// compile the compute shader, and create the pipeline.
    pub fn new() -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..Default::default()
        });

        // Request high-performance adapter (discrete GPU = RTX 3080 Ti)
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .context("No suitable GPU adapter found — is Vulkan available?")?;

        log::info!("GPU adapter: {:?}", adapter.get_info().name);

        // Request device with default limits (enough for our use case)
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("lazywork_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .context("Failed to create GPU device")?;

        // Load the compute shader from the embedded WGSL source
        let shader_source = include_str!("../shaders/diff.wgsl");
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("diff_shader"),
            source: wgpu::ShaderSource::Wgsl(shader_source.into()),
        });

        // Define the bind group layout matching the shader's @group(0) bindings
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("diff_bind_group_layout"),
            entries: &[
                // @binding(0): previous frame texture
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // @binding(1): current frame texture
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // @binding(2): bounding box storage buffer
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // @binding(3): params uniform buffer
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        // Create compute pipeline
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("diff_pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("diff_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader_module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        log::info!("GPU diff engine initialized successfully");

        Ok(Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
        })
    }

    /// Compare two RGBA images on the GPU and return the bounding box of changes.
    ///
    /// Returns `None` if no pixels changed (within the threshold).
    /// Both images must have the same dimensions.
    pub fn compare(
        &self,
        prev: &RgbaImage,
        curr: &RgbaImage,
        threshold: f32,
    ) -> Result<Option<BoundingBox>> {
        let (width, height) = prev.dimensions();

        // Sanity check: both images must be the same size
        if prev.dimensions() != curr.dimensions() {
            anyhow::bail!(
                "Image dimension mismatch: prev={}x{}, curr={}x{}",
                width,
                height,
                curr.width(),
                curr.height()
            );
        }

        // --- Upload textures ---
        let tex_size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        let tex_prev = self.create_texture("tex_prev", tex_size, prev.as_raw());
        let tex_curr = self.create_texture("tex_curr", tex_size, curr.as_raw());

        let view_prev = tex_prev.create_view(&wgpu::TextureViewDescriptor::default());
        let view_curr = tex_curr.create_view(&wgpu::TextureViewDescriptor::default());

        // --- Bounding box result buffer ---
        // Initialize: min = large values (will shrink), max = 0 (will grow), count = 0
        let initial_bbox = GpuBBox {
            min_x: width,
            min_y: height,
            max_x: 0,
            max_y: 0,
            changed_count: 0,
        };

        let bbox_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bbox_buffer"),
                contents: bytemuck::bytes_of(&initial_bbox),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });

        // --- Params uniform ---
        let params = Params { threshold };
        let params_buffer =
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("params_buffer"),
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });

        // --- Staging buffer for readback ---
        let staging_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging_buffer"),
            size: std::mem::size_of::<GpuBBox>() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- Bind group ---
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("diff_bind_group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view_prev),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view_curr),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bbox_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buffer.as_entire_binding(),
                },
            ],
        });

        // --- Dispatch compute shader ---
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("diff_encoder"),
            });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("diff_pass"),
                timestamp_writes: None,
            });

            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);

            // Dispatch ceil(width/16) × ceil(height/16) workgroups
            let wg_x = (width + 15) / 16;
            let wg_y = (height + 15) / 16;
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        // Copy result from storage buffer to staging buffer
        encoder.copy_buffer_to_buffer(
            &bbox_buffer,
            0,
            &staging_buffer,
            0,
            std::mem::size_of::<GpuBBox>() as u64,
        );

        self.queue.submit(std::iter::once(encoder.finish()));

        // --- Read back results ---
        let buffer_slice = staging_buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).unwrap();
        });

        // Poll the device until the buffer is mapped
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .context("GPU channel closed unexpectedly")?
            .context("Failed to map staging buffer")?;

        let data = buffer_slice.get_mapped_range();
        let result: GpuBBox = *bytemuck::from_bytes(&data);
        drop(data);
        staging_buffer.unmap();

        // Check if any pixels changed
        if result.changed_count == 0 {
            log::debug!("No changes detected");
            return Ok(None);
        }

        let bbox = BoundingBox {
            min_x: result.min_x,
            min_y: result.min_y,
            max_x: result.max_x,
            max_y: result.max_y,
            changed_count: result.changed_count,
        };

        log::info!(
            "Detected {} changed pixels — bbox: ({},{}) to ({},{})",
            bbox.changed_count,
            bbox.min_x,
            bbox.min_y,
            bbox.max_x,
            bbox.max_y
        );

        Ok(Some(bbox))
    }

    /// Helper: create a 2D RGBA8 texture and upload pixel data to it.
    fn create_texture(&self, label: &str, size: wgpu::Extent3d, data: &[u8]) -> wgpu::Texture {
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * size.width),
                rows_per_image: Some(size.height),
            },
            size,
        );

        texture
    }
}

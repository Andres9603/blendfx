use crate::GpuContext;
use bytemuck::{Pod, Zeroable};
use wgpu::{
    BindGroup, BindGroupLayout, Buffer, CommandEncoder, ComputePipeline, Device, TextureView,
};

/// Uniform alineado estrictamente a 64 bytes (4 bloques de 16 bytes para WGSL)
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct EdgePassParams {
    pub viewport_size: [u32; 2],   // 8 bytes
    pub z_near: f32,               // 4 bytes
    pub selected_entity_id: u32,   // 4 bytes  -> 16 bytes
    pub edge_color: [f32; 4],      // 16 bytes -> 32 bytes
    pub highlight_color: [f32; 4], // 16 bytes -> 48 bytes
    pub depth_threshold: f32,      // 4 bytes
    pub _pad0: [f32; 3],           // 12 bytes -> 64 bytes
}

const _: () = assert!(std::mem::size_of::<EdgePassParams>() == 64);

pub struct CadEdgeComputePass {
    pub params_buffer: Buffer,
    pub bind_group_layout: BindGroupLayout,
    pub pipeline: ComputePipeline,
}

impl CadEdgeComputePass {
    pub fn new(device: &Device) -> Self {
        let params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CadEdgePass_ParamsBuffer"),
            size: std::mem::size_of::<EdgePassParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("CadEdgePass_BGL"),
            entries: &[
                // @binding(0): Uniform Params
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(64),
                    },
                    count: None,
                },
                // @binding(1): Depth32Float Texture (Reverse-Z)
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // @binding(2): Entity ID Texture (R32Uint)
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // @binding(3): Color Input Texture
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // @binding(4): Storage Output Texture (rgba8unorm)
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("CadEdgeHalo_ComputeShader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../../shaders/work_mode/edge_detect_halo.wgsl").into(),
            ),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("CadEdgePass_PipelineLayout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("CadEdgeHalo_ComputePipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Self {
            params_buffer,
            bind_group_layout,
            pipeline,
        }
    }

    pub fn create_bind_group(
        &self,
        device: &Device,
        depth_view: &TextureView,
        id_pick_view: &TextureView,
        color_in_view: &TextureView,
        color_out_view: &TextureView,
    ) -> BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("CadEdgePass_BindGroup"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(id_pick_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(color_in_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(color_out_view),
                },
            ],
        })
    }

    pub fn dispatch(
        &self,
        ctx: &GpuContext,
        encoder: &mut CommandEncoder,
        bind_group: &BindGroup,
        params: &EdgePassParams,
    ) {
        ctx.upload_zero_copy(&self.params_buffer, 0, bytemuck::bytes_of(params));

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("CAD_Edge_Halo_ComputePass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.pipeline);
        cpass.set_bind_group(0, bind_group, &[]);

        let wg_x = params.viewport_size[0].div_ceil(16);
        let wg_y = params.viewport_size[1].div_ceil(16);
        cpass.dispatch_workgroups(wg_x, wg_y, 1);
    }
}
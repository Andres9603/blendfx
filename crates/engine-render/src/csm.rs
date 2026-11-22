use crate::{
    profiler::{
        GpuProfiler, Q_CSM0_END, Q_CSM0_START, Q_CSM1_END, Q_CSM1_START, Q_CSM2_END, Q_CSM2_START,
        Q_CSM3_END, Q_CSM3_START, Q_CULL_CSM_END, Q_CULL_CSM_START,
    },
    GpuContext, GpuVertex, SceneMegaBuffers,
};
use bytemuck::{Pod, Zeroable};
use engine_core::{Camera, CullFrustumUniform, DrawIndexedIndirectArgs};
use glam::{Mat4, Vec3, Vec4};
use wgpu::{
    BindGroup, BindGroupLayout, Buffer, CommandEncoder, ComputePipeline, RenderPipeline, Sampler,
    TextureView,
};

pub const CSM_CASCADE_COUNT: usize = 4;
pub const CSM_SHADOW_RES: u32 = 2048;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CsmUniform {
    pub light_view_proj: [[[f32; 4]; 4]; CSM_CASCADE_COUNT], // 256 bytes
    pub cascade_splits: [f32; CSM_CASCADE_COUNT],            // 16 bytes
}
const _: () = assert!(std::mem::size_of::<CsmUniform>() == 272);

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct CascadeIndexUniform {
    cascade_index: u32,
    _pad: [u32; 3],
}

pub struct CsmShadowSystem {
    pub uniform_buffer: Buffer,
    pub shadow_array_view: TextureView,
    pub cascade_slice_views: [TextureView; CSM_CASCADE_COUNT],
    pub shadow_sampler: Sampler,

    // Recursos independientes de GPU-Driven Culling por cascada
    cull_frustum_buffers: [Buffer; CSM_CASCADE_COUNT],
    cull_frustum_bgs: [BindGroup; CSM_CASCADE_COUNT],
    cull_work_bgs: [BindGroup; CSM_CASCADE_COUNT],
    indirect_draw_buffers: [Buffer; CSM_CASCADE_COUNT],
    indirect_count_buffers: [Buffer; CSM_CASCADE_COUNT],

    depth_pipeline: RenderPipeline,
    depth_csm_bind_groups: [BindGroup; CSM_CASCADE_COUNT],
    unclipped_depth: bool,
}

impl CsmShadowSystem {
    pub fn new(
        ctx: &GpuContext,
        cull_frustum_bgl: &BindGroupLayout,
        cull_work_bgl: &BindGroupLayout,
        render_instance_bgl: &BindGroupLayout,
        instance_buffer: &Buffer,
        max_instances: u64,
    ) -> Self {
        let device = &ctx.device;
        let unclipped_depth = ctx.supports_depth_clip_control;

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CSM_UniformBuffer"),
            size: std::mem::size_of::<CsmUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shadow_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("CSM_Depth32Float_Array4"),
            size: wgpu::Extent3d {
                width: CSM_SHADOW_RES,
                height: CSM_SHADOW_RES,
                depth_or_array_layers: CSM_CASCADE_COUNT as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        let shadow_array_view = shadow_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("CSM_ArrayView"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });

        let cascade_slice_views = std::array::from_fn(|i| {
            shadow_texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("CSM_CascadeSliceView"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: i as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });

        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("CSM_ComparisonSampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        // Buffers de culling independientes por cascada
        let cull_frustum_buffers = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("CSM_CullFrustumBuf_{i}")),
                size: std::mem::size_of::<CullFrustumUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        let indirect_draw_buffers = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("CSM_IndirectDrawBuf_{i}")),
                size: max_instances * std::mem::size_of::<DrawIndexedIndirectArgs>() as u64,
                usage: wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        let indirect_count_buffers = std::array::from_fn(|i| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("CSM_IndirectCountBuf_{i}")),
                size: std::mem::size_of::<u32>() as u64,
                usage: wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });

        let cull_frustum_bgs = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("CSM_CullFrustum_BG_{i}")),
                layout: cull_frustum_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cull_frustum_buffers[i].as_entire_binding(),
                }],
            })
        });

        let cull_work_bgs = std::array::from_fn(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("CSM_CullWork_BG_{i}")),
                layout: cull_work_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: instance_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: indirect_draw_buffers[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: indirect_count_buffers[i].as_entire_binding(),
                    },
                ],
            })
        });

        // Pipeline de profundidad solo vértices con DEPTH_CLIP_CONTROL (unclipped_depth)
        let depth_csm_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("CSM_DepthPass_BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(272),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(16),
                    },
                    count: None,
                },
            ],
        });

        let depth_csm_bind_groups = std::array::from_fn(|i| {
            let idx_data = CascadeIndexUniform {
                cascade_index: i as u32,
                _pad: [0; 3],
            };
            let idx_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("CSM_CascadeIdxBuf"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: true,
            });
            idx_buf
                .slice(..)
                .get_mapped_range_mut()
                .copy_from_slice(bytemuck::bytes_of(&idx_data));
            idx_buf.unmap();

            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("CSM_DepthPass_BG"),
                layout: &depth_csm_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: idx_buf.as_entire_binding(),
                    },
                ],
            })
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("CSM_DepthOnly_Shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../../shaders/realistic_mode/csm_depth.wgsl").into(),
            ),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("CSM_DepthPipelineLayout"),
            bind_group_layouts: &[&depth_csm_bgl, render_instance_bgl],
            push_constant_ranges: &[],
        });

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3],
        };

        let depth_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("CSM_DepthOnly_Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[vertex_layout],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Front),
                unclipped_depth, // Evita cortar sombras de edificios altos detrás del near solar
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Self {
            uniform_buffer,
            shadow_array_view,
            cascade_slice_views,
            shadow_sampler,
            cull_frustum_buffers,
            cull_frustum_bgs,
            cull_work_bgs,
            indirect_draw_buffers,
            indirect_count_buffers,
            depth_pipeline,
            depth_csm_bind_groups,
            unclipped_depth,
        }
    }

    /// Calcula las 4 matrices ortográficas con Texel Snapping y actualiza los 4 frustums de culling solar
    pub fn update_cascades(
        &self,
        ctx: &GpuContext,
        camera: &Camera,
        sun_dir: Vec3,
        instance_count: u32,
    ) {
        let splits = [18.0_f32, 55.0, 140.0, 320.0];
        let mut light_matrices = [[[0.0; 4]; 4]; CSM_CASCADE_COUNT];

        let view = Mat4::look_at_rh(camera.position, camera.target, camera.up);
        let light_dir = sun_dir.normalize_or_zero();
        let light_up = if light_dir.y.abs() > 0.98 { Vec3::Z } else { Vec3::Y };

        let mut prev_split = camera.z_near;
        for i in 0..CSM_CASCADE_COUNT {
            let far_split = splits[i];
            let sub_proj = Mat4::perspective_rh(camera.fovy_radians, camera.aspect, prev_split, far_split);
            let inv_vp = (sub_proj * view).inverse();

            let mut center = Vec3::ZERO;
            let mut corners = [Vec3::ZERO; 8];
            let mut idx = 0;
            for x in [-1.0_f32, 1.0] {
                for y in [-1.0_f32, 1.0] {
                    for z in [0.0_f32, 1.0] {
                        let pt = inv_vp * Vec4::new(x, y, z, 1.0);
                        let world_pt = pt.truncate() / pt.w;
                        corners[idx] = world_pt;
                        center += world_pt;
                        idx += 1;
                    }
                }
            }
            center /= 8.0;

            let mut radius = 0.0_f32;
            for c in &corners {
                radius = radius.max(c.distance(center));
            }
            radius = (radius * 16.0).ceil() / 16.0;

            let light_view = Mat4::look_at_rh(center + light_dir * (radius * 2.5), center, light_up);
            let light_proj =
                Mat4::orthographic_rh(-radius, radius, -radius, radius, 0.1, radius * 5.0);

            let mut shadow_vp = light_proj * light_view;
            let origin = shadow_vp * Vec4::new(0.0, 0.0, 0.0, 1.0);
            let half_res = (CSM_SHADOW_RES as f32) * 0.5;
            let tx = (origin.x * half_res).round() - (origin.x * half_res);
            let ty = (origin.y * half_res).round() - (origin.y * half_res);
            shadow_vp.w_axis.x += tx / half_res;
            shadow_vp.w_axis.y += ty / half_res;

            light_matrices[i] = shadow_vp.to_cols_array_2d();

            // Subir el frustum independiente de esta cascada al Compute Shader
            let cull_uniform = CullFrustumUniform {
                frustum_planes: Camera::extract_csm_frustum_planes(&shadow_vp, self.unclipped_depth),
                instance_count,
                _pad: [0; 3],
            };
            ctx.upload_zero_copy(
                &self.cull_frustum_buffers[i],
                0,
                bytemuck::bytes_of(&cull_uniform),
            );

            prev_split = far_split;
        }

        let uniform = CsmUniform {
            light_view_proj: light_matrices,
            cascade_splits: splits,
        };
        ctx.upload_zero_copy(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniform));
    }

    /// Ejecuta el Frustum Culling de las 4 cascadas solares dentro de un único ComputePass
    pub fn dispatch_culling(
        &self,
        encoder: &mut CommandEncoder,
        cull_pipeline: &ComputePipeline,
        instance_count: u32,
        supports_indirect_count: bool,
        profiler: &GpuProfiler,
    ) {
        for i in 0..CSM_CASCADE_COUNT {
            encoder.clear_buffer(&self.indirect_count_buffers[i], 0, None);
            if !supports_indirect_count {
                encoder.clear_buffer(&self.indirect_draw_buffers[i], 0, None);
            }
        }

        let workgroups = (instance_count + 63) / 64;
        if workgroups == 0 {
            return;
        }

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("CSM_Cascades_Culling_ComputePass"),
            timestamp_writes: profiler.compute_timestamps(Q_CULL_CSM_START, Q_CULL_CSM_END),
        });
        cpass.set_pipeline(cull_pipeline);
        for i in 0..CSM_CASCADE_COUNT {
            cpass.set_bind_group(0, &self.cull_frustum_bgs[i], &[]);
            cpass.set_bind_group(1, &self.cull_work_bgs[i], &[]);
            cpass.dispatch_workgroups(workgroups, 1, 1);
        }
    }

    /// Graba los 4 pases de profundidad consumiendo el buffer indirecto propio de cada cascada
    pub fn render_shadow_passes(
        &self,
        encoder: &mut CommandEncoder,
        mega_buffers: &SceneMegaBuffers,
        render_instance_bind_group: &BindGroup,
        supports_indirect_count: bool,
        profiler: &GpuProfiler,
    ) {
        let query_pairs = [
            (Q_CSM0_START, Q_CSM0_END),
            (Q_CSM1_START, Q_CSM1_END),
            (Q_CSM2_START, Q_CSM2_END),
            (Q_CSM3_START, Q_CSM3_END),
        ];

        for i in 0..CSM_CASCADE_COUNT {
            let (qs, qe) = query_pairs[i];
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("CSM_Cascade_DepthPass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.cascade_slice_views[i],
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: profiler.render_timestamps(qs, qe),
                occlusion_query_set: None,
            });

            rpass.set_pipeline(&self.depth_pipeline);
            rpass.set_bind_group(0, &self.depth_csm_bind_groups[i], &[]);
            rpass.set_bind_group(1, render_instance_bind_group, &[]);
            rpass.set_vertex_buffer(0, mega_buffers.global_vertex_buffer.slice(..));
            rpass.set_index_buffer(
                mega_buffers.global_index_buffer.slice(..),
                wgpu::IndexFormat::Uint32,
            );

            if supports_indirect_count {
                rpass.multi_draw_indexed_indirect_count(
                    &self.indirect_draw_buffers[i],
                    0,
                    &self.indirect_count_buffers[i],
                    0,
                    mega_buffers.instance_count,
                );
            } else {
                rpass.multi_draw_indexed_indirect(
                    &self.indirect_draw_buffers[i],
                    0,
                    mega_buffers.instance_count,
                );
            }
        }
    }
}
use crate::{
    csm::CsmShadowSystem,
    pbr::{EnvironmentUniform, PbrResources},
    profiler::{
        FrameTimingsMs, GpuProfiler, Q_CULL_CAM_END, Q_CULL_CAM_START, Q_VIEWPORT_END,
        Q_VIEWPORT_START,
    },
    GpuContext, GpuVertex, SceneMegaBuffers,
};
use anyhow::Result;
use engine_core::{Camera, CameraUniform, CullFrustumUniform, InstanceCullData};
use glam::Vec3;

const WORKGROUP_SIZE: u32 = 64;

struct FramebufferAttachments {
    depth_view: wgpu::TextureView,
    id_pick_texture: wgpu::Texture,
    id_pick_view: wgpu::TextureView,
}

impl FramebufferAttachments {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let extent = wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        };

        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ReverseZ_Depth32Float_Texture"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        let id_pick_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("EntityID_R32Uint_PickingTexture"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Uint,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        Self {
            depth_view: depth_texture.create_view(&wgpu::TextureViewDescriptor::default()),
            id_pick_view: id_pick_texture.create_view(&wgpu::TextureViewDescriptor::default()),
            id_pick_texture,
        }
    }
}

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    pub ctx: GpuContext,
    pub mega_buffers: SceneMegaBuffers,
    attachments: FramebufferAttachments,
    csm: CsmShadowSystem,
    pbr: PbrResources,
    profiler: GpuProfiler,

    camera_buffer: wgpu::Buffer,
    cam_cull_frustum_buffer: wgpu::Buffer,
    sun_dir: Vec3,

    camera_bind_group: wgpu::BindGroup,
    cam_cull_frustum_bg: wgpu::BindGroup,
    cam_cull_work_bg: wgpu::BindGroup,
    render_instance_bind_group: wgpu::BindGroup,

    cull_pipeline: wgpu::ComputePipeline,
    viewport_pipeline: wgpu::RenderPipeline,
}

impl Renderer {
    /// Desacoplado de winit: acepta cualquier SurfaceTarget<'static> (ventana nativa o viewport externo)
    pub async fn new(
        surface_target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
        max_vertices: u64,
        max_indices: u64,
        max_instances: u64,
    ) -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            flags: wgpu::InstanceFlags::from_build_config(),
            ..Default::default()
        });

        let surface = instance.create_surface(surface_target)?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| anyhow::anyhow!("No se encontró una GPU compatible con Vulkan/DX12/Metal"))?;

        let ctx = GpuContext::new(&adapter).await?;
        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(surface_caps.formats[0]);

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: width.max(1),
            height: height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&ctx.device, &surface_config);

        let attachments =
            FramebufferAttachments::new(&ctx.device, surface_config.width, surface_config.height);
        let mega_buffers =
            SceneMegaBuffers::try_new(&ctx.device, max_vertices, max_indices, max_instances, 256 << 20)?;
        let profiler = GpuProfiler::new(&ctx.device, &ctx.queue, ctx.supports_timestamp_query);

        let camera_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CameraUniformBuffer"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let cam_cull_frustum_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CamCullFrustumBuffer"),
            size: std::mem::size_of::<CullFrustumUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Layouts inmutables
        let camera_bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Group0_Camera_BGL"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(
                            std::mem::size_of::<CameraUniform>() as u64,
                        ),
                    },
                    count: None,
                }],
            });

        let cull_frustum_bgl =
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("Cull_Group0_Frustum_BGL"),
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: std::num::NonZeroU64::new(
                                std::mem::size_of::<CullFrustumUniform>() as u64,
                            ),
                        },
                        count: None,
                    }],
                });

        let cull_work_bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Cull_Group1_Work_BGL"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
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
                ],
            });

        let render_instance_bgl =
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("Group3_RenderInstances_BGL"),
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    }],
                });

        let csm = CsmShadowSystem::new(
            &ctx,
            &cull_frustum_bgl,
            &cull_work_bgl,
            &render_instance_bgl,
            &mega_buffers.instance_buffer,
            max_instances,
        );
        let pbr = PbrResources::new(&ctx, &csm);

        // BindGroups
        let camera_bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Group0_Camera_BG"),
            layout: &camera_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        let cam_cull_frustum_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("CamCull_Frustum_BG"),
            layout: &cull_frustum_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: cam_cull_frustum_buffer.as_entire_binding(),
            }],
        });

        let cam_cull_work_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("CamCull_Work_BG"),
            layout: &cull_work_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: mega_buffers.instance_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: mega_buffers.indirect_draw_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: mega_buffers.indirect_count_buffer.as_entire_binding(),
                },
            ],
        });

        let render_instance_bind_group =
            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Group3_RenderInstances_BG"),
                layout: &render_instance_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: mega_buffers.instance_buffer.as_entire_binding(),
                }],
            });

        // Compute Pipeline (Frustum Culling compactado en SRAM)
        let cull_shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Cull_SRAM_ComputeShader"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("../../../shaders/common/cull.wgsl").into(),
                ),
            });

        let cull_pipeline_layout =
            ctx.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("Cull_PipelineLayout"),
                    bind_group_layouts: &[&cull_frustum_bgl, &cull_work_bgl],
                    push_constant_ranges: &[],
                });

        let cull_pipeline =
            ctx.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("GPU_Driven_SRAM_CullPipeline"),
                    layout: Some(&cull_pipeline_layout),
                    module: &cull_shader,
                    entry_point: Some("cs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });

        // Render Pipeline (PBR + CSM + Reverse-Z + MRT ID Picking)
        let viewport_shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("PBR_CSM_ViewportShader"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("../../../shaders/realistic_mode/pbr_viewport.wgsl").into(),
                ),
            });

        let viewport_pipeline_layout =
            ctx.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("PBR_Viewport_PipelineLayout"),
                    bind_group_layouts: &[
                        &camera_bgl,
                        &pbr.env_bgl,
                        &pbr.material_bgl,
                        &render_instance_bgl,
                    ],
                    push_constant_ranges: &[],
                });

        let vertex_buffer_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3,
                1 => Float32,
                2 => Float32x3,
                3 => Float32,
            ],
        };

        let viewport_pipeline =
            ctx.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("PBR_ReverseZ_CSM_Pipeline"),
                    layout: Some(&viewport_pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &viewport_shader,
                        entry_point: Some("vs_main"),
                        buffers: &[vertex_buffer_layout],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &viewport_shader,
                        entry_point: Some("fs_main"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[
                            Some(wgpu::ColorTargetState {
                                format: surface_config.format,
                                blend: Some(wgpu::BlendState::REPLACE),
                                write_mask: wgpu::ColorWrites::ALL,
                            }),
                            Some(wgpu::ColorTargetState {
                                format: wgpu::TextureFormat::R32Uint,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            }),
                        ],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: Some(wgpu::Face::Back),
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: true,
                        depth_compare: wgpu::CompareFunction::Greater,
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    multiview: None,
                    cache: None,
                });

        let sun_dir = Vec3::from_array(EnvironmentUniform::default().sun_dir).normalize();

        Ok(Self {
            surface,
            surface_config,
            ctx,
            mega_buffers,
            attachments,
            csm,
            pbr,
            profiler,
            camera_buffer,
            cam_cull_frustum_buffer,
            sun_dir,
            camera_bind_group,
            cam_cull_frustum_bg,
            cam_cull_work_bg,
            render_instance_bind_group,
            cull_pipeline,
            viewport_pipeline,
        })
    }

    pub fn upload_instances(&mut self, instances: &[InstanceCullData]) {
        self.mega_buffers.instance_count = instances.len() as u32;
        self.ctx.upload_zero_copy(
            &self.mega_buffers.instance_buffer,
            0,
            bytemuck::cast_slice(instances),
        );
    }

    pub fn id_pick_texture(&self) -> &wgpu::Texture {
        &self.attachments.id_pick_texture
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.surface_config.width = width;
            self.surface_config.height = height;
            self.surface.configure(&self.ctx.device, &self.surface_config);
            self.attachments = FramebufferAttachments::new(&self.ctx.device, width, height);
        }
    }

    pub fn render_frame(&mut self, camera: &Camera, camera_dirty: bool) -> FrameTimingsMs {
        // 1. Recolectar tiempos GPU anteriores sin bloquear
        self.profiler.poll_results(&self.ctx.device);

        // 2. Actualizar cámara y cascadas CSM solo cuando haya movimiento
        if camera_dirty {
            let cam_uniform = camera.to_uniform();
            self.ctx
                .upload_zero_copy(&self.camera_buffer, 0, bytemuck::bytes_of(&cam_uniform));

            let cam_cull_uniform = CullFrustumUniform {
                frustum_planes: cam_uniform.frustum_planes,
                instance_count: self.mega_buffers.instance_count,
                _pad: [0; 3],
            };
            self.ctx.upload_zero_copy(
                &self.cam_cull_frustum_buffer,
                0,
                bytemuck::bytes_of(&cam_cull_uniform),
            );

            self.csm.update_cascades(
                &self.ctx,
                camera,
                self.sun_dir,
                self.mega_buffers.instance_count,
            );
        }

        let surface_texture = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Outdated | wgpu::SurfaceError::Lost) => {
                self.surface.configure(&self.ctx.device, &self.surface_config);
                return self.profiler.last_timings;
            }
            Err(e) => {
                log::error!("Error de superficie wgpu: {:?}", e);
                return self.profiler.last_timings;
            }
        };

        let surface_view = surface_texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder =
            self.ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("blendfx_MainFrame_Encoder"),
                });

        // PASO A: Frustum Culling de Cámara Principal (SRAM Compactado)
        self.mega_buffers.reset_draw_count(&mut encoder);
        if !self.ctx.supports_indirect_count {
            encoder.clear_buffer(&self.mega_buffers.indirect_draw_buffer, 0, None);
        }
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("MainCamera_Culling_ComputePass"),
                timestamp_writes: self
                    .profiler
                    .compute_timestamps(Q_CULL_CAM_START, Q_CULL_CAM_END),
            });
            cpass.set_pipeline(&self.cull_pipeline);
            cpass.set_bind_group(0, &self.cam_cull_frustum_bg, &[]);
            cpass.set_bind_group(1, &self.cam_cull_work_bg, &[]);
            let workgroups = self.mega_buffers.instance_count.div_ceil(WORKGROUP_SIZE);
            if workgroups > 0 {
                cpass.dispatch_workgroups(workgroups, 1, 1);
            }
        }

        // PASO B: Frustum Culling Independiente para las 4 Cascadas CSM
        self.csm.dispatch_culling(
            &mut encoder,
            &self.cull_pipeline,
            self.mega_buffers.instance_count,
            self.ctx.supports_indirect_count,
            &self.profiler,
        );

        // PASO C: Renderizado de los 4 Mapas de Sombras Solares
        self.csm.render_shadow_passes(
            &mut encoder,
            &self.mega_buffers,
            &self.render_instance_bind_group,
            self.ctx.supports_indirect_count,
            &self.profiler,
        );

        // PASO D: Viewport Principal PBR + Sombras CSM + Reverse-Z + Picking MRT
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("MainViewport_PBR_RenderPass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &surface_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.42,
                                g: 0.58,
                                b: 0.78,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.attachments.id_pick_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.attachments.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0), // Reverse-Z
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: self
                    .profiler
                    .render_timestamps(Q_VIEWPORT_START, Q_VIEWPORT_END),
                occlusion_query_set: None,
            });

            rpass.set_pipeline(&self.viewport_pipeline);
            rpass.set_bind_group(0, &self.camera_bind_group, &[]);
            rpass.set_bind_group(1, &self.pbr.env_bind_group, &[]);
            rpass.set_bind_group(2, &self.pbr.material_bind_group, &[]);
            rpass.set_bind_group(3, &self.render_instance_bind_group, &[]);
            rpass.set_vertex_buffer(0, self.mega_buffers.global_vertex_buffer.slice(..));
            rpass.set_index_buffer(
                self.mega_buffers.global_index_buffer.slice(..),
                wgpu::IndexFormat::Uint32,
            );

            if self.ctx.supports_indirect_count {
                rpass.multi_draw_indexed_indirect_count(
                    &self.mega_buffers.indirect_draw_buffer,
                    0,
                    &self.mega_buffers.indirect_count_buffer,
                    0,
                    self.mega_buffers.instance_count,
                );
            } else {
                rpass.multi_draw_indexed_indirect(
                    &self.mega_buffers.indirect_draw_buffer,
                    0,
                    self.mega_buffers.instance_count,
                );
            }
        }

        // PASO E: Resolver timestamps en un slot libre y enviar a la GPU
        let readback_slot = self.profiler.resolve_to_slot(&mut encoder);
        self.ctx.queue.submit(std::iter::once(encoder.finish()));
        self.profiler.begin_async_readback(readback_slot);
        surface_texture.present();

        self.profiler.last_timings
    }
}
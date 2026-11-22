use anyhow::Result;
use engine_core::{Camera, CameraUniform, InstanceCullData};
use engine_render::{GpuContext, GpuVertex, SceneMegaBuffers};
use glam::{Mat4, Vec3};
use std::sync::Arc;
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    window::{Window, WindowId},
};

const MAX_INSTANCES: u32 = 10_000;
const WORKGROUP_SIZE: u32 = 64;

struct FramebufferAttachments {
    depth_view: wgpu::TextureView,
    id_pick_view: wgpu::TextureView,
}

impl FramebufferAttachments {
    /// Crea las texturas auxiliares de Profundidad (Reverse-Z) y Selección CAD/BIM (Object ID)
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
        }
    }
}

struct StudioEngine {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    ctx: GpuContext,
    mega_buffers: SceneMegaBuffers,
    attachments: FramebufferAttachments,

    camera: Camera,
    camera_buffer: wgpu::Buffer,

    // BindGroups precompilados (0 asignaciones por frame)
    camera_bind_group: wgpu::BindGroup,
    cull_bind_group: wgpu::BindGroup,
    empty_bind_group: wgpu::BindGroup,
    render_instance_bind_group: wgpu::BindGroup,

    // Pipelines inmutables
    cull_pipeline: wgpu::ComputePipeline,
    viewport_pipeline: wgpu::RenderPipeline,
    frame_index: u64,
}

impl StudioEngine {
    async fn init(window: Arc<Window>) -> Result<Self> {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            flags: wgpu::InstanceFlags::from_build_config(),
            ..Default::default()
        });

        let surface = instance.create_surface(window.clone())?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .expect("No se encontró una GPU compatible con WebGPU/Vulkan/DX12");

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
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&ctx.device, &surface_config);

        let attachments =
            FramebufferAttachments::new(&ctx.device, surface_config.width, surface_config.height);

        // 1. Crear MegaBuffers y subir geometría base (Cubo unitario de 24 vértices, 36 índices)
        let mut mega_buffers = SceneMegaBuffers::new(&ctx.device, 65_536, 131_072, MAX_INSTANCES as u64);
        let (cube_vertices, cube_indices) = Self::build_unit_cube();
        let (base_vertex, first_index, index_count) =
            mega_buffers.append_mesh(&ctx, &cube_vertices, &cube_indices);

        // 2. Poblar 10,000 instancias (100x100 bloques arquitectónicos) vía Zero-Copy
        let mut instances = Vec::with_capacity(MAX_INSTANCES as usize);
        let grid_side = 100;
        let spacing = 3.2_f32;
        let offset_center = (grid_side as f32 * spacing) * 0.5;

        for z in 0..grid_side {
            for x in 0..grid_side {
                let id = (z * grid_side + x) as u32;
                let pos = Vec3::new(
                    (x as f32) * spacing - offset_center,
                    ((x as f32 * 0.15).sin() * (z as f32 * 0.15).cos()) * 2.0,
                    (z as f32) * spacing - offset_center,
                );
                let scale = Vec3::new(1.0, 1.0 + ((id % 5) as f32) * 0.6, 1.0);
                let model = Mat4::from_scale_rotation_translation(scale, glam::Quat::IDENTITY, pos);

                instances.push(InstanceCullData {
                    model_matrix: model.to_cols_array_2d(),
                    local_aabb_min: [-0.5, -0.5, -0.5],
                    index_count,
                    local_aabb_max: [0.5, 0.5, 0.5],
                    first_index,
                    base_vertex,
                    material_id: id % 8,
                    entity_id: id + 1, // 0 reservado para el fondo vacío
                    flags: 1,
                });
            }
        }
        mega_buffers.instance_count = instances.len() as u32;
        ctx.upload_zero_copy(
            &mega_buffers.instance_buffer,
            0,
            bytemuck::cast_slice(&instances),
        );

        // 3. Configurar Cámara Reverse-Z inicial
        let camera = Camera {
            position: Vec3::new(0.0, 45.0, 110.0),
            target: Vec3::new(0.0, 0.0, 0.0),
            up: Vec3::Y,
            aspect: surface_config.width as f32 / surface_config.height as f32,
            fovy_radians: 45.0_f32.to_radians(),
            z_near: 0.1,
        };

        let camera_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("CameraUniformBuffer"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.upload_zero_copy(
            &camera_buffer,
            0,
            bytemuck::bytes_of(&camera.to_uniform()),
        );

        // 4. Jerarquía de BindGroupLayouts (Inmutables)
        // @group(0): Cámara compartida entre Compute y Render
        let camera_bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Group0_Camera_BGL"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE
                        | wgpu::ShaderStages::VERTEX
                        | wgpu::ShaderStages::FRAGMENT,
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

        // @group(1) en Compute: Buffers de Culling e Indirect Args
        let cull_bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Group1_ComputeCull_BGL"),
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

        // Placeholder vacío para @group(1) (Luces) y @group(2) (Materiales Bindless) en Modo Trabajo
        let empty_bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("EmptyPlaceholder_BGL"),
                entries: &[],
            });

        // @group(3) en Render: StorageBuffer de instancias (read_only = true obligatorio en VERTEX)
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

        // Instanciar BindGroups
        let camera_bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Group0_Camera_BG"),
            layout: &camera_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        let cull_bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Group1_ComputeCull_BG"),
            layout: &cull_bgl,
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

        let empty_bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("EmptyPlaceholder_BG"),
            layout: &empty_bgl,
            entries: &[],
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

        // 5. Compilar Compute Pipeline (Frustum Culling)
        let cull_shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Cull_Compute_Shader"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("../../../shaders/common/cull.wgsl").into(),
                ),
            });

        let cull_pipeline_layout =
            ctx.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("Cull_Pipeline_Layout"),
                    bind_group_layouts: &[&camera_bgl, &cull_bgl],
                    push_constant_ranges: &[],
                });

        let cull_pipeline =
            ctx.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("GPU_Driven_Cull_Pipeline"),
                    layout: Some(&cull_pipeline_layout),
                    module: &cull_shader,
                    entry_point: Some("cs_main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });

        // 6. Compilar Render Pipeline (Modo Trabajo con Reverse-Z + MRT Picking)
        let viewport_shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Viewport_WorkMode_Shader"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("../../../shaders/work_mode/viewport.wgsl").into(),
                ),
            });

        let viewport_pipeline_layout =
            ctx.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("Viewport_Pipeline_Layout"),
                    bind_group_layouts: &[
                        &camera_bgl,
                        &empty_bgl,
                        &empty_bgl,
                        &render_instance_bgl,
                    ],
                    push_constant_ranges: &[],
                });

        let vertex_buffer_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3, // position
                1 => Float32,   // uv_x
                2 => Float32x3, // normal
                3 => Float32,   // uv_y
            ],
        };

        let viewport_pipeline =
            ctx.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("WorkMode_ReverseZ_Pipeline"),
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
                            // @location(0): Color principal de ventana
                            Some(wgpu::ColorTargetState {
                                format: surface_config.format,
                                blend: Some(wgpu::BlendState::REPLACE),
                                write_mask: wgpu::ColorWrites::ALL,
                            }),
                            // @location(1): ID Buffer (R32Uint NO admite blending en WebGPU)
                            Some(wgpu::ColorTargetState {
                                format: wgpu::TextureFormat::R32Uint,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            }),
                        ],
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        strip_index_format: None,
                        front_face: wgpu::FrontFace::Ccw,
                        cull_mode: Some(wgpu::Face::Back),
                        unclipped_depth: false,
                        polygon_mode: wgpu::PolygonMode::Fill,
                        conservative: false,
                    },
                    // Configuración estricta Reverse-Z (Depth32Float + Greater)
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

        Ok(Self {
            window,
            surface,
            surface_config,
            ctx,
            mega_buffers,
            attachments,
            camera,
            camera_buffer,
            camera_bind_group,
            cull_bind_group,
            empty_bind_group,
            render_instance_bind_group,
            cull_pipeline,
            viewport_pipeline,
            frame_index: 0,
        })
    }

    fn resize(&mut self, new_size: PhysicalSize<u32>) {
        if new_size.width > 0 && new_size.height > 0 {
            self.surface_config.width = new_size.width;
            self.surface_config.height = new_size.height;
            self.surface.configure(&self.ctx.device, &self.surface_config);
            self.attachments = FramebufferAttachments::new(
                &self.ctx.device,
                new_size.width,
                new_size.height,
            );
            self.camera.aspect = new_size.width as f32 / new_size.height as f32;
        }
    }

    fn render_frame(&mut self) {
        // Rotación orbital suave de la cámara para comprobar el Frustum Culling en vivo
        self.frame_index += 1;
        let angle = (self.frame_index as f32) * 0.005;
        let radius = 120.0_f32;
        self.camera.position = Vec3::new(angle.cos() * radius, 45.0, angle.sin() * radius);

        let cam_uniform = self.camera.to_uniform();
        self.ctx.upload_zero_copy(
            &self.camera_buffer,
            0,
            bytemuck::bytes_of(&cam_uniform),
        );

        let surface_texture = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Outdated | wgpu::SurfaceError::Lost) => {
                self.surface.configure(&self.ctx.device, &self.surface_config);
                return;
            }
            Err(e) => {
                log::error!("Error al adquirir textura de presentación: {:?}", e);
                return;
            }
        };

        let surface_view = surface_texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder =
            self.ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Main_GPU_Driven_Encoder"),
                });

        // PASO 1: Limpiar a 0 el contador atómico de dibujos indirectos en VRAM
        self.mega_buffers.reset_draw_count(&mut encoder);

        // PASO 2: Compute Pass — Frustum Culling paralelo en GPU
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Frustum_Culling_ComputePass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.cull_pipeline);
            cpass.set_bind_group(0, &self.camera_bind_group, &[]);
            cpass.set_bind_group(1, &self.cull_bind_group, &[]);

            let workgroups = (self.mega_buffers.instance_count + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
            cpass.dispatch_workgroups(workgroups, 1, 1);
        }

        // PASO 3: Render Pass — Reverse-Z + Multi-Draw Indirect Count
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("WorkMode_Viewport_RenderPass"),
                color_attachments: &[
                    // @location(0): Color de fondo técnico oscuro
                    Some(wgpu::RenderPassColorAttachment {
                        view: &surface_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.08,
                                g: 0.09,
                                b: 0.11,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    // @location(1): ID Buffer limpio en 0 (ninguna entidad seleccionada)
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.attachments.id_pick_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                // Reverse-Z: El plano lejano infinito es 0.0
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.attachments.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            rpass.set_pipeline(&self.viewport_pipeline);
            rpass.set_bind_group(0, &self.camera_bind_group, &[]);
            rpass.set_bind_group(1, &self.empty_bind_group, &[]);
            rpass.set_bind_group(2, &self.empty_bind_group, &[]);
            rpass.set_bind_group(3, &self.render_instance_bind_group, &[]);

            // Único enlace de MegaBuffers para toda la escena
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

        self.ctx.queue.submit(std::iter::once(encoder.finish()));
        surface_texture.present();
    }

    fn build_unit_cube() -> (Vec<GpuVertex>, Vec<u32>) {
        let v = |pos: [f32; 3], norm: [f32; 3], uv: [f32; 2]| GpuVertex {
            position: pos,
            uv_x: uv[0],
            normal: norm,
            uv_y: uv[1],
        };

        let vertices = vec![
            // +Z (Frente)
            v([-0.5, -0.5,  0.5], [ 0.0,  0.0,  1.0], [0.0, 1.0]),
            v([ 0.5, -0.5,  0.5], [ 0.0,  0.0,  1.0], [1.0, 1.0]),
            v([ 0.5,  0.5,  0.5], [ 0.0,  0.0,  1.0], [1.0, 0.0]),
            v([-0.5,  0.5,  0.5], [ 0.0,  0.0,  1.0], [0.0, 0.0]),
            // -Z (Atrás)
            v([ 0.5, -0.5, -0.5], [ 0.0,  0.0, -1.0], [0.0, 1.0]),
            v([-0.5, -0.5, -0.5], [ 0.0,  0.0, -1.0], [1.0, 1.0]),
            v([-0.5,  0.5, -0.5], [ 0.0,  0.0, -1.0], [1.0, 0.0]),
            v([ 0.5,  0.5, -0.5], [ 0.0,  0.0, -1.0], [0.0, 0.0]),
            // +X (Derecha)
            v([ 0.5, -0.5,  0.5], [ 1.0,  0.0,  0.0], [0.0, 1.0]),
            v([ 0.5, -0.5, -0.5], [ 1.0,  0.0,  0.0], [1.0, 1.0]),
            v([ 0.5,  0.5, -0.5], [ 1.0,  0.0,  0.0], [1.0, 0.0]),
            v([ 0.5,  0.5,  0.5], [ 1.0,  0.0,  0.0], [0.0, 0.0]),
            // -X (Izquierda)
            v([-0.5, -0.5, -0.5], [-1.0,  0.0,  0.0], [0.0, 1.0]),
            v([-0.5, -0.5,  0.5], [-1.0,  0.0,  0.0], [1.0, 1.0]),
            v([-0.5,  0.5,  0.5], [-1.0,  0.0,  0.0], [1.0, 0.0]),
            v([-0.5,  0.5, -0.5], [-1.0,  0.0,  0.0], [0.0, 0.0]),
            // +Y (Arriba)
            v([-0.5,  0.5,  0.5], [ 0.0,  1.0,  0.0], [0.0, 1.0]),
            v([ 0.5,  0.5,  0.5], [ 0.0,  1.0,  0.0], [1.0, 1.0]),
            v([ 0.5,  0.5, -0.5], [ 0.0,  1.0,  0.0], [1.0, 0.0]),
            v([-0.5,  0.5, -0.5], [ 0.0,  1.0,  0.0], [0.0, 0.0]),
            // -Y (Abajo)
            v([-0.5, -0.5, -0.5], [ 0.0, -1.0,  0.0], [0.0, 1.0]),
            v([ 0.5, -0.5, -0.5], [ 0.0, -1.0,  0.0], [1.0, 1.0]),
            v([ 0.5, -0.5,  0.5], [ 0.0, -1.0,  0.0], [1.0, 0.0]),
            v([-0.5, -0.5,  0.5], [ 0.0, -1.0,  0.0], [0.0, 0.0]),
        ];

        let mut indices = Vec::with_capacity(36);
        for face in 0..6 {
            let base = face * 4;
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }

        (vertices, indices)
    }
}

#[derive(Default)]
struct StudioApp {
    engine: Option<StudioEngine>,
}

impl ApplicationHandler for StudioApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.engine.is_none() {
            let attrs = Window::default_attributes()
                .with_title("Aether Engine — GPU-Driven Viewport (10,000 Instances | Reverse-Z)")
                .with_inner_size(PhysicalSize::new(1600, 900));

            let window = Arc::new(
                event_loop
                    .create_window(attrs)
                    .expect("Fallo al crear la ventana del sistema"),
            );

            let engine = pollster::block_on(StudioEngine::init(window))
                .expect("Fallo al inicializar el núcleo gráfico GPU-Driven");
            self.engine = Some(engine);
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(engine) = self.engine.as_mut() else {
            return;
        };

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => engine.resize(new_size),
            WindowEvent::RedrawRequested => {
                engine.render_frame();
                engine.window.request_redraw();
            }
            _ => {}
        }
    }
}

fn main() -> Result<()> {
    env_logger::init();
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = StudioApp::default();
    event_loop.run_app(&mut app)?;
    Ok(())
}
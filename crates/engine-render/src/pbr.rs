use crate::GpuContext;
use bytemuck::{Pod, Zeroable};
use wgpu::{BindGroup, BindGroupLayout, Buffer, Device, Sampler};

/// @group(1) @binding(0): Parámetros de Sol, Cielo IBL y Exposición (80 bytes exactos)
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct EnvironmentUniform {
    pub sun_dir: [f32; 3],       // Offset 0  (12B) - Vector hacia el sol (normalizado)
    pub sun_intensity: f32,      // Offset 12 (4B)  -> 16B
    pub sun_color: [f32; 3],     // Offset 16 (12B)
    pub exposure: f32,           // Offset 28 (4B)  -> 32B
    pub sky_zenith: [f32; 3],    // Offset 32 (12B) - Color del cenit del cielo
    pub ambient_intensity: f32,  // Offset 44 (4B)  -> 48B
    pub sky_horizon: [f32; 3],   // Offset 48 (12B) - Color del horizonte
    pub _pad0: f32,              // Offset 60 (4B)  -> 64B
    pub ground_color: [f32; 3],  // Offset 64 (12B) - Rebote difuso del suelo
    pub _pad1: f32,              // Offset 76 (4B)  -> 80B
}

const _: () = assert!(std::mem::size_of::<EnvironmentUniform>() == 80);

impl Default for EnvironmentUniform {
    fn default() -> Self {
        Self {
            sun_dir: [0.45, 0.78, 0.43],
            sun_intensity: 4.5,
            sun_color: [1.0, 0.96, 0.88],
            exposure: 1.0,
            sky_zenith: [0.16, 0.36, 0.72],
            ambient_intensity: 1.0,
            sky_horizon: [0.68, 0.78, 0.88],
            _pad0: 0.0,
            ground_color: [0.18, 0.16, 0.14],
            _pad1: 0.0,
        }
    }
}

/// @group(2) @binding(0): Descriptor de Material PBR alineado a 48 bytes (3 bloques de 16B)
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct MaterialDescriptor {
    pub base_color_factor: [f32; 4], // Offset 0  (16B)
    pub emissive_factor: [f32; 3],   // Offset 16 (12B)
    pub metallic_factor: f32,        // Offset 28 (4B)  -> 32B
    pub roughness_factor: f32,       // Offset 32 (4B)
    pub albedo_tex_id: i32,          // Offset 36 (4B)  (-1 = sin textura, usa base_color)
    pub normal_tex_id: i32,          // Offset 40 (4B)
    pub arm_tex_id: i32,             // Offset 44 (4B)  -> 48B
}

const _: () = assert!(std::mem::size_of::<MaterialDescriptor>() == 48);

pub struct PbrResources {
    pub env_buffer: Buffer,
    pub material_buffer: Buffer,
    pub linear_sampler: Sampler,
    pub env_bgl: BindGroupLayout,
    pub env_bind_group: BindGroup,
    pub material_bgl: BindGroupLayout,
    pub material_bind_group: BindGroup,
}

impl PbrResources {
    pub fn new(ctx: &GpuContext, csm: &crate::csm::CsmShadowSystem) -> Self {
        let device = &ctx.device;

        let env_default = EnvironmentUniform::default();
        let env_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("PBR_EnvironmentUniformBuffer"),
            size: std::mem::size_of::<EnvironmentUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.upload_zero_copy(&env_buffer, 0, bytemuck::bytes_of(&env_default));

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("PBR_LinearAnisoSampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let materials = Self::default_architectural_palette();
        let material_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("PBR_MaterialsStorageBuffer"),
            size: (materials.len() * std::mem::size_of::<MaterialDescriptor>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ctx.upload_zero_copy(&material_buffer, 0, bytemuck::cast_slice(&materials));

        // @group(1): Entorno + Sampler + CSM (bindings 0..=4)
        let env_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Group1_Environment_CSM_BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(
                            std::mem::size_of::<EnvironmentUniform>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(
                            std::mem::size_of::<crate::csm::CsmUniform>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let material_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Group2_Materials_BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let env_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Group1_Environment_CSM_BG"),
            layout: &env_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: env_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: csm.uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&csm.shadow_array_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&csm.shadow_sampler),
                },
            ],
        });

        let material_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Group2_Materials_BG"),
            layout: &material_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: material_buffer.as_entire_binding(),
            }],
        });

        Self {
            env_buffer,
            material_buffer,
            linear_sampler,
            env_bgl,
            env_bind_group,
            material_bgl,
            material_bind_group,
        }
    }

    /// 8 materiales físicos reales (indexados por instance.material_id % 8)
    pub fn default_architectural_palette() -> [MaterialDescriptor; 8] {
        let mat = |color: [f32; 3], metallic: f32, roughness: f32| MaterialDescriptor {
            base_color_factor: [color[0], color[1], color[2], 1.0],
            emissive_factor: [0.0, 0.0, 0.0],
            metallic_factor: metallic,
            roughness_factor: roughness,
            albedo_tex_id: -1,
            normal_tex_id: -1,
            arm_tex_id: -1,
        };

        [
            mat([0.62, 0.61, 0.59], 0.0, 0.85), // 0: Concreto visto
            mat([0.88, 0.89, 0.91], 1.0, 0.22), // 1: Aluminio cepillado
            mat([0.92, 0.91, 0.89], 0.0, 0.72), // 2: Estuco blanco mate
            mat([0.78, 0.45, 0.30], 1.0, 0.28), // 3: Cobre arquitectónico
            mat([0.38, 0.26, 0.17], 0.0, 0.58), // 4: Madera roble satinada
            mat([0.14, 0.15, 0.17], 0.0, 0.35), // 5: Piedra pizarra pulida
            mat([0.10, 0.12, 0.14], 0.9, 0.15), // 6: Acero oscuro / perfilería
            mat([0.85, 0.83, 0.78], 0.0, 0.18), // 7: Cerámica brillante
        ]
    }
}
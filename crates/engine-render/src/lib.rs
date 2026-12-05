pub mod budget;
pub mod csm;
pub mod edge_pass;
pub mod gltf_loader;
pub mod pbr;
pub mod preview;
pub mod profiler;
pub mod renderer;

use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use engine_core::{DrawIndexedIndirectArgs, InstanceCullData};
use std::num::NonZeroU64;
use wgpu::{Adapter, Buffer, CommandEncoder, Device, Queue};

/// Vértice compactado a 32 bytes (múltiplo exacto de 16 bytes)
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuVertex {
    pub position: [f32; 3], // 12 bytes
    pub uv_x: f32,          // 4 bytes
    pub normal: [f32; 3],   // 12 bytes
    pub uv_y: f32,          // 4 bytes
}

const _: () = assert!(std::mem::size_of::<GpuVertex>() == 32);

pub struct GpuContext {
    pub device: Device,
    pub queue: Queue,
    pub supports_indirect_count: bool,
    pub supports_bindless: bool,
    pub supports_timestamp_query: bool,
    pub supports_depth_clip_control: bool,
}

impl GpuContext {
    pub async fn new(adapter: &Adapter) -> Result<Self> {
        let supported = adapter.features();

        let desired_features = wgpu::Features::MULTI_DRAW_INDIRECT
            | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
            | wgpu::Features::INDIRECT_FIRST_INSTANCE
            | wgpu::Features::TEXTURE_BINDING_ARRAY
            | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING
            | wgpu::Features::TIMESTAMP_QUERY
            | wgpu::Features::DEPTH_CLIP_CONTROL;

        let required_features = supported & desired_features;

        let limits = adapter.limits();
        let required_limits = wgpu::Limits {
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size.min(512 << 20),
            max_buffer_size: limits.max_buffer_size.min(512 << 20),
            ..Default::default()
        };

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("blendfx GPU-Driven Core Device"),
                    required_features,
                    required_limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await?;

        Ok(Self {
            supports_indirect_count: required_features
                .contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT),
            supports_bindless: required_features.contains(
                wgpu::Features::TEXTURE_BINDING_ARRAY
                    | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
            ),
            supports_timestamp_query: required_features.contains(wgpu::Features::TIMESTAMP_QUERY),
            supports_depth_clip_control: required_features
                .contains(wgpu::Features::DEPTH_CLIP_CONTROL),
            device,
            queue,
        })
    }

    /// Escritura Zero-Copy validada a múltiplos de COPY_BUFFER_ALIGNMENT (4 bytes)
    pub fn upload_zero_copy(&self, target_buffer: &Buffer, offset: u64, raw_bytes: &[u8]) {
        assert_eq!(
            offset % wgpu::COPY_BUFFER_ALIGNMENT,
            0,
            "El offset de escritura en VRAM debe estar alineado a 4 bytes"
        );
        assert_eq!(
            (raw_bytes.len() as u64) % wgpu::COPY_BUFFER_ALIGNMENT,
            0,
            "El tamaño del bloque debe ser múltiplo de 4 bytes"
        );

        let Some(byte_size) = NonZeroU64::new(raw_bytes.len() as u64) else {
            return;
        };

        if let Some(mut mapped_view) =
            self.queue
                .write_buffer_with(target_buffer, offset, byte_size)
        {
            mapped_view.copy_from_slice(raw_bytes);
        }
    }
}

/// MegaBuffers globales con cursores de sub-asignación determinista
pub struct SceneMegaBuffers {
    pub global_vertex_buffer: Buffer,
    pub global_index_buffer: Buffer,
    pub instance_buffer: Buffer,
    pub indirect_draw_buffer: Buffer,
    pub indirect_count_buffer: Buffer,
    pub vertex_cursor: u32,
    pub index_cursor: u32,
    pub instance_count: u32,
}

impl SceneMegaBuffers {
    pub fn try_new(
        device: &Device,
        max_vertices: u64,
        max_indices: u64,
        max_instances: u64,
        available_bytes: u64,
    ) -> Result<Self> {
        ensure!(
            max_vertices <= i32::MAX as u64
                && max_indices <= u32::MAX as u64
                && max_instances <= u32::MAX as u64,
            "La escena supera el rango de los comandos indirectos"
        );
        let limits = device.limits();
        let mut budget = budget::VramBudgeter::new(available_bytes);
        let storage_limit =
            u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        // Completar la reserva del conjunto antes de la primera asignación del driver.
        let vertex_bytes = budget.reserve(
            max_vertices,
            size_of::<GpuVertex>() as u64,
            limits.max_buffer_size,
        )?;
        let index_bytes =
            budget.reserve(max_indices, size_of::<u32>() as u64, limits.max_buffer_size)?;
        let instance_bytes = budget.reserve(
            max_instances,
            size_of::<InstanceCullData>() as u64,
            storage_limit,
        )?;
        let draw_bytes = budget.reserve(
            max_instances,
            size_of::<DrawIndexedIndirectArgs>() as u64,
            storage_limit,
        )?;
        let count_bytes = budget.reserve(1, size_of::<u32>() as u64, storage_limit)?;
        let global_vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GlobalVertexBuffer"),
            size: vertex_bytes,
            usage: wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let global_index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GlobalIndexBuffer"),
            size: index_bytes,
            usage: wgpu::BufferUsages::INDEX
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GlobalInstanceBuffer"),
            size: instance_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let indirect_draw_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("IndirectDrawArgsBuffer"),
            size: draw_bytes,
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let indirect_count_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("IndirectDrawCountBuffer"),
            size: count_bytes,
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            global_vertex_buffer,
            global_index_buffer,
            instance_buffer,
            indirect_draw_buffer,
            indirect_count_buffer,
            vertex_cursor: 0,
            index_cursor: 0,
            instance_count: 0,
        })
    }

    /// Inserta una malla en el MegaBuffer y devuelve (base_vertex, first_index, index_count)
    pub fn append_mesh(
        &mut self,
        ctx: &GpuContext,
        vertices: &[GpuVertex],
        indices: &[u32],
    ) -> (i32, u32, u32) {
        let base_vertex = self.vertex_cursor as i32;
        let first_index = self.index_cursor;
        let index_count = indices.len() as u32;

        let v_offset = (self.vertex_cursor as u64) * (std::mem::size_of::<GpuVertex>() as u64);
        let i_offset = (self.index_cursor as u64) * (std::mem::size_of::<u32>() as u64);

        ctx.upload_zero_copy(
            &self.global_vertex_buffer,
            v_offset,
            bytemuck::cast_slice(vertices),
        );
        ctx.upload_zero_copy(
            &self.global_index_buffer,
            i_offset,
            bytemuck::cast_slice(indices),
        );

        self.vertex_cursor += vertices.len() as u32;
        self.index_cursor += index_count;

        (base_vertex, first_index, index_count)
    }

    /// OBLIGATORIO al inicio de cada frame antes de ejecutar el Compute Shader de Culling
    pub fn reset_draw_count(&self, encoder: &mut CommandEncoder) {
        encoder.clear_buffer(&self.indirect_count_buffer, 0, None);
    }
}

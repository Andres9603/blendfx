use engine_render::{GpuContext, GpuVertex, SceneMegaBuffers};
use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::num::NonZeroU64;

/// Empaqueta y sube vértices e índices desde NumPy directo al staging buffer PCIe de wgpu
/// Cero asignaciones en el heap de Rust (0 Vec<u8> creados).
pub fn upload_blender_mesh_zero_copy<'py>(
    py: Python<'py>,
    ctx: &GpuContext,
    mega_buffers: &mut SceneMegaBuffers,
    positions: PyReadonlyArray1<'py, f32>,
    normals: PyReadonlyArray1<'py, f32>,
    uvs: PyReadonlyArray1<'py, f32>,
    indices: PyReadonlyArray1<'py, u32>,
) -> PyResult<(i32, u32, u32)> {
    // 1. Validar memoria C-contigua antes de soltar el GIL de Python
    let pos_slice = positions
        .as_slice()
        .map_err(|_| PyValueError::new_err("El array de posiciones no es C-contiguo"))?;
    let norm_slice = normals
        .as_slice()
        .map_err(|_| PyValueError::new_err("El array de normales no es C-contiguo"))?;
    let uv_slice = uvs
        .as_slice()
        .map_err(|_| PyValueError::new_err("El array de UVs no es C-contiguo"))?;
    let idx_slice = indices
        .as_slice()
        .map_err(|_| PyValueError::new_err("El array de índices no es C-contiguo"))?;

    let vertex_count = pos_slice.len() / 3;
    if norm_slice.len() != vertex_count * 3 || uv_slice.len() != vertex_count * 2 {
        return Err(PyValueError::new_err(
            "Dimensiones inconsistentes entre posiciones (3), normales (3) y UVs (2)",
        ));
    }

    // 2. Liberar el GIL para no congelar la interfaz de Blender/IngeTrazo
    let result = py.allow_threads(|| {
        let base_vertex = mega_buffers.vertex_cursor as i32;
        let first_index = mega_buffers.index_cursor;
        let index_count = idx_slice.len() as u32;

        let v_byte_size = (vertex_count * std::mem::size_of::<GpuVertex>()) as u64;
        let v_offset = (mega_buffers.vertex_cursor as u64) * (std::mem::size_of::<GpuVertex>() as u64);

        // Escritura directa sobre la memoria mapeada del driver sin buffer intermedio en RAM
        if let Some(non_zero_v) = NonZeroU64::new(v_byte_size) {
            if let Some(mut mapped_view) = ctx.queue.write_buffer_with(
                &mega_buffers.global_vertex_buffer,
                v_offset,
                non_zero_v,
            ) {
                let dst_vertices: &mut [GpuVertex] = bytemuck::cast_slice_mut(&mut *mapped_view);
                for i in 0..vertex_count {
                    let p_idx = i * 3;
                    let u_idx = i * 2;
                    dst_vertices[i] = GpuVertex {
                        position: [pos_slice[p_idx], pos_slice[p_idx + 1], pos_slice[p_idx + 2]],
                        uv_x: uv_slice[u_idx],
                        normal: [norm_slice[p_idx], norm_slice[p_idx + 1], norm_slice[p_idx + 2]],
                        uv_y: uv_slice[u_idx + 1],
                    };
                }
            }
        }

        // Subida directa de índices (copia binaria pura)
        let i_offset = (mega_buffers.index_cursor as u64) * (std::mem::size_of::<u32>() as u64);
        ctx.upload_zero_copy(
            &mega_buffers.global_index_buffer,
            i_offset,
            bytemuck::cast_slice(idx_slice),
        );

        mega_buffers.vertex_cursor += vertex_count as u32;
        mega_buffers.index_cursor += index_count;

        (base_vertex, first_index, index_count)
    });

    Ok(result)
}
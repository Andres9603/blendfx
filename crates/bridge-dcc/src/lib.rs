use engine_render::{GpuContext, GpuVertex, SceneMegaBuffers};
use numpy::PyReadonlyArray1;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::num::NonZeroU64;

/// Mantiene el GIL mientras lee memoria prestada de NumPy. Los workers reciben datos propios.
pub fn upload_blender_mesh_zero_copy<'py>(
    _py: Python<'py>,
    ctx: &GpuContext,
    mega_buffers: &mut SceneMegaBuffers,
    positions: PyReadonlyArray1<'py, f32>,
    normals: PyReadonlyArray1<'py, f32>,
    uvs: PyReadonlyArray1<'py, f32>,
    indices: PyReadonlyArray1<'py, u32>,
) -> PyResult<(i32, u32, u32)> {
    let positions = positions.as_slice()?;
    let normals = normals.as_slice()?;
    let uvs = uvs.as_slice()?;
    let indices = indices.as_slice()?;
    let vertex_count = positions.len() / 3;
    if positions.len() % 3 != 0 || normals.len() != positions.len() || uvs.len() != vertex_count * 2
    {
        return Err(PyValueError::new_err(
            "Dimensiones incompatibles de posiciones, normales o UV",
        ));
    }
    if indices.iter().any(|&i| i as usize >= vertex_count) {
        return Err(PyValueError::new_err("Índice de vértice fuera de la malla"));
    }

    let base = mega_buffers.vertex_cursor;
    let first = mega_buffers.index_cursor;
    let next = |start: u32, count: usize| {
        u32::try_from(count)
            .ok()
            .and_then(|n| start.checked_add(n))
            .ok_or_else(|| PyValueError::new_err("Desbordamiento del cursor de malla"))
    };
    let end_vertex = next(base, vertex_count)?;
    let end_index = next(first, indices.len())?;
    let stride = size_of::<GpuVertex>() as u64;
    if end_vertex > i32::MAX as u32
        || u64::from(end_vertex) * stride > mega_buffers.global_vertex_buffer.size()
        || u64::from(end_index) * 4 > mega_buffers.global_index_buffer.size()
    {
        return Err(PyValueError::new_err(
            "La malla excede la capacidad de los buffers",
        ));
    }
    let mut vertices = staging(
        ctx,
        &mega_buffers.global_vertex_buffer,
        u64::from(base) * stride,
        vertex_count as u64 * stride,
    )?;
    let mut faces = staging(
        ctx,
        &mega_buffers.global_index_buffer,
        u64::from(first) * 4,
        indices.len() as u64 * 4,
    )?;
    if let Some(dst) = &mut vertices {
        for (i, out) in dst.chunks_exact_mut(stride as usize).enumerate() {
            let p = 3 * i;
            let uv = 2 * i;
            out.copy_from_slice(bytemuck::bytes_of(&GpuVertex {
                position: [positions[p], positions[p + 1], positions[p + 2]],
                uv_x: uvs[uv],
                normal: [normals[p], normals[p + 1], normals[p + 2]],
                uv_y: uvs[uv + 1],
            }));
        }
    }
    if let Some(dst) = &mut faces {
        dst.copy_from_slice(bytemuck::cast_slice(indices));
    }
    mega_buffers.vertex_cursor = end_vertex;
    mega_buffers.index_cursor = end_index;
    Ok((base as i32, first, end_index - first))
}

fn staging<'a>(
    ctx: &'a GpuContext,
    buffer: &'a wgpu::Buffer,
    offset: u64,
    size: u64,
) -> PyResult<Option<wgpu::QueueWriteBufferView<'a>>> {
    NonZeroU64::new(size)
        .map(|size| {
            ctx.queue
                .write_buffer_with(buffer, offset, size)
                .ok_or_else(|| PyRuntimeError::new_err("No se pudo reservar staging para la malla"))
        })
        .transpose()
}

mod preview;

#[pymodule]
fn blendfx_bridge(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("MAX_MESH_POINTS", engine_render::preview::MAX_MESH_POINTS)?;
    module.add_class::<preview::PreviewEngine>()?;
    module.add_class::<preview::AnimationInput>()?;
    module.add_class::<preview::PreviewJob>()
}

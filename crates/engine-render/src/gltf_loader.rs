use crate::{GpuContext, GpuVertex, SceneMegaBuffers};
use anyhow::{Context, Result};
use engine_core::InstanceCullData;
use glam::{Mat4, Vec3};
use std::path::Path;

/// Información en VRAM de una sub-malla ya cargada en los MegaBuffers
struct UploadedPrimitive {
    base_vertex: i32,
    first_index: u32,
    index_count: u32,
    local_aabb_min: [f32; 3],
    local_aabb_max: [f32; 3],
    material_id: u32,
}

/// Carga un archivo .glb/.gltf, sube sus mallas a SceneMegaBuffers y devuelve las instancias
pub fn load_glb_into_megabuffers<P: AsRef<Path>>(
    path: P,
    ctx: &GpuContext,
    mega_buffers: &mut SceneMegaBuffers,
    next_entity_id: &mut u32,
) -> Result<Vec<InstanceCullData>> {
    let (document, buffers, _images) =
        gltf::import(&path).with_context(|| format!("Error al abrir {:?}", path.as_ref()))?;

    // 1. Subir cada primitiva única una sola vez a VRAM (instanciado automático si se repite en nodos)
    let mut uploaded_meshes: Vec<Vec<UploadedPrimitive>> = Vec::with_capacity(document.meshes().len());

    for mesh in document.meshes() {
        let mut prims = Vec::new();
        for primitive in mesh.primitives() {
            let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));

            let Some(pos_iter) = reader.read_positions() else {
                continue;
            };
            let positions: Vec<[f32; 3]> = pos_iter.collect();
            if positions.is_empty() {
                continue;
            }

            let normals: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|iter| iter.collect())
                .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);

            let uvs: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|tc| tc.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);

            let indices: Vec<u32> = reader
                .read_indices()
                .map(|idx| idx.into_u32().collect())
                .unwrap_or_else(|| (0..positions.len() as u32).collect());

            // Empaquetar vértices a 32 bytes y calcular AABB local en una sola pasada
            let mut min_v = Vec3::splat(f32::INFINITY);
            let mut max_v = Vec3::splat(f32::NEG_INFINITY);
            let mut gpu_vertices = Vec::with_capacity(positions.len());

            for i in 0..positions.len() {
                let p = positions[i];
                let n = normals[i];
                let uv = uvs[i];
                let pv = Vec3::from_array(p);
                min_v = min_v.min(pv);
                max_v = max_v.max(pv);

                gpu_vertices.push(GpuVertex {
                    position: p,
                    uv_x: uv[0],
                    normal: n,
                    uv_y: uv[1],
                });
            }

            let (base_vertex, first_index, index_count) =
                mega_buffers.append_mesh(ctx, &gpu_vertices, &indices);

            let mat_id = primitive.material().index().unwrap_or(0) as u32 % 8;

            prims.push(UploadedPrimitive {
                base_vertex,
                first_index,
                index_count,
                local_aabb_min: min_v.to_array(),
                local_aabb_max: max_v.to_array(),
                material_id: mat_id,
            });
        }
        uploaded_meshes.push(prims);
    }

    // 2. Recorrer la jerarquía de escenas y generar InstanceCullData con matrices globales
    let mut instances = Vec::new();
    for scene in document.scenes() {
        for node in scene.nodes() {
            traverse_node(
                &node,
                Mat4::IDENTITY,
                &uploaded_meshes,
                &mut instances,
                next_entity_id,
            );
        }
    }

    Ok(instances)
}

fn traverse_node(
    node: &gltf::Node,
    parent_transform: Mat4,
    uploaded_meshes: &[Vec<UploadedPrimitive>],
    out_instances: &mut Vec<InstanceCullData>,
    next_entity_id: &mut u32,
) {
    let local_mat = Mat4::from_cols_array_2d(&node.transform().matrix());
    let world_mat = parent_transform * local_mat;

    if let Some(mesh) = node.mesh() {
        let entity_id = *next_entity_id;
        *next_entity_id += 1;

        for prim in &uploaded_meshes[mesh.index()] {
            out_instances.push(InstanceCullData {
                model_matrix: world_mat.to_cols_array_2d(),
                local_aabb_min: prim.local_aabb_min,
                index_count: prim.index_count,
                local_aabb_max: prim.local_aabb_max,
                first_index: prim.first_index,
                base_vertex: prim.base_vertex,
                material_id: prim.material_id,
                entity_id,
                flags: 1,
            });
        }
    }

    for child in node.children() {
        traverse_node(&child, world_mat, uploaded_meshes, out_instances, next_entity_id);
    }
}
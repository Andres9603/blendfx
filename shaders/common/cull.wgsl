struct CameraUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    camera_pos: vec3<f32>,
    z_near: f32,
};

struct InstanceCullData {
    model_matrix: mat4x4<f32>,
    local_aabb_min: vec3<f32>,
    index_count: u32,
    local_aabb_max: vec3<f32>,
    first_index: u32,
    base_vertex: i32,
    material_id: u32,
    entity_id: u32,
    flags: u32,
};

struct DrawIndexedIndirectArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

// @group(0) idéntico en Compute y Render para no re-vincular la cámara
@group(0) @binding(0) var<uniform> camera: CameraUniform;

// @group(1) exclusivo para los buffers de trabajo del Compute Culling
@group(1) @binding(0) var<storage, read> instances: array<InstanceCullData>;
@group(1) @binding(1) var<storage, read_write> draw_commands: array<DrawIndexedIndirectArgs>;
@group(1) @binding(2) var<storage, read_write> draw_count: atomic<u32>;

// Transforma el AABB local a espacio mundo (Algoritmo de Arvo) y evalúa contra los 6 planos
fn is_transformed_aabb_visible(model: mat4x4<f32>, local_min: vec3<f32>, local_max: vec3<f32>) -> bool {
    let center_local = (local_min + local_max) * 0.5;
    let extents_local = (local_max - local_min) * 0.5;

    let world_center = (model * vec4<f32>(center_local, 1.0)).xyz;

    // Columnas absolutas de la submatriz 3x3 de rotación/escala para proyectar los semiejes
    let abs_col0 = abs(model[0].xyz);
    let abs_col1 = abs(model[1].xyz);
    let abs_col2 = abs(model[2].xyz);
    let world_extents = abs_col0 * extents_local.x + abs_col1 * extents_local.y + abs_col2 * extents_local.z;

    let world_min = world_center - world_extents;
    let world_max = world_center + world_extents;

    for (var i = 0u; i < 6u; i = i + 1u) {
        let plane = camera.frustum_planes[i];
        let p_vertex = vec3<f32>(
            select(world_min.x, world_max.x, plane.x >= 0.0),
            select(world_min.y, world_max.y, plane.y >= 0.0),
            select(world_min.z, world_max.z, plane.z >= 0.0)
        );
        if (dot(plane.xyz, p_vertex) + plane.w < 0.0) {
            return false;
        }
    }
    return true;
}

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let instance_idx = global_id.x;
    if (instance_idx >= arrayLength(&instances)) {
        return;
    }

    let inst = instances[instance_idx];
    if (inst.index_count == 0u) {
        return;
    }

    if (is_transformed_aabb_visible(inst.model_matrix, inst.local_aabb_min, inst.local_aabb_max)) {
        let cmd_idx = atomicAdd(&draw_count, 1u);
        draw_commands[cmd_idx] = DrawIndexedIndirectArgs(
            inst.index_count,
            1u,
            inst.first_index,
            inst.base_vertex,
            instance_idx
        );
    }
}
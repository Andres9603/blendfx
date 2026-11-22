struct CullFrustumUniform {
    frustum_planes: array<vec4<f32>, 6>,
    instance_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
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

@group(0) @binding(0) var<uniform> frustum: CullFrustumUniform;
@group(1) @binding(0) var<storage, read> instances: array<InstanceCullData>;
@group(1) @binding(1) var<storage, read_write> draw_commands: array<DrawIndexedIndirectArgs>;
@group(1) @binding(2) var<storage, read_write> draw_count: atomic<u32>;

// Memoria compartida SRAM para reducir contención atómica global en 64x
var<workgroup> wg_visible_count: atomic<u32>;
var<workgroup> wg_global_base: u32;

fn is_transformed_aabb_visible(model: mat4x4<f32>, local_min: vec3<f32>, local_max: vec3<f32>) -> bool {
    let center_local = (local_min + local_max) * 0.5;
    let extents_local = (local_max - local_min) * 0.5;
    let world_center = (model * vec4<f32>(center_local, 1.0)).xyz;

    let abs_col0 = abs(model[0].xyz);
    let abs_col1 = abs(model[1].xyz);
    let abs_col2 = abs(model[2].xyz);
    let world_extents = abs_col0 * extents_local.x + abs_col1 * extents_local.y + abs_col2 * extents_local.z;

    let world_min = world_center - world_extents;
    let world_max = world_center + world_extents;

    for (var i = 0u; i < 6u; i = i + 1u) {
        let plane = frustum.frustum_planes[i];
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
fn cs_main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32
) {
    // Fase 1: Reiniciar acumulador SRAM del grupo
    if (local_idx == 0u) {
        atomicStore(&wg_visible_count, 0u);
    }
    workgroupBarrier();

    // Fase 2: Evaluar visibilidad y reservar índice local en SRAM
    let instance_idx = global_id.x;
    var visible = false;
    var inst: InstanceCullData;
    var local_slot = 0u;

    if (instance_idx < frustum.instance_count) {
        inst = instances[instance_idx];
        if (inst.index_count > 0u && is_transformed_aabb_visible(inst.model_matrix, inst.local_aabb_min, inst.local_aabb_max)) {
            visible = true;
            local_slot = atomicAdd(&wg_visible_count, 1u);
        }
    }
    workgroupBarrier();

    // Fase 3: Un único atomicAdd global a VRAM por workgroup completo
    if (local_idx == 0u) {
        let count = atomicLoad(&wg_visible_count);
        if (count > 0u) {
            wg_global_base = atomicAdd(&draw_count, count);
        }
    }
    workgroupBarrier();

    // Fase 4: Escritura contigua en el buffer de comandos indirectos
    if (visible) {
        draw_commands[wg_global_base + local_slot] = DrawIndexedIndirectArgs(
            inst.index_count,
            1u,
            inst.first_index,
            inst.base_vertex,
            instance_idx
        );
    }
}
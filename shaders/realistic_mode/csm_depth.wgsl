struct CsmUniform {
    light_view_proj: array<mat4x4<f32>, 4>,
    cascade_splits: vec4<f32>,
};

struct CascadeIndex {
    index: u32,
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

@group(0) @binding(0) var<uniform> csm: CsmUniform;
@group(0) @binding(1) var<uniform> cascade: CascadeIndex;
@group(1) @binding(0) var<storage, read> instances: array<InstanceCullData>;

@vertex
fn vs_main(
    @location(0) position: vec3<f32>,
    @builtin(instance_index) instance_idx: u32
) -> @builtin(position) vec4<f32> {
    let inst = instances[instance_idx];
    let world_pos = inst.model_matrix * vec4<f32>(position, 1.0);
    return csm.light_view_proj[cascade.index] * world_pos;
}
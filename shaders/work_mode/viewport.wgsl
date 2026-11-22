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

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(3) @binding(0) var<storage, read> instances: array<InstanceCullData>;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) uv_x: f32,
    @location(2) normal: vec3<f32>,
    @location(3) uv_y: f32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) @interpolate(flat) entity_id: u32,
    @location(3) @interpolate(flat) material_id: u32,
};

@vertex
fn vs_main(in: VertexInput, @builtin(instance_index) instance_idx: u32) -> VertexOutput {
    let inst = instances[instance_idx];
    let world_pos = inst.model_matrix * vec4<f32>(in.position, 1.0);

    // Transformación exacta de normales mediante matriz adjunta (soporta escalado no uniforme BIM/CAD sin gastar VRAM)
    let c0 = inst.model_matrix[0].xyz;
    let c1 = inst.model_matrix[1].xyz;
    let c2 = inst.model_matrix[2].xyz;
    let adj_c0 = cross(c1, c2);
    let adj_c1 = cross(c2, c0);
    let adj_c2 = cross(c0, c1);
    let world_normal = normalize(adj_c0 * in.normal.x + adj_c1 * in.normal.y + adj_c2 * in.normal.z);

    var out: VertexOutput;
    out.clip_position = camera.view_proj * world_pos;
    out.world_normal = world_normal;
    out.uv = vec2<f32>(in.uv_x, in.uv_y);
    out.entity_id = inst.entity_id;
    out.material_id = inst.material_id;
    return out;
}

struct FragmentOutputs {
    @location(0) color: vec4<f32>,
    @location(1) object_id: u32,
};

@fragment
fn fs_main(in: VertexOutput) -> FragmentOutputs {
    let light_dir = normalize(vec3<f32>(0.5, 0.8, 0.4));
    let ndotl = max(dot(in.world_normal, light_dir), 0.0);
    let hemi_ambient = mix(
        vec3<f32>(0.18, 0.20, 0.25),
        vec3<f32>(0.35, 0.38, 0.42),
        in.world_normal.y * 0.5 + 0.5
    );

    let base_clay = vec3<f32>(0.82, 0.82, 0.84);
    let final_rgb = base_clay * (hemi_ambient + ndotl * 0.75);

    var out: FragmentOutputs;
    out.color = vec4<f32>(final_rgb, 1.0);
    out.object_id = in.entity_id;
    return out;
}
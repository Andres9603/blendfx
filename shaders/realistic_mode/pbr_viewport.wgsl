const PI: f32 = 3.14159265359;

struct CameraUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    camera_pos: vec3<f32>,
    z_near: f32,
};

struct EnvironmentUniform {
    sun_dir: vec3<f32>,
    sun_intensity: f32,
    sun_color: vec3<f32>,
    exposure: f32,
    sky_zenith: vec3<f32>,
    ambient_intensity: f32,
    sky_horizon: vec3<f32>,
    _pad0: f32,
    ground_color: vec3<f32>,
    _pad1: f32,
};

struct CsmUniform {
    light_view_proj: array<mat4x4<f32>, 4>,
    cascade_splits: vec4<f32>,
};

struct MaterialDescriptor {
    base_color_factor: vec4<f32>,
    emissive_factor: vec3<f32>,
    metallic_factor: f32,
    roughness_factor: f32,
    albedo_tex_id: i32,
    normal_tex_id: i32,
    arm_tex_id: i32,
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

@group(1) @binding(0) var<uniform> env: EnvironmentUniform;
@group(1) @binding(2) var<uniform> csm: CsmUniform;
@group(1) @binding(3) var shadow_maps: texture_depth_2d_array;
@group(1) @binding(4) var shadow_sampler: sampler_comparison;

@group(2) @binding(0) var<storage, read> materials: array<MaterialDescriptor>;
@group(3) @binding(0) var<storage, read> instances: array<InstanceCullData>;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) uv_x: f32,
    @location(2) normal: vec3<f32>,
    @location(3) uv_y: f32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) entity_id: u32,
    @location(4) @interpolate(flat) material_id: u32,
};

@vertex
fn vs_main(in: VertexInput, @builtin(instance_index) instance_idx: u32) -> VertexOutput {
    let inst = instances[instance_idx];
    let world_pos = (inst.model_matrix * vec4<f32>(in.position, 1.0)).xyz;

    // Matriz adjunta para normales exactas bajo escalado no uniforme
    let c0 = inst.model_matrix[0].xyz;
    let c1 = inst.model_matrix[1].xyz;
    let c2 = inst.model_matrix[2].xyz;
    let adj_c0 = cross(c1, c2);
    let adj_c1 = cross(c2, c0);
    let adj_c2 = cross(c0, c1);
    let world_normal = normalize(adj_c0 * in.normal.x + adj_c1 * in.normal.y + adj_c2 * in.normal.z);

    var out: VertexOutput;
    out.clip_position = camera.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_normal;
    out.uv = vec2<f32>(in.uv_x, in.uv_y);
    out.entity_id = inst.entity_id;
    out.material_id = inst.material_id;
    return out;
}

// --- Muestreo CSM + Filtro PCF 3x3 (textureSampleCompareLevel para uniformidad en Naga) ---
fn sample_csm_shadow(world_pos: vec3<f32>, view_distance: f32) -> f32 {
    var layer: i32 = 3;
    if (view_distance < csm.cascade_splits.x) {
        layer = 0;
    } else if (view_distance < csm.cascade_splits.y) {
        layer = 1;
    } else if (view_distance < csm.cascade_splits.z) {
        layer = 2;
    }

    let light_clip = csm.light_view_proj[layer] * vec4<f32>(world_pos, 1.0);
    let ndc = light_clip.xyz / light_clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, -ndc.y * 0.5 + 0.5);

    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }

    let texel_size = 1.0 / 2048.0;
    let ref_z = clamp(ndc.z, 0.0, 1.0);
    var shadow = 0.0;
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let offset = vec2<f32>(f32(x), f32(y)) * texel_size;
            shadow += textureSampleCompareLevel(shadow_maps, shadow_sampler, uv + offset, layer, ref_z);
        }
    }
    return shadow / 9.0;
}

// --- Cook-Torrance Microfacet BRDF ---
fn distribution_ggx(n: vec3<f32>, h: vec3<f32>, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let ndoth = max(dot(n, h), 0.0);
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

fn geometry_schlick_ggx(ndotv: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return ndotv / max(ndotv * (1.0 - k) + k, 1e-6);
}

fn geometry_smith(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, roughness: f32) -> f32 {
    let ggx2 = geometry_schlick_ggx(max(dot(n, v), 0.0), roughness);
    let ggx1 = geometry_schlick_ggx(max(dot(n, l), 0.0), roughness);
    return ggx1 * ggx2;
}

fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let max_f = max(vec3<f32>(1.0 - roughness), f0);
    return f0 + (max_f - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

// Aproximación analítica de Cielo IBL (reemplazable por Cubemap HDRI en Fase 3)
fn sample_sky_ibl(dir: vec3<f32>, roughness: f32) -> vec3<f32> {
    let up = clamp(dir.y, -1.0, 1.0);
    let sky_grad = mix(env.sky_horizon, env.sky_zenith, pow(max(up, 0.0), 0.55));
    let env_color = select(
        mix(env.sky_horizon, env.ground_color, pow(max(-up, 0.0), 0.5)),
        sky_grad,
        up >= 0.0
    );
    // Suaviza el reflejo en materiales rugosos
    let avg_ambient = (env.sky_zenith + env.sky_horizon + env.ground_color) * 0.333;
    return mix(env_color, avg_ambient, roughness * roughness) * env.ambient_intensity;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

struct FragmentOutputs {
    @location(0) color: vec4<f32>,
    @location(1) object_id: u32,
};

@fragment
fn fs_main(in: VertexOutput) -> FragmentOutputs {
    let mat = materials[in.material_id];
    let albedo = mat.base_color_factor.rgb;
    let metallic = clamp(mat.metallic_factor, 0.0, 1.0);
    let roughness = clamp(mat.roughness_factor, 0.04, 1.0);

    let n = normalize(in.world_normal);
    let v = normalize(camera.camera_pos - in.world_pos);
    let l = normalize(env.sun_dir);
    let h = normalize(v + l);

    let ndotv = max(dot(n, v), 1e-4);
    let ndotl = max(dot(n, l), 0.0);

    // Reflectancia base F0 (0.04 para dieléctricos, albedo para metales)
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);

    // 1. Luz Directa (Sol)
    let ndf = distribution_ggx(n, h, roughness);
    let g = geometry_smith(n, v, l, roughness);
    let f = f0 + (1.0 - f0) * pow(clamp(1.0 - max(dot(h, v), 0.0), 0.0, 1.0), 5.0);

    let specular = (ndf * g * f) / max(4.0 * ndotv * ndotl, 1e-4);
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let direct_light = (kd * albedo / PI + specular) * env.sun_color * env.sun_intensity * ndotl;

    // 2. Iluminación Indirecta (Sky IBL difuso + reflejo especular)
    let f_ibl = fresnel_schlick_roughness(ndotv, f0, roughness);
    let kd_ibl = (vec3<f32>(1.0) - f_ibl) * (1.0 - metallic);
    let irradiance = sample_sky_ibl(n, 0.85);
    let r_dir = reflect(-v, n);
    let prefiltered_spec = sample_sky_ibl(r_dir, roughness);
    let ambient_ibl = (kd_ibl * irradiance * albedo) + (f_ibl * prefiltered_spec);

    // 3. Composición HDR + Sombras CSM + Exposición + ACES Filmic
    let view_dist = distance(camera.camera_pos, in.world_pos);
    let shadow_factor = sample_csm_shadow(in.world_pos, view_dist);
    let hdr_color = (direct_light * shadow_factor) + ambient_ibl + mat.emissive_factor;
    let ldr_color = aces_tonemap(hdr_color * env.exposure);

    var out: FragmentOutputs;
    out.color = vec4<f32>(ldr_color, 1.0);
    out.object_id = in.entity_id;
    return out;
}
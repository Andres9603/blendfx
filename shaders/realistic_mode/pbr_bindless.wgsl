const PI: f32 = 3.14159265359;

// Descriptor de Material alineado estrictamente a 32 bytes (2 bloques de 16 bytes)
struct MaterialDescriptor {
    base_color_factor: vec4<f32>, // 16 bytes (Offset 0)
    albedo_tex_id: i32,           // 4 bytes  (Offset 16)
    normal_tex_id: i32,           // 4 bytes  (Offset 20)
    arm_tex_id: i32,              // 4 bytes  (Offset 24: Ambient Occlusion + Roughness + Metallic)
    roughness_factor: f32,        // 4 bytes  (Offset 28) -> Total: 32 bytes
};

@group(1) @binding(0) var linear_sampler: sampler;

// @group(2): Arquitectura Bindless con Texture Tiering
@group(2) @binding(0) var<storage, read> materials: array<MaterialDescriptor>;
@group(2) @binding(1) var albedo_textures: binding_array<texture_2d<f32>>;
@group(2) @binding(2) var normal_textures: binding_array<texture_2d<f32>>;
@group(2) @binding(3) var arm_textures: binding_array<texture_2d<f32>>;

// Codificación Octaédrica sin pérdida visual: vec3 (12B) -> vec2 en [-1, 1] (4B en Rg16Float)
fn oct_encode(n_in: vec3<f32>) -> vec2<f32> {
    let n = n_in / (abs(n_in.x) + abs(n_in.y) + abs(n_in.z));
    if (n.z < 0.0) {
        let sign_xy = vec2<f32>(select(-1.0, 1.0, n.x >= 0.0), select(-1.0, 1.0, n.y >= 0.0));
        return (1.0 - abs(n.yx)) * sign_xy;
    }
    return n.xy;
}

fn oct_decode(f: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(n);
}

// Funciones nucleares Cook-Torrance PBR (Real-Time Rendering 4th Ed.)
fn distribution_ggx(n: vec3<f32>, h: vec3<f32>, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let ndoth = max(dot(n, h), 0.0);
    let denom = (ndoth * ndoth * (a2 - 1.0) + 1.0);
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

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

// Curva ACES Filmic para acabado cinematográfico estilo D5 Render
fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}
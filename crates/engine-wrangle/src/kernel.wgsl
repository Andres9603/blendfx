struct SimUniform {
    time: f32,
    dt: f32,
    frame: u32,
    count: u32,
}
@group(0) @binding(0) var<uniform> sim: SimUniform;
@group(1) @binding(0) var<storage, read_write> attr_pos: array<vec4<f32>>;

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= sim.count) { return; }
    let packed = attr_pos[gid.x];
    var pos = packed.xyz;

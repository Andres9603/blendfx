struct EdgePassParams {
    viewport_size: vec2<u32>,   // 8 bytes (Offset 0)
    z_near: f32,                // 4 bytes (Offset 8)
    selected_entity_id: u32,    // 4 bytes (Offset 12) -> Bloque 16B completo
    edge_color: vec4<f32>,      // 16 bytes (Offset 16: RGB + opacidad de línea técnica)
    highlight_color: vec4<f32>, // 16 bytes (Offset 32: Color de contorno para objeto activo)
    depth_threshold: f32,       // 4 bytes (Offset 48: Sensibilidad de pliegues internos)
    _pad0: vec3<f32>,           // 12 bytes (Offset 52: Alineación estricta a 64 bytes)
};

struct HaloSample {
    linear_depth: f32,
    entity_id: u32,
};

@group(0) @binding(0) var<uniform> params: EdgePassParams;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var id_tex: texture_2d<u32>;
@group(0) @binding(3) var color_in_tex: texture_2d<f32>;
@group(0) @binding(4) var color_out_tex: texture_storage_2d<rgba8unorm, write>;

// Bloque 18x18 (16x16 píxeles centrales + 1 píxel de halo por cada lado = 324 elementos)
const TILE_DIM: u32 = 16u;
const HALO_DIM: u32 = 18u;
const HALO_TOTAL: u32 = 324u;

var<workgroup> shared_tile: array<HaloSample, 324>;

// Convierte la profundidad hiperbólica Reverse-Z (1.0 = Near, 0.0 = Far) a distancia lineal real
fn sample_halo_pixel(coord: vec2<i32>, max_dims: vec2<i32>) -> HaloSample {
    let safe_coord = clamp(coord, vec2<i32>(0, 0), max_dims);
    let raw_d = textureLoad(depth_tex, safe_coord, 0);
    let eid = textureLoad(id_tex, safe_coord, 0).r;

    // En Reverse-Z infinito: z_linear = z_near / d (acotado para el cielo donde d == 0.0)
    let linear_z = select(params.z_near / max(raw_d, 1e-6), 1e5, raw_d <= 1e-6);
    return HaloSample(linear_z, eid);
}

@compute @workgroup_size(16, 16, 1)
fn cs_main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
    @builtin(global_invocation_id) global_id: vec3<u32>
) {
    let dims = vec2<i32>(params.viewport_size);
    let max_coord = dims - vec2<i32>(1, 1);

    // Origen superior-izquierdo de la baldosa 18x18 (desplazado -1, -1 respecto al bloque 16x16)
    let tile_origin = vec2<i32>(wg_id.xy * TILE_DIM) - vec2<i32>(1, 1);

    // Fase 1: Los 256 hilos cargan las primeras 256 celdas en SRAM
    let hx0 = i32(local_idx % HALO_DIM);
    let hy0 = i32(local_idx / HALO_DIM);
    shared_tile[local_idx] = sample_halo_pixel(tile_origin + vec2<i32>(hx0, hy0), max_coord);

    // Fase 2: Los primeros 68 hilos cargan las 68 celdas restantes del halo (256 + 68 = 324)
    let second_idx = local_idx + 256u;
    if (second_idx < HALO_TOTAL) {
        let hx1 = i32(second_idx % HALO_DIM);
        let hy1 = i32(second_idx / HALO_DIM);
        shared_tile[second_idx] = sample_halo_pixel(tile_origin + vec2<i32>(hx1, hy1), max_coord);
    }

    // Barrera de sincronización en flujo de control 100% uniforme (exigencia de WGSL/Naga)
    workgroupBarrier();

    // Descarte seguro después de la barrera si el hilo excede la ventana
    if (global_id.x >= params.viewport_size.x || global_id.y >= params.viewport_size.y) {
        return;
    }

    // Coordenadas locales dentro del arreglo 18x18 (+1 por el borde del halo)
    let cx = local_id.x + 1u;
    let cy = local_id.y + 1u;
    let center_idx = cy * HALO_DIM + cx;

    let center = shared_tile[center_idx];
    let left   = shared_tile[cy * HALO_DIM + (cx - 1u)];
    let right  = shared_tile[cy * HALO_DIM + (cx + 1u)];
    let top    = shared_tile[(cy - 1u) * HALO_DIM + cx];
    let bottom = shared_tile[(cy + 1u) * HALO_DIM + cx];

    // 1. Silueta por discontinuidad de EntityID (borde exacto entre objetos CAD/BIM distintos)
    let id_diff = (center.entity_id != left.entity_id) ||
                  (center.entity_id != right.entity_id) ||
                  (center.entity_id != top.entity_id) ||
                  (center.entity_id != bottom.entity_id);

    // 2. Contorno de Selección Activa (estilo Blender / SketchUp cuando seleccionas un objeto)
    let sel_id = params.selected_entity_id;
    let is_selection_outline = (sel_id != 0u) && id_diff && (
        center.entity_id == sel_id ||
        left.entity_id == sel_id ||
        right.entity_id == sel_id ||
        top.entity_id == sel_id ||
        bottom.entity_id == sel_id
    );

    // 3. Aristas geométricas internas mediante Laplaciano de 2do orden (invariante a la inclinación del plano)
    // Si un muro está inclinado, (left + right - 2*center) vale ~0.0, evitando manchas negras;
    // solo se dispara en esquinas reales o cambios bruscos de plano.
    let laplacian_z = abs((left.linear_depth + right.linear_depth - 2.0 * center.linear_depth)) +
                      abs((top.linear_depth + bottom.linear_depth - 2.0 * center.linear_depth));
    let relative_crease = laplacian_z / max(center.linear_depth, 0.05);
    let is_depth_crease = relative_crease > params.depth_threshold;

    let pixel_coord = vec2<i32>(global_id.xy);
    let base_color = textureLoad(color_in_tex, pixel_coord, 0);

    var final_rgb = base_color.rgb;

    if (is_selection_outline) {
        final_rgb = mix(final_rgb, params.highlight_color.rgb, params.highlight_color.a);
    } else if (id_diff || is_depth_crease) {
        let edge_strength = select(
            clamp((relative_crease - params.depth_threshold) * 8.0, 0.0, 1.0),
            1.0,
            id_diff
        );
        final_rgb = mix(final_rgb, params.edge_color.rgb, edge_strength * params.edge_color.a);
    }

    textureStore(color_out_tex, pixel_coord, vec4<f32>(final_rgb, 1.0));
}
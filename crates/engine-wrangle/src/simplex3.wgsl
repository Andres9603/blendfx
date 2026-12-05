// Cuatro vértices por tetraedro. El hash entero elige uno de los 12 gradientes
// (±1, ±1, 0) y sus permutaciones, sin tablas ni lecturas de memoria.
fn suax_simplex_corner(cell: vec3<u32>, delta: vec3<f32>) -> f32 {
    let c = cell & vec3<u32>(1023u);
    var h = (c.x * 0x8da6b343u) ^ (c.y * 0xd8163841u) ^ (c.z * 0xcb1ab31fu);
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    let g = (h ^ (h >> 16u)) % 12u;
    let a = select(delta.x, delta.y, g >= 8u);
    let b = select(delta.y, delta.z, g >= 4u);
    let slope = select(a, -a, (g & 1u) != 0u) + select(b, -b, (g & 2u) != 0u);
    let w = max(0.5 - dot(delta, delta), 0.0);
    let w2 = w * w;
    return w2 * w2 * slope;
}

fn suax_simplex3(position: vec3<f32>) -> f32 {
    // Un período cartesiano de 3 × 1024 conserva el hash en los ejes oblicuos
    // y mantiene la conversión float → entero dentro de rango.
    let p = position % vec3<f32>(3072.0);
    let skewed = p + vec3<f32>(dot(p, vec3<f32>(1.0 / 3.0)));
    let origin = floor(skewed);
    let cell = bitcast<vec3<u32>>(vec3<i32>(origin));
    let f = skewed - origin;
    let d = f - vec3<f32>(dot(f, vec3<f32>(1.0 / 6.0)));
    // Ante un empate se ordenan X, Y, Z. Las seis regiones tienen la misma ruta.
    let xy = select(0u, 1u, f.x >= f.y);
    let xz = select(0u, 1u, f.x >= f.z);
    let yz = select(0u, 1u, f.y >= f.z);
    let rank = vec3<u32>(xy + xz, 1u - xy + yz, 2u - xz - yz);
    let i = select(vec3<u32>(0u), vec3<u32>(1u), rank == vec3<u32>(2u));
    let j = select(vec3<u32>(0u), vec3<u32>(1u), rank >= vec3<u32>(1u));
    let n0 = suax_simplex_corner(cell, d);
    let n1 = suax_simplex_corner(cell + i, d - vec3<f32>(i) + vec3<f32>(1.0 / 6.0));
    let n2 = suax_simplex_corner(cell + j, d - vec3<f32>(j) + vec3<f32>(1.0 / 3.0));
    let n3 = suax_simplex_corner(cell + vec3<u32>(1u), d - vec3<f32>(0.5));
    return clamp(72.0 * (n0 + n1 + n2 + n3), -1.0, 1.0);
}

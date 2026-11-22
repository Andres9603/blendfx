use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};

/// Datos globales de cámara (@group(0) @binding(0)) compartidos entre Compute y Render
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CameraUniform {
    pub view_proj: [[f32; 4]; 4],      // Offset 0   (64 bytes)
    pub inv_view_proj: [[f32; 4]; 4],  // Offset 64  (64 bytes)
    pub frustum_planes: [[f32; 4]; 6], // Offset 128 (96 bytes)
    pub camera_pos: [f32; 3],          // Offset 224 (12 bytes)
    pub z_near: f32,                   // Offset 236 (4 bytes)
} // Total: 240 bytes (15 bloques exactos de 16 bytes)

const _: () = assert!(std::mem::size_of::<CameraUniform>() == 240);

/// Datos por instancia alineados a 16 bytes (std430 / WGSL storage layout)
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct InstanceCullData {
    pub model_matrix: [[f32; 4]; 4], // Offset 0   (64 bytes)
    pub local_aabb_min: [f32; 3],    // Offset 64  (12 bytes)
    pub index_count: u32,            // Offset 76  (4 bytes)  -> Bloque 16B completo (80)
    pub local_aabb_max: [f32; 3],    // Offset 80  (12 bytes)
    pub first_index: u32,            // Offset 92  (4 bytes)  -> Bloque 16B completo (96)
    pub base_vertex: i32,            // Offset 96  (4 bytes)
    pub material_id: u32,            // Offset 100 (4 bytes)
    pub entity_id: u32,              // Offset 104 (4 bytes)
    pub flags: u32,                  // Offset 108 (4 bytes)  -> Bloque 16B completo (112)
} // Total: 112 bytes

const _: () = assert!(std::mem::size_of::<InstanceCullData>() == 112);

/// Estructura estándar de 20 bytes en hardware para multi_draw_indexed_indirect
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct DrawIndexedIndirectArgs {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
} // Total: 20 bytes

const _: () = assert!(std::mem::size_of::<DrawIndexedIndirectArgs>() == 20);

pub struct Camera {
    pub position: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub aspect: f32,
    pub fovy_radians: f32,
    pub z_near: f32,
}

impl Camera {
    /// Proyección Reverse-Z con plano lejano infinito (Near = 1.0, Far = 0.0 en NDC [0, 1])
    pub fn build_reverse_z_matrix(&self) -> (Mat4, Mat4) {
        let view = Mat4::look_at_rh(self.position, self.target, self.up);
        let proj = Mat4::perspective_infinite_reverse_rh(self.fovy_radians, self.aspect, self.z_near);
        let view_proj = proj * view;
        (view_proj, view_proj.inverse())
    }

    /// Extracción de los 6 planos del Frustum en convención WebGPU/Vulkan (Z en [0, 1])
    /// Ecuación del plano hacia adentro del frustum: dot(n, x) + d >= 0
    pub fn extract_frustum_planes(vp: &Mat4) -> [[f32; 4]; 6] {
        let m = vp.transpose();
        let r0 = m.x_axis;
        let r1 = m.y_axis;
        let r2 = m.z_axis;
        let r3 = m.w_axis;

        let raw_planes = [
            r3 + r0, // Izquierdo (x >= -w)
            r3 - r0, // Derecho   (x <= w)
            r3 + r1, // Inferior  (y >= -w)
            r3 - r1, // Superior  (y <= w)
            r3 - r2, // Cercano Reverse-Z (z <= w)
            r2,      // Lejano Reverse-Z  (z >= 0)
        ];

        let mut planes = [[0.0; 4]; 6];
        for (i, p) in raw_planes.iter().enumerate() {
            let inv_len = 1.0 / Vec3::new(p.x, p.y, p.z).length().max(1e-7);
            let n: Vec4 = *p * inv_len;
            planes[i] = n.to_array();
        }
        planes
    }

    pub fn to_uniform(&self) -> CameraUniform {
        let (vp, inv_vp) = self.build_reverse_z_matrix();
        CameraUniform {
            view_proj: vp.to_cols_array_2d(),
            inv_view_proj: inv_vp.to_cols_array_2d(),
            frustum_planes: Self::extract_frustum_planes(&vp),
            camera_pos: self.position.to_array(),
            z_near: self.z_near,
        }
    }
}
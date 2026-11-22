use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};

/// Datos globales de cámara (@group(0) @binding(0))
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CameraUniform {
    pub view_proj: [[f32; 4]; 4],      // Offset 0   (64B)
    pub inv_view_proj: [[f32; 4]; 4],  // Offset 64  (64B)
    pub frustum_planes: [[f32; 4]; 6], // Offset 128 (96B)
    pub camera_pos: [f32; 3],          // Offset 224 (12B)
    pub z_near: f32,                   // Offset 236 (4B)
}
const _: () = assert!(std::mem::size_of::<CameraUniform>() == 240);

/// Uniform dedicado al Compute Shader de Culling (compartido por Cámara Principal y 4 Cascadas CSM)
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CullFrustumUniform {
    pub frustum_planes: [[f32; 4]; 6], // Offset 0  (96B)
    pub instance_count: u32,           // Offset 96 (4B)
    pub _pad: [u32; 3],                // Offset 100 (12B) -> 112B (múltiplo de 16B)
}
const _: () = assert!(std::mem::size_of::<CullFrustumUniform>() == 112);

/// Datos por instancia alineados a 16 bytes (std430 / WGSL storage layout)
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct InstanceCullData {
    pub model_matrix: [[f32; 4]; 4], // Offset 0   (64B)
    pub local_aabb_min: [f32; 3],    // Offset 64  (12B)
    pub index_count: u32,            // Offset 76  (4B)
    pub local_aabb_max: [f32; 3],    // Offset 80  (12B)
    pub first_index: u32,            // Offset 92  (4B)
    pub base_vertex: i32,            // Offset 96  (4B)
    pub material_id: u32,            // Offset 100 (4B)
    pub entity_id: u32,              // Offset 104 (4B)
    pub flags: u32,                  // Offset 108 (4B)
}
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
}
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

    fn normalize_plane(p: Vec4) -> [f32; 4] {
        let len = Vec3::new(p.x, p.y, p.z).length();
        if len < 1e-6 {
            // Plano degenerado o en el infinito: siempre pasa la prueba de visibilidad (dot + 1 >= 0)
            [0.0, 0.0, 0.0, 1.0]
        } else {
            (p / len).to_array()
        }
    }

    /// Extrae los 6 planos del Frustum en convención WebGPU/Vulkan (Z en [0, 1])
    pub fn extract_frustum_planes(vp: &Mat4) -> [[f32; 4]; 6] {
        let m = vp.transpose();
        let (r0, r1, r2, r3) = (m.x_axis, m.y_axis, m.z_axis, m.w_axis);

        [
            Self::normalize_plane(r3 + r0), // 0: Izquierdo (x >= -w)
            Self::normalize_plane(r3 - r0), // 1: Derecho   (x <= w)
            Self::normalize_plane(r3 + r1), // 2: Inferior  (y >= -w)
            Self::normalize_plane(r3 - r1), // 3: Superior  (y <= w)
            Self::normalize_plane(r3 - r2), // 4: z <= w (Cercano en Reverse-Z / Lejano en Ortho CSM)
            Self::normalize_plane(r2),      // 5: z >= 0 (Lejano infinito en Reverse-Z / Cercano en Ortho CSM)
        ]
    }

    /// Planos de culling para cascadas ortográficas CSM.
    /// Si `unclipped_near` es true, desactiva el plano cercano (índice 5) para no descartar
    /// objetos situados entre el sol y la cascada que sí deben proyectar sombra.
    pub fn extract_csm_frustum_planes(light_vp: &Mat4, unclipped_near: bool) -> [[f32; 4]; 6] {
        let mut planes = Self::extract_frustum_planes(light_vp);
        if unclipped_near {
            planes[5] = [0.0, 0.0, 0.0, 1.0];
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
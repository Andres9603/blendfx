use engine_core::Camera;
use glam::{Vec3};
use wgpu::{Buffer, CommandEncoder, Device, Maintain, MapMode, Texture};

/// Lector de 1 píxel en GPU para Object Picking instantáneo sobre la textura R32Uint
pub struct GpuObjectPicker {
    staging_buffer: Buffer,
}

impl GpuObjectPicker {
    pub fn new(device: &Device) -> Self {
        // WebGPU exige alineación de 256 bytes por fila en copy_texture_to_buffer
        let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ObjectPick_Readback_256B_Buffer"),
            size: wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self { staging_buffer }
    }

    /// Copia exclusivamente el píxel (mouse_x, mouse_y) desde la textura R32Uint al staging buffer
    pub fn encode_pick_request(
        &self,
        encoder: &mut CommandEncoder,
        id_texture: &Texture,
        mouse_x: u32,
        mouse_y: u32,
        viewport_width: u32,
        viewport_height: u32,
    ) {
        if mouse_x >= viewport_width || mouse_y >= viewport_height {
            return;
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: id_texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: mouse_x,
                    y: mouse_y,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.staging_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
                    rows_per_image: Some(1),
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Devuelve el entity_id (0 = vacío/cielo, >0 = entidad BIM/CAD seleccionada)
    pub fn resolve_picked_entity(&self, device: &Device) -> Option<u32> {
        let slice = self.staging_buffer.slice(0..4);
        let (tx, rx) = std::sync::mpsc::channel::<Result<(), wgpu::BufferAsyncError>>();
        slice.map_async(MapMode::Read, move |res| {
            let _ = tx.send(res);
        });

        device.poll(Maintain::Wait);

        if rx.recv().ok()?.is_ok() {
            let data = slice.get_mapped_range();
            let entity_id = u32::from_ne_bytes([data[0], data[1], data[2], data[3]]);
            drop(data);
            self.staging_buffer.unmap();
            Some(entity_id)
        } else {
            None
        }
    }
}

/// Controlador de cámara dual: Modo Órbita (CAD/Blender) y Modo Vuelo Libre (D5 Render)
pub struct CadCameraController {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub move_speed: f32,
    pub sensitivity: f32,
}

impl Default for CadCameraController {
    fn default() -> Self {
        Self {
            yaw: std::f32::consts::FRAC_PI_2,
            pitch: 0.38,
            distance: 120.0,
            move_speed: 35.0,
            sensitivity: 0.0035,
        }
    }
}

impl CadCameraController {
    /// Vector unitario desde el pivote (target) hacia la posición de la cámara
    fn offset_direction(&self) -> Vec3 {
        Vec3::new(
            self.pitch.cos() * self.yaw.cos(),
            self.pitch.sin(),
            self.pitch.cos() * self.yaw.sin(),
        )
    }

    /// Sincroniza la posición inicial de la cámara con los ángulos del controlador
    pub fn apply_to_camera(&self, camera: &mut Camera) {
        camera.position = camera.target + self.offset_direction() * self.distance;
    }

    /// Órbita alrededor del pivote (Clic Medio — estilo Blender)
    pub fn orbit(&mut self, camera: &mut Camera, delta_x: f32, delta_y: f32) {
        self.yaw += delta_x * self.sensitivity;
        self.pitch = (self.pitch + delta_y * self.sensitivity).clamp(-1.54, 1.54);
        camera.position = camera.target + self.offset_direction() * self.distance;
    }

    /// Mirar alrededor en primera persona manteniendo la posición fija (Clic Derecho — estilo D5/Unreal)
    pub fn look_around(&mut self, camera: &mut Camera, delta_x: f32, delta_y: f32) {
        self.yaw += delta_x * self.sensitivity;
        self.pitch = (self.pitch + delta_y * self.sensitivity).clamp(-1.54, 1.54);
        camera.target = camera.position - self.offset_direction() * self.distance;
    }

    /// Paneo lateral sobre el plano de cámara (Shift + Clic Medio)
    pub fn pan(&mut self, camera: &mut Camera, delta_x: f32, delta_y: f32) {
        let forward = (camera.target - camera.position).normalize_or_zero();
        let right = forward.cross(camera.up).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();

        let pan_factor = self.distance * 0.0012;
        let offset = (-right * delta_x + up * delta_y) * pan_factor;
        camera.position += offset;
        camera.target += offset;
    }

    /// Zoom proporcional a la distancia actual (Rueda del ratón)
    pub fn zoom(&mut self, camera: &mut Camera, scroll_delta: f32) {
        let zoom_step = self.distance * 0.12;
        self.distance = (self.distance - scroll_delta * zoom_step).clamp(0.5, 2000.0);
        camera.position = camera.target + self.offset_direction() * self.distance;
    }

    /// Vuelo en primera persona (WASD + Q/E + Shift para turbo)
    pub fn fly(
        &mut self,
        camera: &mut Camera,
        forward_in: f32,
        right_in: f32,
        up_in: f32,
        boost: bool,
        dt: f32,
    ) {
        let forward = (camera.target - camera.position).normalize_or_zero();
        let right = forward.cross(camera.up).normalize_or_zero();
        let speed = if boost {
            self.move_speed * 3.0
        } else {
            self.move_speed
        };
        let velocity =
            (forward * forward_in + right * right_in + Vec3::Y * up_in) * speed * dt;
        camera.position += velocity;
        camera.target += velocity;
    }
}
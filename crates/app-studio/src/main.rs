use anyhow::Result;
use engine_cad::CadCameraController;
use engine_core::{Camera, InstanceCullData};
use engine_render::{renderer::Renderer, GpuVertex};
use glam::{Mat4, Quat, Vec3};
use std::sync::Arc;
use std::time::Instant;
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

const MAX_INSTANCES: u32 = 10_000;

#[derive(Default)]
struct InputState {
    w: bool,
    a: bool,
    s: bool,
    d: bool,
    q: bool,
    e: bool,
    shift: bool,
    right_mouse: bool,
    middle_mouse: bool,
}

impl InputState {
    fn has_movement(&self) -> bool {
        self.w || self.a || self.s || self.d || self.q || self.e
    }
}

struct StudioHost {
    window: Arc<Window>,
    renderer: Renderer,
    camera: Camera,
    camera_controller: CadCameraController,
    input: InputState,
    camera_dirty: bool,
    last_frame: Instant,
    last_title_update: Instant,
}

impl StudioHost {
    fn init(window: Arc<Window>) -> Result<Self> {
        let size = window.inner_size();
        let mut renderer = pollster::block_on(Renderer::new(
            window.clone(),
            size.width,
            size.height,
            262_144,
            524_288,
            MAX_INSTANCES as u64,
        ))?;

        // Escena inicial: 10,000 bloques PBR con 8 materiales arquitectónicos
        let (cube_v, cube_i) = build_unit_cube();
        let (base_vertex, first_index, index_count) =
            renderer.mega_buffers.append_mesh(&renderer.ctx, &cube_v, &cube_i);

        let mut instances = Vec::with_capacity(MAX_INSTANCES as usize);
        let grid_side = 100;
        let spacing = 3.2_f32;
        let offset_center = (grid_side as f32 * spacing) * 0.5;

        for z in 0..grid_side {
            for x in 0..grid_side {
                let id = (z * grid_side + x) as u32;
                let pos = Vec3::new(
                    (x as f32) * spacing - offset_center,
                    ((x as f32 * 0.15).sin() * (z as f32 * 0.15).cos()) * 2.0,
                    (z as f32) * spacing - offset_center,
                );
                let scale = Vec3::new(1.0, 1.0 + ((id % 5) as f32) * 0.8, 1.0);
                let model = Mat4::from_scale_rotation_translation(scale, Quat::IDENTITY, pos);

                instances.push(InstanceCullData {
                    model_matrix: model.to_cols_array_2d(),
                    local_aabb_min: [-0.5, -0.5, -0.5],
                    index_count,
                    local_aabb_max: [0.5, 0.5, 0.5],
                    first_index,
                    base_vertex,
                    material_id: id % 8,
                    entity_id: id + 1,
                    flags: 1,
                });
            }
        }
        renderer.upload_instances(&instances);

        let mut camera = Camera {
            position: Vec3::new(0.0, 45.0, 110.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            aspect: size.width.max(1) as f32 / size.height.max(1) as f32,
            fovy_radians: 45.0_f32.to_radians(),
            z_near: 0.1,
        };
        let camera_controller = CadCameraController::default();
        camera_controller.apply_to_camera(&mut camera);

        let now = Instant::now();
        Ok(Self {
            window,
            renderer,
            camera,
            camera_controller,
            input: InputState::default(),
            camera_dirty: true,
            last_frame: now,
            last_title_update: now,
        })
    }

    fn tick_and_render(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;

        if self.input.has_movement() {
            let fwd = (self.input.w as i32 - self.input.s as i32) as f32;
            let right = (self.input.d as i32 - self.input.a as i32) as f32;
            let up = (self.input.e as i32 - self.input.q as i32) as f32;
            self.camera_controller
                .fly(&mut self.camera, fwd, right, up, self.input.shift, dt);
            self.camera_dirty = true;
        }

        let timings = self.renderer.render_frame(&self.camera, self.camera_dirty);
        self.camera_dirty = false;

        if (now - self.last_title_update).as_secs_f32() >= 0.5 {
            self.last_title_update = now;
            self.window.set_title(&format!(
                "Aether Engine | GPU: {:.2}ms (CullCam: {:.2}ms | CullCSM: {:.2}ms | CSM: {:.2}ms | PBR: {:.2}ms)",
                timings.total_gpu_ms,
                timings.cull_camera_ms,
                timings.cull_csm_ms,
                timings.csm_depth_ms,
                timings.main_viewport_ms,
            ));
        }
    }
}

#[derive(Default)]
struct StudioApp {
    host: Option<StudioHost>,
}

impl ApplicationHandler for StudioApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.host.is_none() {
            let attrs = Window::default_attributes()
                .with_title("Aether Engine — Sprint 1")
                .with_inner_size(PhysicalSize::new(1600, 900));
            let window = Arc::new(event_loop.create_window(attrs).expect("Error creando ventana"));
            self.host = Some(StudioHost::init(window).expect("Error iniciando Renderer"));
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(host) = self.host.as_mut() else { return };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(s) => {
                host.renderer.resize(s.width, s.height);
                host.camera.aspect = s.width.max(1) as f32 / s.height.max(1) as f32;
                host.camera_dirty = true;
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::KeyW => host.input.w = pressed,
                        KeyCode::KeyA => host.input.a = pressed,
                        KeyCode::KeyS => host.input.s = pressed,
                        KeyCode::KeyD => host.input.d = pressed,
                        KeyCode::KeyQ => host.input.q = pressed,
                        KeyCode::KeyE => host.input.e = pressed,
                        KeyCode::ShiftLeft | KeyCode::ShiftRight => host.input.shift = pressed,
                        KeyCode::Escape if pressed => event_loop.exit(),
                        _ => {}
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Right => host.input.right_mouse = pressed,
                    MouseButton::Middle => host.input.middle_mouse = pressed,
                    _ => {}
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) * 0.05,
                };
                host.camera_controller.zoom(&mut host.camera, scroll);
                host.camera_dirty = true;
            }
            WindowEvent::RedrawRequested => {
                host.tick_and_render();
                host.window.request_redraw();
            }
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        let Some(host) = self.host.as_mut() else { return };
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            let (dx, dy) = (dx as f32, dy as f32);
            if host.input.right_mouse {
                host.camera_controller.look_around(&mut host.camera, dx, dy);
                host.camera_dirty = true;
            } else if host.input.middle_mouse {
                if host.input.shift {
                    host.camera_controller.pan(&mut host.camera, dx, dy);
                } else {
                    host.camera_controller.orbit(&mut host.camera, dx, dy);
                }
                host.camera_dirty = true;
            }
        }
    }
}

fn build_unit_cube() -> (Vec<GpuVertex>, Vec<u32>) {
    let v = |pos: [f32; 3], norm: [f32; 3], uv: [f32; 2]| GpuVertex {
        position: pos,
        uv_x: uv[0],
        normal: norm,
        uv_y: uv[1],
    };
    let vertices = vec![
        v([-0.5, -0.5,  0.5], [ 0.0,  0.0,  1.0], [0.0, 1.0]),
        v([ 0.5, -0.5,  0.5], [ 0.0,  0.0,  1.0], [1.0, 1.0]),
        v([ 0.5,  0.5,  0.5], [ 0.0,  0.0,  1.0], [1.0, 0.0]),
        v([-0.5,  0.5,  0.5], [ 0.0,  0.0,  1.0], [0.0, 0.0]),
        v([ 0.5, -0.5, -0.5], [ 0.0,  0.0, -1.0], [0.0, 1.0]),
        v([-0.5, -0.5, -0.5], [ 0.0,  0.0, -1.0], [1.0, 1.0]),
        v([-0.5,  0.5, -0.5], [ 0.0,  0.0, -1.0], [1.0, 0.0]),
        v([ 0.5,  0.5, -0.5], [ 0.0,  0.0, -1.0], [0.0, 0.0]),
        v([ 0.5, -0.5,  0.5], [ 1.0,  0.0,  0.0], [0.0, 1.0]),
        v([ 0.5, -0.5, -0.5], [ 1.0,  0.0,  0.0], [1.0, 1.0]),
        v([ 0.5,  0.5, -0.5], [ 1.0,  0.0,  0.0], [1.0, 0.0]),
        v([ 0.5,  0.5,  0.5], [ 1.0,  0.0,  0.0], [0.0, 0.0]),
        v([-0.5, -0.5, -0.5], [-1.0,  0.0,  0.0], [0.0, 1.0]),
        v([-0.5, -0.5,  0.5], [-1.0,  0.0,  0.0], [1.0, 1.0]),
        v([-0.5,  0.5,  0.5], [-1.0,  0.0,  0.0], [1.0, 0.0]),
        v([-0.5,  0.5, -0.5], [-1.0,  0.0,  0.0], [0.0, 0.0]),
        v([-0.5,  0.5,  0.5], [ 0.0,  1.0,  0.0], [0.0, 1.0]),
        v([ 0.5,  0.5,  0.5], [ 0.0,  1.0,  0.0], [1.0, 1.0]),
        v([ 0.5,  0.5, -0.5], [ 0.0,  1.0,  0.0], [1.0, 0.0]),
        v([-0.5,  0.5, -0.5], [ 0.0,  1.0,  0.0], [0.0, 0.0]),
        v([-0.5, -0.5, -0.5], [ 0.0, -1.0,  0.0], [0.0, 1.0]),
        v([ 0.5, -0.5, -0.5], [ 0.0, -1.0,  0.0], [1.0, 1.0]),
        v([ 0.5, -0.5,  0.5], [ 0.0, -1.0,  0.0], [1.0, 0.0]),
        v([-0.5, -0.5,  0.5], [ 0.0, -1.0,  0.0], [0.0, 0.0]),
    ];
    let mut indices = Vec::with_capacity(36);
    for face in 0..6 {
        let base = face * 4;
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (vertices, indices)
}

fn main() -> Result<()> {
    env_logger::init();
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = StudioApp::default();
    event_loop.run_app(&mut app)?;
    Ok(())
}
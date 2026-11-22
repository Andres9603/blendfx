use std::sync::{
    atomic::{AtomicU8, Ordering},
    Arc,
};
use wgpu::{Buffer, CommandEncoder, Device, MapMode, QuerySet, Queue};

/// 7 pases cronometrados × 2 marcas (inicio, fin) = 14 timestamps u64 (112 bytes)
pub const QUERY_COUNT: u32 = 14;
const QUERY_BUFFER_SIZE: u64 = (QUERY_COUNT as u64) * 8;
const RING_SLOTS: usize = 3;

const SLOT_FREE: u8 = 0;
const SLOT_MAPPING: u8 = 1;
const SLOT_READY: u8 = 2;

pub const Q_CULL_CAM_START: u32 = 0;
pub const Q_CULL_CAM_END: u32 = 1;
pub const Q_CULL_CSM_START: u32 = 2;
pub const Q_CULL_CSM_END: u32 = 3;
pub const Q_CSM0_START: u32 = 4;
pub const Q_CSM0_END: u32 = 5;
pub const Q_CSM1_START: u32 = 6;
pub const Q_CSM1_END: u32 = 7;
pub const Q_CSM2_START: u32 = 8;
pub const Q_CSM2_END: u32 = 9;
pub const Q_CSM3_START: u32 = 10;
pub const Q_CSM3_END: u32 = 11;
pub const Q_VIEWPORT_START: u32 = 12;
pub const Q_VIEWPORT_END: u32 = 13;

#[derive(Copy, Clone, Debug, Default)]
pub struct FrameTimingsMs {
    pub cull_camera_ms: f32,
    pub cull_csm_ms: f32,
    pub csm_depth_ms: f32,
    pub main_viewport_ms: f32,
    pub total_gpu_ms: f32,
}

struct ReadbackSlot {
    buffer: Buffer,
    state: Arc<AtomicU8>,
}

pub struct GpuProfiler {
    enabled: bool,
    timestamp_period_ns: f64,
    query_set: Option<QuerySet>,
    resolve_buffer: Option<Buffer>,
    ring: Vec<ReadbackSlot>,
    pub last_timings: FrameTimingsMs,
}

impl GpuProfiler {
    pub fn new(device: &Device, queue: &Queue, enabled: bool) -> Self {
        if !enabled {
            return Self {
                enabled: false,
                timestamp_period_ns: 1.0,
                query_set: None,
                resolve_buffer: None,
                ring: Vec::new(),
                last_timings: FrameTimingsMs::default(),
            };
        }

        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("GpuProfiler_TimestampQuerySet"),
            ty: wgpu::QueryType::Timestamp,
            count: QUERY_COUNT,
        });

        let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GpuProfiler_ResolveBuffer"),
            size: QUERY_BUFFER_SIZE,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let ring = (0..RING_SLOTS)
            .map(|i| ReadbackSlot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("GpuProfiler_Staging_{i}")),
                    size: QUERY_BUFFER_SIZE,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                state: Arc::new(AtomicU8::new(SLOT_FREE)),
            })
            .collect();

        Self {
            enabled: true,
            timestamp_period_ns: queue.get_timestamp_period() as f64,
            query_set: Some(query_set),
            resolve_buffer: Some(resolve_buffer),
            ring,
            last_timings: FrameTimingsMs::default(),
        }
    }

    pub fn compute_timestamps(&self, start: u32, end: u32) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.query_set.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(start),
            end_of_pass_write_index: Some(end),
        })
    }

    pub fn render_timestamps(&self, start: u32, end: u32) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        self.query_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(start),
            end_of_pass_write_index: Some(end),
        })
    }

    /// Recolecta resultados listos sin bloquear jamás el hilo de renderizado
    pub fn poll_results(&mut self, device: &Device) {
        if !self.enabled {
            return;
        }
        device.poll(wgpu::Maintain::Poll);

        for slot in &self.ring {
            if slot.state.load(Ordering::Acquire) == SLOT_READY {
                {
                    let view = slot.buffer.slice(..).get_mapped_range();
                    let ticks: &[u64] = bytemuck::cast_slice(&view);
                    let to_ms = |s: usize, e: usize| -> f32 {
                        let diff = ticks[e].saturating_sub(ticks[s]) as f64;
                        ((diff * self.timestamp_period_ns) / 1_000_000.0) as f32
                    };

                    let cull_camera_ms = to_ms(Q_CULL_CAM_START as usize, Q_CULL_CAM_END as usize);
                    let cull_csm_ms = to_ms(Q_CULL_CSM_START as usize, Q_CULL_CSM_END as usize);
                    let csm_depth_ms = to_ms(Q_CSM0_START as usize, Q_CSM0_END as usize)
                        + to_ms(Q_CSM1_START as usize, Q_CSM1_END as usize)
                        + to_ms(Q_CSM2_START as usize, Q_CSM2_END as usize)
                        + to_ms(Q_CSM3_START as usize, Q_CSM3_END as usize);
                    let main_viewport_ms = to_ms(Q_VIEWPORT_START as usize, Q_VIEWPORT_END as usize);

                    self.last_timings = FrameTimingsMs {
                        cull_camera_ms,
                        cull_csm_ms,
                        csm_depth_ms,
                        main_viewport_ms,
                        total_gpu_ms: cull_camera_ms + cull_csm_ms + csm_depth_ms + main_viewport_ms,
                    };
                }
                slot.buffer.unmap();
                slot.state.store(SLOT_FREE, Ordering::Release);
            }
        }
    }

    /// Graba la resolución al final del CommandEncoder y devuelve el índice de ranura usada
    pub fn resolve_to_slot(&self, encoder: &mut CommandEncoder) -> Option<usize> {
        if !self.enabled {
            return None;
        }
        let (qs, resolve_buf) = (self.query_set.as_ref()?, self.resolve_buffer.as_ref()?);
        let free_idx = self
            .ring
            .iter()
            .position(|s| s.state.load(Ordering::Acquire) == SLOT_FREE)?;

        encoder.resolve_query_set(qs, 0..QUERY_COUNT, resolve_buf, 0);
        encoder.copy_buffer_to_buffer(
            resolve_buf,
            0,
            &self.ring[free_idx].buffer,
            0,
            QUERY_BUFFER_SIZE,
        );
        Some(free_idx)
    }

    /// Debe llamarse DESPUÉS de `queue.submit(...)` para iniciar la lectura asíncrona
    pub fn begin_async_readback(&self, slot_idx: Option<usize>) {
        let Some(idx) = slot_idx else { return };
        let slot = &self.ring[idx];
        slot.state.store(SLOT_MAPPING, Ordering::Release);
        let state_clone = slot.state.clone();
        slot.buffer.slice(..).map_async(MapMode::Read, move |res| {
            let next = if res.is_ok() { SLOT_READY } else { SLOT_FREE };
            state_clone.store(next, Ordering::Release);
        });
    }
}
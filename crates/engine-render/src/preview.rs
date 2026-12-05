//! Previsualización explícita de un punto. Todas las llamadas corren en un worker.
use crate::{GpuContext, budget::VramBudgeter};
use anyhow::{Context, Result, ensure};
use wgpu::{BufferUsages as Usage, util::DeviceExt};

#[repr(C, align(16))]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SimUniform {
    time: f32,
    dt: f32,
    frame: u32,
    count: u32,
}

struct Pipeline {
    source: String,
    compute: wgpu::ComputePipeline,
    groups: [wgpu::BindGroup; 2],
}

pub struct PointPreview {
    ctx: GpuContext,
    sim: wgpu::Buffer,
    point: wgpu::Buffer,
    staging: wgpu::Buffer,
    pipeline: Option<Pipeline>,
}

impl PointPreview {
    pub async fn new(available_bytes: u64) -> Result<Self> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&Default::default())
            .await
            .context("No hay un adaptador wgpu disponible")?;
        let ctx = GpuContext::new(&adapter).await?;
        let device = &ctx.device;
        let mut budget = VramBudgeter::new(available_bytes);
        let limit = device.limits().max_buffer_size;
        let uniform = SimUniform {
            time: 0.,
            dt: 0.,
            frame: 0,
            count: 1,
        };
        budget.reserve(1, size_of::<SimUniform>() as u64, limit)?;
        let point_size = budget.reserve(1, 16, limit)?;
        let staging_size = budget.reserve(1, 16, limit)?;
        let sim = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("suax sim"),
            contents: bytemuck::bytes_of(&uniform),
            usage: Usage::UNIFORM,
        });
        let point = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("suax pt.pos"),
            size: point_size,
            usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("suax preview readback"),
            size: staging_size,
            usage: Usage::COPY_DST | Usage::MAP_READ,
            mapped_at_creation: false,
        });
        Ok(Self {
            ctx,
            sim,
            point,
            staging,
            pipeline: None,
        })
    }

    async fn prepare(&mut self, kernel: &engine_wrangle::Kernel) -> Result<()> {
        let wgsl = kernel.wgsl.as_str();
        if self.pipeline.as_ref().is_some_and(|p| p.source == wgsl) {
            return Ok(());
        }
        let device = &self.ctx.device;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("suax"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let compute = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("suax point preview"),
            module: &shader,
            layout: None,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(err) = device.pop_error_scope().await {
            anyhow::bail!(
                "{}",
                kernel
                    .validation_diagnostic()
                    .unwrap_or_else(|| err.to_string())
            );
        }
        let groups = [(&self.sim, 0), (&self.point, 1)].map(|(buf, group)| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("suax point preview"),
                layout: &compute.get_bind_group_layout(group),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            })
        });
        self.pipeline = Some(Pipeline {
            source: wgsl.to_owned(),
            compute,
            groups,
        });
        Ok(())
    }

    pub async fn run(
        &mut self,
        kernel: &engine_wrangle::Kernel,
        xyz: [f32; 3],
    ) -> Result<[f32; 3]> {
        ensure!(xyz.iter().all(|v| v.is_finite()), "Posición no finita");
        self.prepare(kernel).await?;
        let p = self
            .pipeline
            .as_ref()
            .context("Pipeline de previsualización vacío")?;
        let ctx = &self.ctx;
        let packed = [xyz[0], xyz[1], xyz[2], 0.0];
        ctx.queue
            .write_buffer(&self.point, 0, bytemuck::bytes_of(&packed));
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&p.compute);
            for (i, group) in p.groups.iter().enumerate() {
                pass.set_bind_group(i as u32, group, &[]);
            }
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.point, 0, &self.staging, 0, 16);
        let submission = ctx.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let slice = self.staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        ctx.device
            .poll(wgpu::Maintain::WaitForSubmissionIndex(submission));
        rx.recv()??;
        let point: [f32; 4] = bytemuck::pod_read_unaligned(&slice.get_mapped_range());
        self.staging.unmap();
        ensure!(
            point[..3].iter().all(|v| v.is_finite()),
            "Resultado fuera del rango de float"
        );
        Ok([point[0], point[1], point[2]])
    }
}

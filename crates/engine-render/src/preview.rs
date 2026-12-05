//! Previsualización explícita de un punto. Todas las llamadas corren en un worker.
use crate::{GpuContext, budget::VramBudgeter};
use anyhow::{Context, Result, ensure};
use engine_wrangle::MAX_PARAMS;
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

// Incluye el margen del 25 % y hasta 16 escalares empaquetados.
pub const PREVIEW_BUDGET: u64 = 160;

pub struct PointPreview {
    budget: VramBudgeter,
    params: Option<wgpu::Buffer>,
    uploaded: [f32; MAX_PARAMS],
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
            budget,
            params: None,
            uploaded: [0.0; MAX_PARAMS],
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
        if kernel.reads_params && self.params.is_none() {
            let size =
                self.budget
                    .reserve(MAX_PARAMS as u64, 4, device.limits().max_buffer_size)?;
            self.params = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("suax UserParams"),
                size,
                usage: Usage::UNIFORM | Usage::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let sim_entry = wgpu::BindGroupEntry {
            binding: 0,
            resource: self.sim.as_entire_binding(),
        };
        let mut globals = vec![sim_entry];
        if kernel.reads_params {
            globals.push(wgpu::BindGroupEntry {
                binding: 1,
                resource: self
                    .params
                    .as_ref()
                    .context("Falta UserParams")?
                    .as_entire_binding(),
            });
        }
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let group = |idx, entries| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("suax point preview"),
                layout: &compute.get_bind_group_layout(idx),
                entries,
            })
        };
        let groups = [
            group(0, &globals),
            group(
                1,
                &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.point.as_entire_binding(),
                }],
            ),
        ];
        if let Some(err) = device.pop_error_scope().await {
            anyhow::bail!("{err}");
        }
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
        let defaults: Vec<_> = kernel.parameters.iter().map(|p| p.default).collect();
        self.run_with_parameters(kernel, xyz, &defaults).await
    }

    pub async fn run_with_parameters(
        &mut self,
        kernel: &engine_wrangle::Kernel,
        xyz: [f32; 3],
        values: &[f32],
    ) -> Result<[f32; 3]> {
        ensure!(
            values.len() == kernel.parameters.len(),
            "Número de parámetros incorrecto"
        );
        for (param, &value) in kernel.parameters.iter().zip(values) {
            ensure!(param.accepts(value), "Valor inválido para {}", param.name);
        }
        ensure!(xyz.iter().all(|v| v.is_finite()), "Posición no finita");
        self.prepare(kernel).await?;
        let p = self
            .pipeline
            .as_ref()
            .context("Pipeline de previsualización vacío")?;
        let ctx = &self.ctx;
        if kernel.reads_params {
            let buffer = self.params.as_ref().context("Falta UserParams")?;
            for (slot, (&value, param)) in values.iter().zip(&kernel.parameters).enumerate() {
                if value.to_bits() != self.uploaded[slot].to_bits() {
                    let mut view = ctx
                        .queue
                        .write_buffer_with(buffer, param.offset as u64, 4.try_into()?)
                        .context("Error al actualizar UserParams")?;
                    view.copy_from_slice(bytemuck::bytes_of(&value));
                    self.uploaded[slot] = value;
                }
            }
        }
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

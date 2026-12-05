//! Ejecución explícita sobre posiciones en espacio local. Todas las llamadas corren en un worker.
use crate::{GpuContext, budget::VramBudgeter};
use anyhow::{Context, Result, ensure};
use engine_wrangle::MAX_PARAMS;
use std::sync::{Arc, Weak};
use wgpu::{BufferUsages as Usage, util::DeviceExt};

#[derive(Clone, Copy, Default)]
pub struct SimulationTime {
    pub time: f32,
    pub dt: f32,
    pub frame: u32,
}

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
pub const MESH_BUDGET: u64 = 96 << 20;
pub const MAX_MESH_POINTS: usize = 1 << 20;

/// Instantánea inmutable, ya empaquetada con el stride del shader.
pub struct AnimationMesh(Vec<[f32; 4]>);

impl AnimationMesh {
    pub fn new(points: &[[f32; 3]]) -> Result<Self> {
        ensure!(
            (1..=MAX_MESH_POINTS).contains(&points.len()),
            "Tamaño de malla inválido"
        );
        let mut packed = Vec::new();
        packed.try_reserve_exact(points.len())?;
        for &[x, y, z] in points {
            ensure!(
                x.is_finite() && y.is_finite() && z.is_finite(),
                "Posición no finita"
            );
            packed.push([x, y, z, 0.0]);
        }
        Ok(Self(packed))
    }
}

enum Positions<'a> {
    InPlace(&'a mut [[f32; 3]]),
    Animation(&'a Arc<AnimationMesh>, &'a mut Vec<[f32; 3]>),
}

pub struct PointPreview {
    available_bytes: u64,
    budget: VramBudgeter,
    params: Option<wgpu::Buffer>,
    uploaded: [f32; MAX_PARAMS],
    ctx: GpuContext,
    sim: wgpu::Buffer,
    point: wgpu::Buffer,
    staging: wgpu::Buffer,
    animation_base: Option<(Weak<AnimationMesh>, wgpu::Buffer)>,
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
            usage: Usage::UNIFORM | Usage::COPY_DST,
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
            available_bytes,
            budget,
            params: None,
            uploaded: [0.0; MAX_PARAMS],
            ctx,
            sim,
            point,
            staging,
            animation_base: None,
            pipeline: None,
        })
    }

    async fn ensure_capacity(&mut self, count: usize) -> Result<()> {
        let device = &self.ctx.device;
        let limits = device.limits();
        ensure!(
            (count as u32).div_ceil(64) <= limits.max_compute_workgroups_per_dimension,
            "Demasiados grupos de trabajo para el adaptador"
        );
        let old_size = self.point.size();
        let capacity = count.next_power_of_two() as u64;
        if capacity * 16 <= old_size {
            return Ok(());
        }

        let mut budget = VramBudgeter::new(self.available_bytes);
        let limit = limits.max_buffer_size;
        budget.reserve(1, self.sim.size(), limit)?;
        if let Some(params) = &self.params {
            budget.reserve(1, params.size(), limit)?;
        }
        let size = budget.reserve(
            capacity,
            16,
            limit.min(u64::from(limits.max_storage_buffer_binding_size)),
        )?;
        budget.reserve(capacity, 16, limit)?;
        // Durante el cambio breve de buffers deben caber también los dos anteriores.
        let mut peak = budget;
        peak.reserve(1, old_size, limit)?;
        peak.reserve(1, old_size, limit)?;
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let point = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("suax mesh pt.pos"),
            size,
            usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("suax mesh readback"),
            size,
            usage: Usage::COPY_DST | Usage::MAP_READ,
            mapped_at_creation: false,
        });
        if let Some(error) = device.pop_error_scope().await {
            anyhow::bail!("{error}");
        }
        if let Some(pipeline) = &mut self.pipeline {
            pipeline.groups[1] = Self::position_group(device, &pipeline.compute, &point);
        }
        self.point = point;
        self.staging = staging;
        self.budget = budget;
        Ok(())
    }

    fn position_group(
        device: &wgpu::Device,
        pipeline: &wgpu::ComputePipeline,
        point: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("suax positions"),
            layout: &pipeline.get_bind_group_layout(1),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: point.as_entire_binding(),
            }],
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
        let groups = [
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("suax globals"),
                layout: &compute.get_bind_group_layout(0),
                entries: &globals,
            }),
            Self::position_group(device, &compute, &self.point),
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
        let mut point = [xyz];
        self.run_points(kernel, &mut point, values).await?;
        Ok(point[0])
    }

    pub async fn run_points(
        &mut self,
        kernel: &engine_wrangle::Kernel,
        points: &mut [[f32; 3]],
        values: &[f32],
    ) -> Result<()> {
        self.run_points_at(kernel, points, values, SimulationTime::default())
            .await
    }

    pub async fn run_points_at(
        &mut self,
        kernel: &engine_wrangle::Kernel,
        points: &mut [[f32; 3]],
        values: &[f32],
        clock: SimulationTime,
    ) -> Result<()> {
        self.dispatch(kernel, Positions::InPlace(points), values, clock)
            .await
    }

    pub async fn run_animation_at(
        &mut self,
        kernel: &engine_wrangle::Kernel,
        mesh: &Arc<AnimationMesh>,
        values: &[f32],
        clock: SimulationTime,
    ) -> Result<Vec<[f32; 3]>> {
        let mut result = Vec::new();
        result.try_reserve_exact(mesh.0.len())?;
        self.dispatch(
            kernel,
            Positions::Animation(mesh, &mut result),
            values,
            clock,
        )
        .await?;
        Ok(result)
    }

    async fn upload_positions(&mut self, positions: &Positions<'_>, bytes: u64) -> Result<()> {
        let ctx = &self.ctx;
        if let Positions::InPlace(points) = positions {
            let mut upload = ctx
                .queue
                .write_buffer_with(&self.point, 0, bytes.try_into()?)
                .context("Fallo al reservar staging para posiciones")?;
            for (dst, &[x, y, z]) in upload.chunks_exact_mut(16).zip(points.iter()) {
                dst.copy_from_slice(bytemuck::bytes_of(&[x, y, z, 0.0]));
            }
        } else if let Positions::Animation(mesh, _) = positions {
            if self.animation_base.is_some() {
                return Ok(());
            }
            // El presupuesto permanente cubre los buffers de trabajo. La
            // base se contabiliza aparte para no cobrarla en cada muestra.
            let mut peak = self.budget;
            peak.reserve(1, bytes, ctx.device.limits().max_buffer_size)?;
            ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("suax animation base"),
                size: bytes,
                usage: Usage::COPY_SRC | Usage::COPY_DST,
                mapped_at_creation: false,
            });
            if let Some(error) = ctx.device.pop_error_scope().await {
                anyhow::bail!("{error}");
            }
            let mut upload = ctx
                .queue
                .write_buffer_with(&buffer, 0, bytes.try_into()?)
                .context("Fallo al subir la base de animación")?;
            upload.copy_from_slice(bytemuck::cast_slice(&mesh.0));
            drop(upload);
            self.animation_base = Some((Arc::downgrade(mesh), buffer));
        }
        Ok(())
    }

    async fn dispatch(
        &mut self,
        kernel: &engine_wrangle::Kernel,
        positions: Positions<'_>,
        values: &[f32],
        clock: SimulationTime,
    ) -> Result<()> {
        ensure!(
            clock.time.is_finite() && clock.dt.is_finite() && clock.dt >= 0.0,
            "Tiempo de simulación inválido"
        );
        let count = match &positions {
            Positions::InPlace(points) => points.len(),
            Positions::Animation(mesh, _) => mesh.0.len(),
        };
        ensure!(
            (1..=MAX_MESH_POINTS).contains(&count),
            "La malla debe tener entre 1 y {MAX_MESH_POINTS} vértices"
        );
        ensure!(
            values.len() == kernel.parameters.len(),
            "Número de parámetros incorrecto"
        );
        for (param, &value) in kernel.parameters.iter().zip(values) {
            ensure!(param.accepts(value), "Valor inválido para {}", param.name);
        }
        if let Positions::InPlace(points) = &positions {
            ensure!(
                points.iter().flatten().all(|v| v.is_finite()),
                "Posición no finita"
            );
        }
        // La misma instantánea tiene el mismo tamaño. Para otra malla liberamos
        // la base antes de crecer los buffers o reservar un uniforme nuevo.
        let reuse = matches!((&positions, &self.animation_base),
            (Positions::Animation(mesh, _), Some((owner, _))) if std::ptr::eq(owner.as_ptr(), Arc::as_ptr(mesh)));
        if !reuse || (kernel.reads_params && self.params.is_none()) {
            self.animation_base = None;
        }
        self.ensure_capacity(count).await?;
        self.prepare(kernel).await?;
        let bytes = (count as u64) * 16;
        self.upload_positions(&positions, bytes).await?;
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
        let uniform = SimUniform {
            time: clock.time,
            dt: clock.dt,
            frame: clock.frame,
            count: count as u32,
        };
        ctx.queue
            .write_buffer(&self.sim, 0, bytemuck::bytes_of(&uniform));
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        if let Some((_, base)) = &self.animation_base {
            encoder.copy_buffer_to_buffer(base, 0, &self.point, 0, bytes);
        }
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&p.compute);
            for (i, group) in p.groups.iter().enumerate() {
                pass.set_bind_group(i as u32, group, &[]);
            }
            pass.dispatch_workgroups((count as u32).div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.point, 0, &self.staging, 0, bytes);
        let submission = ctx.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let slice = self.staging.slice(..bytes);
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        ctx.device
            .poll(wgpu::Maintain::WaitForSubmissionIndex(submission));
        rx.recv()??;
        let finite = {
            let view = slice.get_mapped_range();
            let decoded = view
                .chunks_exact(16)
                .map(|p| bytemuck::pod_read_unaligned::<[f32; 3]>(&p[..12]));
            let result: &[[f32; 3]] = match positions {
                Positions::InPlace(points) => {
                    for (xyz, value) in points.iter_mut().zip(decoded) {
                        *xyz = value;
                    }
                    points
                }
                Positions::Animation(_, out) => {
                    out.extend(decoded);
                    out
                }
            };
            result.iter().flatten().all(|v| v.is_finite())
        };
        self.staging.unmap();
        ensure!(finite, "Resultado fuera del rango de float");
        Ok(())
    }
}

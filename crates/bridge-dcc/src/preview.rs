use engine_render::preview::{MAX_MESH_POINTS, MESH_BUDGET, PointPreview, SimulationTime};
use engine_wrangle::{Kernel, MAX_PARAMS, compile};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::types::PyDict;
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Mutex},
    thread::JoinHandle,
};

#[pyclass]
#[derive(Default)]
pub struct PreviewEngine {
    state: Arc<Mutex<EngineState>>,
}

#[derive(Default)]
struct EngineState {
    gpu: Option<PointPreview>,
    compiled: Option<(String, Kernel)>,
}

type Control = (String, f32, Option<(f32, f32)>, f32);
type Outcome = Result<(Vec<[f32; 3]>, Vec<Control>), String>;

fn firewall<T>(f: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    catch_unwind(AssertUnwindSafe(f))
        .map_err(|_| PyRuntimeError::new_err("Fallo interno de blendfx"))?
}

#[pyclass]
pub struct PreviewJob {
    task: Option<JoinHandle<Outcome>>,
    controls: Vec<Control>,
}

impl PreviewJob {
    fn collect(&mut self) -> PyResult<Option<Vec<[f32; 3]>>> {
        let task = self
            .task
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("Trabajo finalizado"))?;
        if !task.is_finished() {
            return Ok(None);
        }
        let (points, controls) = self
            .task
            .take()
            .unwrap()
            .join()
            .map_err(|_| PyRuntimeError::new_err("Fallo del worker de blendfx"))?
            .map_err(PyRuntimeError::new_err)?;
        self.controls = controls;
        Ok(Some(points))
    }
}

#[pymethods]
impl PreviewJob {
    fn poll(&mut self) -> PyResult<Option<[f32; 3]>> {
        firewall(|| {
            self.collect()?
                .map(|points| {
                    if points.len() != 1 {
                        return Err(PyRuntimeError::new_err("Use poll_mesh para una malla"));
                    }
                    Ok(points[0])
                })
                .transpose()
        })
    }

    fn poll_mesh<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f32>>>> {
        firewall(|| {
            Ok(self
                .collect()?
                .map(|points| PyArray1::from_vec(py, points.into_flattened())))
        })
    }

    fn parameters(&self) -> PyResult<Vec<Control>> {
        firewall(|| Ok(self.controls.clone()))
    }
}

#[pymethods]
impl PreviewEngine {
    #[new]
    fn new() -> PyResult<Self> {
        firewall(|| Ok(Self::default()))
    }

    #[pyo3(signature = (source, point, overrides=None, schema_changed=false, timeline=None))]
    fn start_preview(
        &self,
        source: &str,
        point: [f32; 3],
        overrides: Option<&Bound<'_, PyDict>>,
        schema_changed: bool,
        timeline: Option<(f32, f32, u32)>,
    ) -> PyResult<PreviewJob> {
        firewall(|| self.spawn(source, vec![point], overrides, schema_changed, timeline))
    }

    #[pyo3(signature = (source, coordinates, overrides=None, schema_changed=false, timeline=None))]
    fn start_mesh(
        &self,
        source: &str,
        coordinates: PyReadonlyArray1<'_, f32>,
        overrides: Option<&Bound<'_, PyDict>>,
        schema_changed: bool,
        timeline: Option<(f32, f32, u32)>,
    ) -> PyResult<PreviewJob> {
        firewall(|| {
            let flat = coordinates.as_slice()?;
            if flat.is_empty() || flat.len() > MAX_MESH_POINTS * 3 || flat.len() % 3 != 0 {
                return Err(PyRuntimeError::new_err(
                    "Tamaño de coordenadas de malla inválido",
                ));
            }
            // Instantánea propiedad de Rust antes de salir del hilo de Blender.
            let points = bytemuck::cast_slice::<f32, [f32; 3]>(flat).to_vec();
            self.spawn(source, points, overrides, schema_changed, timeline)
        })
    }
}

impl PreviewEngine {
    fn spawn(
        &self,
        source: &str,
        mut points: Vec<[f32; 3]>,
        overrides: Option<&Bound<'_, PyDict>>,
        schema_changed: bool,
        timeline: Option<(f32, f32, u32)>,
    ) -> PyResult<PreviewJob> {
        let (time, dt, frame) = timeline.unwrap_or_default();
        let clock = SimulationTime { time, dt, frame };
        if source.len() > engine_wrangle::MAX_BYTES {
            return Err(PyRuntimeError::new_err("suax admite hasta 4096 bytes"));
        }
        let mut edits = Vec::<(String, f32)>::new();
        if let Some(overrides) = overrides {
            if overrides.len() > MAX_PARAMS {
                return Err(PyRuntimeError::new_err("Máximo 16 valores"));
            }
            for (key, value) in overrides {
                let name: &str = key.extract()?;
                let value: f32 = value.extract()?;
                if name.len() > engine_wrangle::MAX_BYTES || !value.is_finite() {
                    return Err(PyRuntimeError::new_err("Parámetro inválido"));
                }
                edits.push((name.to_owned(), value));
            }
        }
        let source = source.to_owned();
        let engine = Arc::clone(&self.state);
        let task = std::thread::Builder::new()
            .name("blendfx-preview".into())
            .spawn(move || {
                let mut state = engine
                    .try_lock()
                    .map_err(|_| "Motor ocupado o no disponible".to_owned())?;
                let EngineState { gpu, compiled } = &mut *state;
                if compiled.as_ref().is_none_or(|(text, _)| *text != source) {
                    let kernel = compile(&source).map_err(|e| e.to_string())?;
                    *compiled = Some((source, kernel));
                }
                let kernel = &compiled.as_ref().unwrap().1;
                let mut values: Vec<_> = kernel.parameters.iter().map(|p| p.default).collect();
                for (name, value) in edits {
                    match kernel.parameters.iter().position(|p| p.name == name) {
                        Some(i) if kernel.parameters[i].accepts(value) => values[i] = value,
                        _ if schema_changed => (), // Eliminado o fuera del nuevo rango: usar el nuevo valor inicial.
                        _ => return Err(format!("Valor o nombre inválido para {name}")),
                    }
                }
                pollster::block_on(async {
                    if gpu.is_none() {
                        *gpu = Some(PointPreview::new(MESH_BUDGET).await?);
                    }
                    gpu.as_mut()
                        .unwrap()
                        .run_points_at(kernel, &mut points, &values, clock)
                        .await
                })
                .map_err(|e| e.to_string())?;
                let controls = kernel
                    .parameters
                    .iter()
                    .zip(values)
                    .map(|(p, value)| (p.name.clone(), p.default, p.range, value))
                    .collect();
                Ok((points, controls))
            })?;
        Ok(PreviewJob {
            task: Some(task),
            controls: Vec::new(),
        })
    }
}

use engine_render::preview::{PREVIEW_BUDGET, PointPreview};
use engine_wrangle::{Kernel, MAX_PARAMS, compile};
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
type Outcome = Result<([f32; 3], Vec<Control>), String>;

fn firewall<T>(f: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    catch_unwind(AssertUnwindSafe(f))
        .map_err(|_| PyRuntimeError::new_err("Fallo interno de blendfx"))?
}

#[pyclass]
pub struct PreviewJob {
    task: Option<JoinHandle<Outcome>>,
    controls: Vec<Control>,
}

#[pymethods]
impl PreviewJob {
    fn poll(&mut self) -> PyResult<Option<[f32; 3]>> {
        firewall(|| {
            let task = self
                .task
                .as_ref()
                .ok_or_else(|| PyRuntimeError::new_err("Trabajo finalizado"))?;
            if !task.is_finished() {
                return Ok(None);
            }
            let (point, controls) = self
                .task
                .take()
                .unwrap()
                .join()
                .map_err(|_| PyRuntimeError::new_err("Fallo del worker de blendfx"))?
                .map_err(PyRuntimeError::new_err)?;
            self.controls = controls;
            Ok(Some(point))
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

    #[pyo3(signature = (source, point, overrides=None, schema_changed=false))]
    fn start_preview(
        &self,
        source: &str,
        point: [f32; 3],
        overrides: Option<&Bound<'_, PyDict>>,
        schema_changed: bool,
    ) -> PyResult<PreviewJob> {
        firewall(|| {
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
                    let point = pollster::block_on(async {
                        if gpu.is_none() {
                            *gpu = Some(PointPreview::new(PREVIEW_BUDGET).await?);
                        }
                        gpu.as_mut()
                            .unwrap()
                            .run_with_parameters(kernel, point, &values)
                            .await
                    })
                    .map_err(|e| e.to_string())?;
                    let controls = kernel
                        .parameters
                        .iter()
                        .zip(values)
                        .map(|(p, value)| (p.name.clone(), p.default, p.range, value))
                        .collect();
                    Ok((point, controls))
                })?;
            Ok(PreviewJob {
                task: Some(task),
                controls: Vec::new(),
            })
        })
    }
}

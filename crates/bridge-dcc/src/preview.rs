use engine_render::preview::PointPreview;
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Mutex},
    thread::JoinHandle,
};

#[pyclass]
#[derive(Default)]
pub struct PreviewEngine {
    state: Arc<Mutex<Option<PointPreview>>>,
}

type Outcome = Result<[f32; 3], String>;

fn firewall<T>(f: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    catch_unwind(AssertUnwindSafe(f))
        .map_err(|_| PyRuntimeError::new_err("Fallo interno de blendfx"))?
}

#[pyclass]
pub struct PreviewJob {
    task: Option<JoinHandle<Outcome>>,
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
            self.task
                .take()
                .unwrap()
                .join()
                .map_err(|_| PyRuntimeError::new_err("Fallo del worker de blendfx"))?
                .map(Some)
                .map_err(PyRuntimeError::new_err)
        })
    }
}

#[pymethods]
impl PreviewEngine {
    #[new]
    fn new() -> PyResult<Self> {
        firewall(|| Ok(Self::default()))
    }

    fn start_preview(&self, source: &str, point: [f32; 3]) -> PyResult<PreviewJob> {
        firewall(|| {
            if source.len() > engine_wrangle::MAX_BYTES {
                return Err(PyRuntimeError::new_err("suax admite hasta 4096 bytes"));
            }
            let source = source.to_owned();
            let engine = Arc::clone(&self.state);
            let task = std::thread::Builder::new()
                .name("blendfx-preview".into())
                .spawn(move || {
                    let mut state = engine
                        .try_lock()
                        .map_err(|_| "Motor ocupado o no disponible".to_owned())?;
                    let kernel = engine_wrangle::compile(&source).map_err(|e| e.to_string())?;
                    pollster::block_on(async {
                        if state.is_none() {
                            // Presupuesto fijo de la prueba, en bytes; tres buffers de 16 B.
                            *state = Some(PointPreview::new(64).await.map_err(|e| e.to_string())?);
                        }
                        state
                            .as_mut()
                            .unwrap()
                            .run(&kernel, point)
                            .await
                            .map_err(|e| e.to_string())
                    })
                })?;
            Ok(PreviewJob { task: Some(task) })
        })
    }
}

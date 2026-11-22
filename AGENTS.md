# AGENTS.md — Constitución de Ingeniería y Disciplina de Silicio

## Misión del Proyecto
Construir un núcleo de renderizado 3D GPU-Driven en **Rust + wgpu + WGSL** capaz de escalar hacia visualización arquitectónica fotorrealista (estilo D5 Render) y modelado técnico CAD/BIM (estilo SketchUp/Blender), con puente Zero-Copy en Python (`PyO3`) para Blender e IngeTrazo.

## Documentación de Referencia Obligatoria
Antes de diseñar cualquier subsistema nuevo, consulta los documentos en `/docs`:
- `docs/01_BIBLIOGRAFIA_SILICIO.md`: Fundamentos de memoria, curvas de Morton y arquitectura de GPU.
- `docs/02_ARCHITECTURE.md`: Diseño modular del Render Graph (Modo Trabajo vs. Modo Realista).
- `docs/03_DEEP_RESEARCH_WGPU.md`: Especificaciones de GPU-Driven, Bindless, Radiance Cascades y PyO3 Zero-Copy.

## Reglas Inquebrantables de Rendimiento (Hardware & GPU)
1. **GPU-Driven First:** Toda geometría estática/dinámica debe consolidarse en un `GlobalVertexBuffer` y `GlobalIndexBuffer`. El descarte de primitivas (Frustum Culling) se ejecuta en Compute Shaders generando comandos de 20 bytes (`DrawIndexedIndirectArgs`) consumidos por `multi_draw_indexed_indirect_count` (prohibido hacer `readback` del conteo a CPU).
2. **Inmutabilidad de Pipelines:** Prohibido crear `RenderPipeline` o `ComputePipeline` dentro del bucle de renderizado. Todos deben precompilarse y gestionarse en una caché inmutable.
3. **Alineación Binaria Estricta (WGSL 16-byte rule):** Toda estructura compartida entre CPU y GPU (`uniform` o `storage`) debe usar `#[repr(C)]`, derivar `bytemuck::Pod` y `bytemuck::Zeroable`, y respetar la alineación a 16 bytes con `_padding` explícito.
4. **Cero Asignaciones en el Hot-Loop:** Prohibido usar `Vec::new()`, `.clone()` o asignaciones en el heap dentro de las funciones `update()` y `render()`. Reutilizar buffers preasignados.
5. **Reverse-Z Obligatorio:** Todas las cámaras y matrices de proyección deben usar Reverse-Z (plano cercano en `1.0`, plano lejano en `0.0`) con `wgpu::CompareFunction::Greater` y formato `Depth32Float` para evitar Z-fighting en escalas arquitectónicas/BIM.
6. **Jerarquía Fija de BindGroups:**
   - `@group(0)`: Datos globales de cámara, frustum y tiempo (1 actualización por frame).
   - `@group(1)`: Entorno, luces y samplers.
   - `@group(2)`: Descriptores de materiales PBR y arreglos Bindless (`binding_array<texture_2d<f32>>` segregados por formato/compresión).
   - `@group(3)`: Datos por instancia (`StorageBuffer` indexado vía `@builtin(instance_index)`).
7. **Transferencias Zero-Copy:** Para subir geometría masiva a VRAM desde CPU o desde el puente `PyO3` (`rust-numpy`), usar `Queue::write_buffer_with` para escribir directamente en la memoria mapeada del driver sin crear buffers intermedios (`Vec<u8>`).
8. **Desacoplamiento Estricto:** `engine-render` jamás debe depender de `winit`, `egui`, `pyo3` ni lógica BIM.

## Protocolo de Verificación para Agentes
- Antes de marcar cualquier tarea como completada, ejecuta `cargo check --workspace` y `cargo clippy --workspace`.
- Todos los shaders WGSL deben validarse contra `naga` (o compilación de pipeline en tests) verificando que no existan errores de alineación o indexación no uniforme inválida.
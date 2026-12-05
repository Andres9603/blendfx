# blendfx

Addon de Blender con un motor Rust/wgpu y **suax**, un lenguaje de kernels para efectos visuales. El nombre de suax viene de Sua, de la mitología colombiana, y la x de VFX y *expression*.

## Probar el primer nodo

1. Instala el ZIP de tu plataforma desde **Preferencias → Obtener extensiones → menú → Instalar desde disco** en Blender 4.3 o posterior.
2. Cambia un área al editor de nodos **blendfx** y pulsa **Nuevo** en la cabecera. También puedes buscar **Crear grafo blendfx** con F3 desde un editor de nodos.
3. El grafo incluye **suax · Punto**. Deja el punto inicial en el origen y pulsa **Probar punto**. El ejemplo suma una unidad en Y y devuelve (0, 1, 0).
4. Abre el bloque de texto del nodo en el editor de texto de Blender. Edita el kernel y vuelve a probar.

```go
// Desplazar un punto y ajustar su altura
pt.pos += vec3(1, 2, 3)
pt.pos -= vec3(0, 0, 1)
```

Esta versión admite asignaciones `=`, `+=` y `-=` sobre `pt.pos`, constructores `vec3` con uno o tres literales finitos, comentarios de línea y sentencias separadas por salto de línea o punto y coma. Una prueba despacha un kernel WGSL sobre un punto y devuelve su posición al nodo. Los errores de sintaxis indican la línea y conservan el último resultado. Los parámetros, otros atributos, los grafos de simulación y los dominios volumétricos pertenecen a fases posteriores.

## Compilar para Blender

Necesitas Rust (edición 2024), Python 3.11 o posterior, un entorno nativo de compilación para tu plataforma y un adaptador compatible con wgpu. Desde la raíz, compila `cargo build --locked --release -p bridge-dcc`. El empaquetador incluye la biblioteca de la plataforma actual y genera un ZIP en `dist/`.

```sh
# Linux
python tools/package_addon.py target/release/libblendfx_bridge.so
# Windows
python tools/package_addon.py target/release/blendfx_bridge.dll
# macOS
python tools/package_addon.py target/release/libblendfx_bridge.dylib
```

Para probar el mismo camino sin abrir Blender:

```sh
echo 'pt.pos += vec3(0, 1, 0)' | cargo run -p app-studio --example suax_point
cargo test -p engine-wrangle -p engine-render
```

Con la extensión instalada y activada en el repositorio local predeterminado de Blender, ejecuta `blender -b --python-exit-code 1 --python tests/blender_preview.py`.

## Memoria y ejecución

Rust compila y ejecuta en un worker. Un timer de Blender recoge el resultado en el hilo principal. La vista previa reutiliza dispositivo, buffers y pipeline para el mismo WGSL. El kernel enlaza solo el uniforme y la posición, verifica el índice y escribe la posición una vez. El lenguaje de esta entrega admite hasta 4096 bytes y 64 sentencias de coste fijo.

El presupuesto comprueba productos, límites del dispositivo y consumo acumulado antes de asignar los buffers de datos. Para la vista previa se permiten 48 bytes de 64 configurados. Los megabuffers del visor tienen un presupuesto separado de 256 MiB. Son presupuestos lógicos de esos conjuntos de buffers. Medir la VRAM libre del sistema y contabilizar texturas, recursos internos del driver y solvers queda pendiente.

La arquitectura objetivo y la especificación completa de suax se encuentran en [Arquitectura de blendfx](docs/ARQUITECTURA_v0.1.txt) y [suax v0.1](docs/SUAX_SPEC_v0.1.txt).

## Licencia

El código se distribuye bajo MIT o Apache-2.0, a elección de quien lo utilice. Véanse [LICENSE-MIT](LICENSE-MIT) y [LICENSE-APACHE](LICENSE-APACHE).

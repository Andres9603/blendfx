# blendfx

Addon de Blender con un motor Rust/wgpu y **suax**, un lenguaje de kernels para efectos visuales. El nombre de suax viene de Sua, de la mitología colombiana, y la x de VFX y *expression*.

## Probar el primer nodo

1. Instala el ZIP de tu plataforma desde **Preferencias → Obtener extensiones → menú → Instalar desde disco** en Blender 4.3 o posterior.
2. Cambia un área al editor de nodos **blendfx** y pulsa **Nuevo** en la cabecera. También puedes buscar **Crear grafo blendfx** con F3 desde un editor de nodos.
3. El grafo incluye **suax · Punto**. Deja el punto inicial en el origen y pulsa **Probar punto**. El ejemplo suma una unidad en Y y devuelve (0, 1, 0). Aparece el deslizador **altura**. Cámbialo a 4 y vuelve a pulsar **Probar punto** para obtener (0, 4, 0).
4. Abre el bloque de texto del nodo en el editor de texto de Blender. Edita el kernel y vuelve a probar.

```go
param altura float = 1 [0..10]
pt.pos += vec3(0, 1, 0) * altura
```

En esta entrega puedes declarar hasta 16 parámetros `float` antes de las operaciones. Cada declaración admite un valor inicial finito y un intervalo inclusivo opcional. Al pulsar **Probar punto**, el nodo genera los controles en orden de declaración. Un parámetro sin rango aparece como campo numérico. Puedes usar sus nombres dentro de `vec3(…)` o como factor del vector. El nodo admite `=`, `+=` y `-=` sobre `pt.pos`, constructores de uno o tres componentes, comentarios de línea y sentencias separadas por salto de línea o punto y coma.

Los valores se guardan en el nodo. Tras editar el script, el nodo conserva por nombre los ajustes compatibles con el nuevo rango; adopta el nuevo valor inicial si un ajuste ya queda fuera de rango. Un script o valor inválido conserva el último resultado válido. Los grafos de simulación y el dominio volumétrico pertenecen a fases posteriores.

## Aplicar suax a una malla

Selecciona la malla en modo Objeto y pulsa **Crear copia de la malla activa** en el nodo. El resultado aparece como un objeto con el sufijo **· blendfx** en la colección raíz de la escena, en la posición de la fuente. El botón captura la geometría evaluada en el fotograma actual, incluidos los modificadores, y conserva la topología, las capas de datos y los materiales en una malla estática. Las coordenadas del kernel son locales al objeto.

Para curvar una cuadrícula plana, lee sus componentes por vértice:

```go
pt.pos += vec3(0, 0, pt.pos.x) * pt.pos.y
```

![Cuadrícula y copia deformada en Blender](docs/malla-suax.png)

El resultado tiene altura `z + x*y`. Los cambios posteriores en el script o en la fuente se aplican al crear otra copia. El bake admite entre 1 y 1.048.576 vértices evaluados. El motor despacha grupos de 64 hilos y lee el resultado una vez. Blender captura y publica los datos en el hilo principal; el worker recibe un bloque de coordenadas propio.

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

Con la extensión instalada y activada en el repositorio local predeterminado de Blender, ejecuta `blender -b --python-exit-code 1 --python tests/blender_preview.py` y `blender -b --python-exit-code 1 --python tests/blender_mesh.py`.

## Memoria y ejecución

Rust compila y ejecuta en un worker. Un timer de Blender recoge el resultado en el hilo principal. La vista previa reutiliza dispositivo, buffers y pipeline para el mismo WGSL. Al ajustar un control, el motor reutiliza el script compilado y actualiza los escalares modificados en escrituras de 4 bytes. El kernel enlaza `UserParams` en el grupo 0, binding 1, cuando lee un parámetro. Usa un uniforme de simulación y un buffer de posición, verifica el índice y escribe la posición una vez. El lenguaje de esta entrega admite hasta 4096 bytes y 64 sentencias de coste fijo.

El presupuesto comprueba productos, límites del dispositivo y consumo acumulado antes de asignar los buffers de datos. La vista previa reserva 48 bytes para simulación, posición y lectura. Al usar parámetros por primera vez reserva otros 64 bytes para el uniforme. El ejemplo nativo de un punto tiene un presupuesto de 160 bytes. El addon comparte esos recursos con el bake bajo un presupuesto de 96 MiB. Sus dos buffers de posiciones crecen a la siguiente potencia de dos bajo demanda, hasta 16 MiB cada uno, y se reutilizan entre ejecuciones. Los megabuffers del visor tienen un presupuesto separado de 256 MiB. Son presupuestos lógicos de esos conjuntos de buffers. Medir la VRAM libre del sistema y contabilizar texturas, recursos internos del driver y solvers queda pendiente.

La arquitectura objetivo y la especificación completa de suax se encuentran en [Arquitectura de blendfx](docs/ARQUITECTURA_v0.1.txt) y [suax v0.1](docs/SUAX_SPEC_v0.1.txt).

## Licencia

El código se distribuye bajo MIT o Apache-2.0, a elección de quien lo utilice. Véanse [LICENSE-MIT](LICENSE-MIT) y [LICENSE-APACHE](LICENSE-APACHE).

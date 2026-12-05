# blendfx

Addon de Blender con un motor Rust/wgpu y **suax**, un lenguaje de kernels para efectos visuales. El nombre de suax viene de Sua, de la mitología colombiana, y la x de VFX y *expression*.

## Instalar en Windows x64

En Blender 4.3 o posterior abre **Editar → Preferencias → Obtener extensiones**. En el menú de la esquina superior derecha elige **Instalar desde disco**, selecciona `blendfx-0.7.1-windows-x64.zip` completo y activa **blendfx**. El ZIP incluye el puente de Python de 64 bits (`blendfx_bridge.pyd`). El cálculo necesita un adaptador compatible con wgpu.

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

## Crear una onda

En el editor de texto abre el ejemplo y selecciónalo como script del nodo. En una cuadrícula subdividida, pulsa **Crear copia de la malla activa**. El control **amplitud** cambia la altura, **frecuencia** define la frecuencia angular en radianes por unidad y **fase** desplaza la onda. [Script completo](examples/onda.suax)

```go
param amplitud float = 0.5 [0..3]
param frecuencia float = 2 [0..12]
param fase float = 0 [-6.283185..6.283185]
pt.pos += vec3(0, 0, math.sin(pt.pos.x * frecuencia + fase)) * amplitud
```

Los componentes de `vec3` admiten las operaciones escalares `+`, `-`, `*` y `/`, paréntesis y las funciones `math.sin` y `math.cos` con argumentos en radianes. Para usar una expresión compuesta como factor de todo el vector, escríbela entre paréntesis.

## Probar la onda en distintos fotogramas

1. Selecciona una cuadrícula subdividida y pulsa **Cargar onda temporal** en el nodo **suax · Punto**. El ejemplo viene en el ZIP y se abre como un texto editable.
2. Elige un fotograma y pulsa **Crear copia de la malla activa**. Mueve el cursor de tiempo, mantén seleccionada la cuadrícula de origen y crea otra copia. Cada copia guarda la forma de la onda en el instante en que pulsaste el botón.
3. Ajusta **velocidad** para cambiar la rapidez del desplazamiento en radianes por segundo. Un valor negativo invierte el sentido. [Ver el script](examples/onda_temporal.suax)

![Onda temporal sobre una cuadrícula, calculada en 24 fotogramas con blendfx](docs/onda-temporal.gif)

| Variable de solo lectura | Valor en Blender |
| --- | --- |
| `sim.time` | Tiempo en segundos desde el fotograma 0, incluido el subfotograma. Admite tiempos negativos. |
| `sim.dt` | Duración de un fotograma en segundos, calculada como `fps_base / fps`. |
| `sim.frame` | Fotograma entero actual. Los fotogramas negativos se representan como 0 porque el campo es de tipo `uint`. |
| `sim.index` | Índice del vértice en la malla evaluada, empezando en 0. En **Probar punto** vale 0. |
| `sim.count` | Cantidad de vértices evaluados. En **Probar punto** vale 1. |

Las expresiones escalares del nodo convierten los tres enteros a `float` al usarlos en cálculos. Los cambios de fotograma reutilizan el mismo shader.

## Reproducir la onda en la línea de tiempo

Abre la escena de ejemplo y pulsa **Reproducir**. Contiene dos segundos de onda a 24 fps. Blender puede reproducir las claves de forma guardadas incluso con la extensión desactivada. [Descargar la escena](examples/onda_animada.blend)

1. Para crear tu propia animación, selecciona la malla de origen en modo Objeto. Pulsa **Cargar onda temporal** o selecciona tu script en el nodo.
2. Pulsa **Crear copia animada**, indica el primer y el último fotograma y confirma. El intervalo inicial corresponde al rango de previsualización si está activo, o al rango de la escena. Durante el cálculo puedes usar **Cancelar animación**.
3. Al terminar aparece un solo objeto con el sufijo **· blendfx animada**. Oculta la fuente si ambas superficies se superponen. Reproduce la línea de tiempo y guarda el archivo `.blend`.

El nodo captura al inicio la malla evaluada, su transformación, el script, los controles y los FPS. Aplica cada muestra de `suax` a esas mismas coordenadas y varía el tiempo por fotograma. La copia usa una clave de forma absoluta por muestra e interpolación lineal entre muestras. Mantiene la primera y la última forma fuera del intervalo.

Cada copia admite de 2 a 250 fotogramas y hasta 64 MiB de coordenadas de claves (`12 × vértices × fotogramas` bytes). Si la malla supera ese presupuesto, el nodo indica cuántos fotogramas caben. Blender necesita memoria adicional para la malla base y el cálculo en curso.

## Animar un relieve con ruido 3D

Selecciona una cuadrícula subdividida y pulsa **Cargar relieve con ruido** en el nodo. Usa **Probar punto** para mostrar los tres controles. **Amplitud** regula la altura, **escala** aumenta el detalle espacial al subirla y **velocidad** determina cuánto cambia la superficie por segundo. Con velocidad cero el relieve queda fijo. Pulsa **Crear copia animada** para guardar el intervalo elegido. [Abrir el script](examples/relieve.suax) · [Descargar la escena de 48 fotogramas](examples/relieve_animado.blend)

![Relieve de ruido simplex animado en Blender](docs/relieve-animado.gif)

`noise.simplex3` devuelve un escalar entre −1 y 1 para una coordenada 3D. Acepta `pt.pos` o un constructor `vec3(…)`, opcionalmente multiplicado por un escalar. Por ejemplo, `noise.simplex3(pt.pos * escala)` toma una muestra en el espacio local del objeto. El ejemplo animado usa X e Y para recorrer el plano y el tiempo para recorrer la tercera dimensión del campo.

El campo se repite cada 3072 unidades en cada eje de muestreo. Cada llamada evalúa cuatro esquinas en el shader. El compilador incorpora esa función únicamente cuando el script la usa y admite hasta ocho llamadas por kernel.

## Compilar para Blender

Necesitas Rust (edición 2024), Python 3.11 o posterior, un entorno nativo de compilación para tu plataforma y un adaptador compatible con wgpu. Desde la raíz, compila `cargo build --locked --release -p bridge-dcc`. Para Windows nativo usa la cadena de herramientas Rust MSVC de 64 bits y Visual Studio Build Tools con C++. El empaquetador detecta la arquitectura de los DLL de Windows desde su cabecera PE y genera un ZIP en `dist/`.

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

Con la extensión instalada y activada en el repositorio local predeterminado de Blender, puedes ejecutar las pruebas de punto, malla, animación y ruido con estos comandos.

```sh
blender -b --python-exit-code 1 --python tests/blender_preview.py
blender -b --python-exit-code 1 --python tests/blender_mesh.py
blender -b --python-exit-code 1 --python tests/blender_animation.py
blender -b --python-exit-code 1 --python tests/blender_noise.py
```

## Memoria y ejecución

Rust compila y ejecuta en un worker. Un timer de Blender recoge el resultado en el hilo principal. La vista previa reutiliza dispositivo, buffers y pipeline para el mismo WGSL. Al ajustar un control, el motor reutiliza el script compilado y actualiza los escalares modificados en escrituras de 4 bytes. El kernel enlaza `UserParams` en el grupo 0, binding 1, cuando lee un parámetro. Usa un uniforme de simulación y un buffer de posición, verifica el índice y escribe la posición una vez. El lenguaje de esta entrega admite hasta 4096 bytes y 64 sentencias de coste fijo.

La copia animada valida y empaqueta las posiciones de origen una vez. El motor conserva una sola base de animación en la GPU y la copia al buffer de trabajo antes de cada fotograma. La escena recibe las coordenadas calculadas para cada clave de forma. La base ocupa 16 bytes por vértice dentro del presupuesto de 96 MiB y se descarta al procesar otra malla.

El presupuesto comprueba productos, límites del dispositivo y consumo acumulado antes de asignar los buffers de datos. La vista previa reserva 48 bytes para simulación, posición y lectura. Al usar parámetros por primera vez reserva otros 64 bytes para el uniforme. El ejemplo nativo de un punto tiene un presupuesto de 160 bytes. El addon comparte esos recursos con el bake bajo un presupuesto de 96 MiB. Sus dos buffers de posiciones crecen a la siguiente potencia de dos bajo demanda, hasta 16 MiB cada uno, y se reutilizan entre ejecuciones. Los megabuffers del visor tienen un presupuesto separado de 256 MiB. Son presupuestos lógicos de esos conjuntos de buffers. Medir la VRAM libre del sistema y contabilizar texturas, recursos internos del driver y solvers queda pendiente.

La arquitectura objetivo y la especificación completa de suax se encuentran en [Arquitectura de blendfx](docs/ARQUITECTURA_v0.1.txt) y [suax v0.1](docs/SUAX_SPEC_v0.1.txt).

## Licencia

El código se distribuye bajo MIT o Apache-2.0, a elección de quien lo utilice. Véanse [LICENSE-MIT](LICENSE-MIT) y [LICENSE-APACHE](LICENSE-APACHE).

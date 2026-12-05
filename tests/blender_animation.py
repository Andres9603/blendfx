"""Prueba de la copia animada desde los operadores de la extensión instalada."""
import importlib
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np

addon = importlib.import_module("bl_ext.user_default.blendfx")
scene = bpy.context.scene
scene.render.fps = 24
scene.render.fps_base = 1.001
dt = scene.render.fps_base / scene.render.fps
scene.frame_set(2, subframe=0.25)
bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8)
source = bpy.context.object
source.location.x = 1.5
area = bpy.context.screen.areas[0]
area.type = "NODE_EDITOR"
with bpy.context.temp_override(area=area):
    assert bpy.ops.blendfx.new_graph() == {"FINISHED"}
    node = area.spaces.active.node_tree.nodes[0]
with bpy.context.temp_override(area=area, blendfx_node=node):
    assert bpy.ops.blendfx.load_wave() == {"FINISHED"}


def start(first, last):
    with bpy.context.temp_override(area=area, blendfx_node=node):
        assert bpy.ops.blendfx.bake_animation(first=first, last=last) == {"FINISHED"}
    bpy.app.timers.unregister(addon._poll)


def poll_until(done):
    deadline = time.monotonic() + 30
    while not done():
        addon._poll()
        assert time.monotonic() < deadline
        time.sleep(0.002)


def counts():
    return tuple(len(ids) for ids in (bpy.data.objects, bpy.data.meshes, bpy.data.shape_keys, bpy.data.actions))


def positions(mesh):
    data = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", data)
    return data.reshape(-1, 3)


def wave(coords, frame):
    result = coords.copy()
    result[:, 2] += 0.5 * np.sin(coords[:, 0] * 2 - frame * dt * 3)
    return result


coords = positions(source.data)
baseline = counts()
start(-2, 4)
poll_until(lambda: addon._pending is None or addon._pending[3].frame == 0)
assert addon._pending is not None, node.message
assert len(scene.objects) == baseline[0]
with bpy.context.temp_override(area=area, blendfx_node=node):
    assert bpy.ops.blendfx.cancel_animation() == {"FINISHED"}
poll_until(lambda: addon._pending is None)
assert counts() == baseline and "cancelada" in node.message

# Un fallo al iniciar el segundo fotograma descarta las claves ya escritas.
start(-2, 4)
original_start = addon.AnimationBake.start_sample
def fail_next_sample(self):
    raise RuntimeError("fallo de muestra")
try:
    addon.AnimationBake.start_sample = fail_next_sample
    poll_until(lambda: addon._pending is None)
finally:
    addon.AnimationBake.start_sample = original_start
assert counts() == baseline and "fallo de muestra" in node.message

# Los límites se comprueban antes de crear la malla temporal.
large = bpy.data.meshes.new("Prueba de presupuesto")
large.vertices.add(23_000)
large_obj = bpy.data.objects.new("Prueba de presupuesto", large)
scene.collection.objects.link(large_obj)
bpy.context.view_layer.objects.active = large_obj
bpy.context.view_layer.update()
for first, last in [(3, 2), (1, 251), (1, 250)]:
    before = counts()
    try:
        with bpy.context.temp_override(area=area, blendfx_node=node):
            bpy.ops.blendfx.bake_animation(first=first, last=last)
    except RuntimeError:
        pass  # Blender propaga report(ERROR) al invocar desde Python.
    assert addon._pending is None and counts() == before and node.message
bpy.context.view_layer.objects.active = source
bpy.data.objects.remove(large_obj, do_unlink=True)
bpy.data.meshes.remove(large)

start(-2, 4)
# Cambiar la selección y el texto durante el cálculo mantiene la captura original.
bpy.context.view_layer.objects.active = None
node.source.from_string("pt.pos = vec3(42)")
poll_until(lambda: addon._pending is None)
assert not node.use_custom_color and counts() == tuple(x + 1 for x in baseline), node.message
assert scene.frame_current == 2 and scene.frame_subframe == 0.25
animated = bpy.data.objects[source.name + " · blendfx animada"]
assert animated.matrix_world == source.matrix_world and not animated.data.shape_keys.use_relative
assert len(animated.data.shape_keys.key_blocks) == 7
bpy.context.view_layer.update()
current = animated.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
np.testing.assert_allclose(positions(current), 0.75 * wave(coords, 2) + 0.25 * wave(coords, 3), atol=2e-5)
np.testing.assert_array_equal(positions(source.data), coords)
name = animated.name
with tempfile.TemporaryDirectory() as directory:
    path = str(Path(directory) / "animacion.blend")
    assert bpy.ops.wm.save_as_mainfile(filepath=path) == {"FINISHED"}
    assert bpy.ops.wm.open_mainfile(filepath=path) == {"FINISHED"}
    scene = bpy.context.scene
    animated = bpy.data.objects[name]
    for frame, subframe in [(3, 0.0), (-2, 0.0), (0, 0.5), (4, 0.0), (9, 0.0), (-5, 0.0)]:
        scene.frame_set(frame, subframe=subframe)
        mesh = animated.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        left = max(-2, min(frame, 4))
        right = max(-2, min(frame + 1, 4))
        expected = (1 - subframe) * wave(coords, left) + subframe * wave(coords, right)
        np.testing.assert_allclose(positions(mesh), expected, atol=2e-5)
print("blendfx OK: cancelación, error parcial, límites, 7 claves, subfotogramas y reproducción del .blend reabierto")

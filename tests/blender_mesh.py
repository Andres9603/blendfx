"""Prueba de bake con una extensión instalada y un adaptador wgpu."""
import importlib
import time

import bpy
import numpy as np

addon = importlib.import_module("bl_ext.user_default.blendfx")
area = bpy.context.screen.areas[0]
area.type = "NODE_EDITOR"
with bpy.context.temp_override(area=area):
    assert bpy.ops.blendfx.new_graph() == {"FINISHED"}
    node = area.spaces.active.node_tree.nodes[0]


def active(obj):
    bpy.context.view_layer.objects.active = obj
    bpy.context.view_layer.update()


def start():
    with bpy.context.temp_override(area=area, blendfx_node=node):
        assert bpy.ops.blendfx.bake_mesh() == {"FINISHED"}


def finish():
    bpy.app.timers.unregister(addon._poll)
    deadline = time.monotonic() + 60
    while addon._poll() is not None:
        assert time.monotonic() < deadline
        time.sleep(0.01)


def positions(mesh):
    xyz = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", xyz)
    return xyz.reshape(-1, 3)


mesh = bpy.data.meshes.new("Entrada")
mesh.from_pydata([(i, i % 3, i % 5) for i in range(65)], [(5, 6)], [(0, 1, 2, 3)])
mesh.uv_layers.new(name="UV de prueba")
mesh.materials.append(bpy.data.materials.new("Base"))
obj = bpy.data.objects.new("Fuente", mesh)
bpy.context.scene.collection.objects.link(obj)
obj.material_slots[0].link = "OBJECT"
obj.material_slots[0].material = bpy.data.materials.new("Objeto")
obj.location = (3, 2, -1)
obj.scale = (2, 3, 1)
mod = obj.modifiers.new("Dos copias", "ARRAY")
mod.count = 2
active(obj)
original = positions(mesh)
evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
expected = positions(evaluated)
assert len(expected) == 130
counts = len(evaluated.edges), len(evaluated.polygons)
before = set(bpy.data.objects.keys())
start()
# Cambiar la fuente tras lanzar el worker comprueba el aislamiento de la instantánea.
mesh.vertices[0].co.x = -30
finish()
added = set(bpy.data.objects.keys()) - before
assert len(added) == 1, node.message
copy = bpy.data.objects[added.pop()]
np.testing.assert_allclose(positions(copy.data), expected + (0, 1, 0))
assert counts == (len(copy.data.edges), len(copy.data.polygons))
assert "UV de prueba" in copy.data.uv_layers
assert copy.data.materials[0] == obj.material_slots[0].material
assert not copy.modifiers and copy.matrix_world == obj.matrix_world
np.testing.assert_equal(positions(mesh)[1:], original[1:])
assert mesh.vertices[0].co.x == -30 and node.controls["altura"]["value"] == 1

# Error en el compilador y cancelación antes de publicar: no dejan objetos ni mallas huérfanas.
baseline = len(bpy.data.objects), len(bpy.data.meshes)
node.source.from_string("pt.pos = vec3(unknown)")
start()
finish()
assert "línea 1" in node.message, node.message
assert (len(bpy.data.objects), len(bpy.data.meshes)) == baseline
node.source.from_string("pt.pos += vec3(0, pt.pos.x, 0)")
start()
addon._reset_job()
assert (len(bpy.data.objects), len(bpy.data.meshes)) == baseline
assert not bpy.app.timers.is_registered(addon._poll)

# Un millón de vértices con resultados comprobados en todo el dominio.
count = 1_000_003
large = bpy.data.meshes.new("Un millón")
large.vertices.add(count)
input_xyz = np.arange(count * 3, dtype=np.float32).reshape(count, 3)
large.vertices.foreach_set("co", input_xyz.ravel())
large.update()
cloud = bpy.data.objects.new("Nube", large)
bpy.context.scene.collection.objects.link(cloud)
# Compartir el pipeline con una ejecución de un punto fuerza a renovar el bind group
# de posiciones cuando crece el buffer, sin cambiar el script.
with bpy.context.temp_override(area=area, blendfx_node=node):
    assert bpy.ops.blendfx.preview_point() == {"FINISHED"}
finish()
assert not node.use_custom_color, node.message
active(cloud)
start()
finish()
output = bpy.data.objects.get("Nube · blendfx")
assert output, node.message
expected_xyz = input_xyz.copy()
expected_xyz[:, 1] += input_xyz[:, 0]
np.testing.assert_array_equal(positions(output.data), expected_xyz)
np.testing.assert_array_equal(positions(large), input_xyz)
node.point = (3, 5, 8)
with bpy.context.temp_override(area=area, blendfx_node=node):
    assert bpy.ops.blendfx.preview_point() == {"FINISHED"}
finish()
assert tuple(node.result) == (3, 8, 8), node.message
print("blendfx OK: 130 vértices evaluados, atributos, material, transformación, recuperación y 1.000.003 vértices")

# Ejemplo distribuido: cotejar cada vértice de la copia con la onda analítica.
from pathlib import Path
active(obj)
node.source.from_string((Path(__file__).resolve().parents[1] / "examples" / "onda.suax").read_text(encoding="utf-8"))
base_xyz = positions(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data)
for phase in (0.0, 1.5):
    if phase:
        node.controls["fase"]["value"] = phase
    before = set(bpy.data.objects.keys())
    start()
    finish()
    new_objects = set(bpy.data.objects.keys()) - before
    assert len(new_objects) == 1, node.message
    result_xyz = positions(bpy.data.objects[new_objects.pop()].data)
    wave_xyz = base_xyz.copy()
    wave_xyz[:, 2] += 0.5 * np.sin(base_xyz[:, 0] * 2 + phase)
    np.testing.assert_allclose(result_xyz, wave_xyz, atol=2e-5, rtol=1e-5)
print("blendfx OK: onda en malla con dos valores de fase")

scene = bpy.context.scene
scene.render.fps = 30
scene.render.fps_base = 1.001
step = scene.render.fps_base / scene.render.fps
old_source = node.source
old_code = old_source.as_string()
with bpy.context.temp_override(area=area, blendfx_node=node):
    assert bpy.ops.blendfx.load_wave() == {"FINISHED"}
assert node.source != old_source and old_source.as_string() == old_code
for frame, subframe in [(30, 0.5), (5, 0.0), (30, 0.5)]:
    scene.frame_set(frame, subframe=subframe)
    before = set(bpy.data.objects.keys())
    start()
    # El worker debe usar el instante de la captura aunque el usuario mueva el cursor.
    scene.frame_set(90)
    finish()
    added = set(bpy.data.objects.keys()) - before
    assert len(added) == 1, node.message
    expected = base_xyz.copy()
    expected[:, 2] += 0.5 * np.sin(expected[:, 0] * 2 - (frame + subframe) * step * 3)
    np.testing.assert_allclose(positions(bpy.data.objects[added.pop()].data), expected, atol=2e-5)

node.source.from_string("pt.pos = vec3(sim.index, sim.count, sim.frame)")
before = set(bpy.data.objects.keys())
start()
finish()
added = set(bpy.data.objects.keys()) - before
assert len(added) == 1, node.message
xyz = positions(bpy.data.objects[added.pop()].data)
np.testing.assert_array_equal(xyz[:, 0], np.arange(len(base_xyz)))
np.testing.assert_array_equal(xyz[:, 1], len(base_xyz))
np.testing.assert_array_equal(xyz[:, 2], 90)
print("blendfx OK: ejemplo instalado, tiempo capturado al iniciar, conteo e índice de cada vértice")

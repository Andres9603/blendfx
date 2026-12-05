"""Compara el shader simplex con una suma de contribuciones calculada en CPU."""
import importlib
import itertools
import time

import bpy
import numpy as np

addon = importlib.import_module("bl_ext.user_default.blendfx")
scene = bpy.context.scene
scene.render.fps = 24
scene.render.fps_base = 1
area = bpy.context.screen.areas[0]
area.type = "NODE_EDITOR"
with bpy.context.temp_override(area=area):
    assert bpy.ops.blendfx.new_graph() == {"FINISHED"}
    node = area.spaces.active.node_tree.nodes[0]


def reference(position):
    p = np.array(position, dtype=np.float64)
    origin = np.floor(p + p.sum() / 3).astype(int)
    # Visitar los ocho vértices del cubo oblicuo evita depender del orden de
    # las componentes que el shader usa para seleccionar el tetraedro.
    total = 0.
    for corner in itertools.product((0, 1), repeat=3):
        cell = origin + corner
        delta = p - (cell - cell.sum() / 6)
        weight = max(0., 0.5 - np.dot(delta, delta))
        x, y, z = (int(c) % 1024 for c in cell)
        h = ((x * 0x8da6b343) ^ (y * 0xd8163841) ^ (z * 0xcb1ab31f)) & 0xffffffff
        h = ((h ^ (h >> 16)) * 0x7feb352d) & 0xffffffff
        h = ((h ^ (h >> 15)) * 0x846ca68b) & 0xffffffff
        g = (h ^ (h >> 16)) % 12
        a, b = ((0, 1), (0, 2), (1, 2))[g // 4]
        gradient = (-1 if g & 1 else 1) * delta[a] + (-1 if g & 2 else 1) * delta[b]
        total += weight**4 * gradient
    return np.clip(72 * total, -1., 1.)


def finish():
    bpy.app.timers.unregister(addon._poll)
    deadline = time.monotonic() + 30
    while addon._poll() is not None:
        assert time.monotonic() < deadline
        time.sleep(0.005)
    assert not node.use_custom_color, node.message


def bake():
    before = set(bpy.data.objects.keys())
    with bpy.context.temp_override(area=area, blendfx_node=node):
        assert bpy.ops.blendfx.bake_mesh() == {"FINISHED"}
    finish()
    added = set(bpy.data.objects.keys()) - before
    assert len(added) == 1, node.message
    vertices = bpy.data.objects[added.pop()].data.vertices
    xyz = np.empty(3 * len(vertices), np.float32)
    vertices.foreach_get("co", xyz)
    return xyz.reshape(-1, 3)


coords = list(itertools.permutations((0.125, 0.25, 0.375)))
coords += [(0, 0, 0), (-1.25, 0.25, 0.5), (0.125, 0.125, 0.125),
           (-0.03125, 0.125, 0.375), (3071.96875, 0.125, 0.375)]
mesh = bpy.data.meshes.new("Muestras simplex")
mesh.from_pydata(coords, [], [])
source = bpy.data.objects.new(mesh.name, mesh)
scene.collection.objects.link(source)
bpy.context.view_layer.objects.active = source
node.source.from_string("pt.pos = vec3(noise.simplex3(pt.pos * 1))")
samples = bake()[:, 0]
expected = [reference(p) for p in coords]
np.testing.assert_allclose(samples, expected, atol=7e-4)
assert abs(samples[-2] - samples[-1]) < 7e-4
assert np.ptp(samples) > 0.5

with bpy.context.temp_override(area=area, blendfx_node=node):
    assert bpy.ops.blendfx.load_noise() == {"FINISHED"}
base = np.array(coords)
results = []
for frame in (2, 19, 2):
    scene.frame_set(frame)
    result = bake()
    expected = base.copy()
    for i, (x, y, _) in enumerate(base):
        expected[i, 2] += 0.55 * reference((x * 0.85, y * 0.85, frame * 0.6 / 24))
    np.testing.assert_allclose(result, expected, atol=7e-4, rtol=0)
    results.append(result)
np.testing.assert_array_equal(results[0], results[2])
assert np.max(np.abs(results[1] - results[0])) > 0.1
node.controls["amplitud"]["value"] = 0
np.testing.assert_array_equal(bake(), base)
print("blendfx OK: simplex 3D frente a CPU, período espacial, tiempo, repetición y amplitud cero")

# Despacho de más de un millón de puntos con un último grupo parcial.
count = 1_000_003
index = np.arange(count, dtype=np.uint32)
cloud_coords = np.empty((count, 3), np.float32)
cloud_coords[:, 0] = (index % 1000) / 128
cloud_coords[:, 1] = (index // 1000) / 256 - 2
cloud_coords[:, 2] = 0.375
cloud_mesh = bpy.data.meshes.new("Nube simplex")
cloud_mesh.vertices.add(count)
cloud_mesh.vertices.foreach_set("co", cloud_coords.ravel())
cloud_mesh.update()
cloud = bpy.data.objects.new(cloud_mesh.name, cloud_mesh)
scene.collection.objects.link(cloud)
bpy.context.view_layer.objects.active = cloud
node.source.from_string("pt.pos = vec3(noise.simplex3(pt.pos))")
values = bake()[:, 0]
assert np.all(np.isfinite(values)) and np.max(np.abs(values)) <= 1
for i in (0, 63, 64, count // 2, count - 1):
    np.testing.assert_allclose(values[i], reference(cloud_coords[i]), atol=2e-5)
print("blendfx OK: ruido simplex sobre 1.000.003 vértices")

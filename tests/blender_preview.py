"""Prueba de la extensión instalada, con un adaptador wgpu disponible."""
import time
import math
import bpy
import importlib

addon = importlib.import_module("bl_ext.user_default.blendfx")
area = bpy.context.screen.areas[0]
area.type = "NODE_EDITOR"
with bpy.context.temp_override(area=area):
    assert bpy.ops.blendfx.new_graph() == {"FINISHED"}
    node = area.spaces.active.node_tree.nodes[0]


def evaluate():
    with bpy.context.temp_override(area=area, blendfx_node=node):
        assert bpy.ops.blendfx.preview_point() == {"FINISHED"}
    # En background Blender no bombea timers. Invocar el mismo callback en el hilo principal.
    bpy.app.timers.unregister(addon._poll)
    deadline = time.monotonic() + 30
    while addon._poll() is not None:
        assert time.monotonic() < deadline
        time.sleep(0.01)


node.point = (1, 2, 3)
evaluate()
assert tuple(node.result) == (1, 3, 3), node.message
node.source.from_string("// prueba\nfor true {}")
evaluate()
assert node.use_custom_color and "línea 2" in node.message
assert tuple(node.result) == (1, 3, 3)
node.source.from_string("pt.pos = vec3(4)\npt.pos -= vec3(1, 2, 3)")
evaluate()
assert tuple(node.result) == (3, 2, 1), node.message
assert not node.use_custom_color
print("blendfx OK: ejecución, error en línea 2 y recuperación")

# El mismo shader usa nuevos valores y conserva la selección por nombre al editar suax.
node.source.from_string("param altura float = 1 [0..10]\npt.pos += vec3(0, 1, 0) * altura")
evaluate()
height = node.controls["altura"]
assert height["value"] == 1
ui = height.id_properties_ui("value").as_dict()
assert (ui["min"], ui["max"]) == (0, 10)
height["value"] = 4
evaluate()
assert tuple(node.result) == (1, 6, 3), node.message
height["value"] = 20  # Simular un valor fuera de rango introducido desde Python.
evaluate()
assert node.use_custom_color and "altura" in node.message
assert tuple(node.result) == (1, 6, 3)
height["value"] = 4
node.source.from_string("param factor float = 2\nparam altura float = 1 [0..8]\npt.pos = vec3(factor, altura, -altura)")
evaluate()
assert tuple(node.result) == (2, 4, -4), node.message
assert [c.name for c in node.controls] == ["factor", "altura"]
node.source.from_string("param altura float = -2 [-3..0]\npt.pos = vec3(altura)")
evaluate()
assert node.controls["altura"]["value"] == -2 and tuple(node.result) == (-2, -2, -2)
assert [c.name for c in node.controls] == ["altura"]
node.source.from_string("param altura float = 7 [0..2]\npt.pos = vec3(altura)")
evaluate()
assert "línea 1" in node.message and tuple(node.result) == (-2, -2, -2)
node.source.from_string("pt.pos = vec3(0)")
evaluate()
assert not node.controls and tuple(node.result) == (0, 0, 0)
print("blendfx OK: edición, rangos, cambio de esquema y compatibilidad sin parámetros")

scene = bpy.context.scene
scene.render.fps = 24
scene.render.fps_base = 1.001
step = scene.render.fps_base / scene.render.fps
node.source.from_string("pt.pos = vec3(sim.time, sim.dt, sim.frame)")
for frame, subframe in [(24, 0.5), (-2, 0.25), (0, 0.0)]:
    scene.frame_set(frame, subframe=subframe)
    evaluate()
    expected = ((frame + subframe) * step, step, max(frame, 0))
    assert all(math.isclose(actual, want, rel_tol=1e-6, abs_tol=1e-7)
               for actual, want in zip(node.result, expected)), (tuple(node.result), expected, node.message)
node.source.from_string("param sim float = 5\npt.pos = vec3(sim.index, sim.count, sim)")
evaluate()
assert tuple(node.result) == (0, 1, 5), node.message
print("blendfx OK: tiempo fraccionario y negativo, FPS, índice y conteo en el nodo")

# Guardar y abrir el .blend invalida las referencias RNA y el motor en caché.
import tempfile
from pathlib import Path
node.source.from_string("param altura float = 1 [0..10]\npt.pos += vec3(0, altura, 0)")
evaluate()
node.controls["altura"]["value"] = 7.5
tree_name, node_name = node.id_data.name, node.name
with tempfile.TemporaryDirectory() as tmp:
    path = str(Path(tmp) / "parametros.blend")
    assert bpy.ops.wm.save_as_mainfile(filepath=path) == {"FINISHED"}
    assert bpy.ops.wm.open_mainfile(filepath=path) == {"FINISHED"}
    node = bpy.data.node_groups[tree_name].nodes[node_name]
    area = next(a for a in bpy.context.screen.areas if a.type == "NODE_EDITOR")
    evaluate()
    assert tuple(node.result) == (1, 9.5, 3), node.message
print("blendfx OK: valor 7.5 recuperado desde el archivo .blend")

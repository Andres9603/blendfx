"""Prueba de la extensión instalada, con un adaptador wgpu disponible."""
import time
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

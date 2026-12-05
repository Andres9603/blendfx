"""Editor de nodos blendfx para Blender 4.3+."""
import hashlib
import bpy


class BlendfxTree(bpy.types.NodeTree):
    bl_idname = "BlendfxTree"
    bl_label = "blendfx"
    bl_icon = "NODETREE"


class SuaxFloat(bpy.types.PropertyGroup):
    initial: bpy.props.FloatProperty()
    bounded: bpy.props.BoolProperty()


def _sync_controls(node, metadata):
    names = [name for name, _, _, _ in metadata]
    # Mantener las propiedades de controles que sobreviven a un cambio de script.
    for index in reversed(range(len(node.controls))):
        if node.controls[index].name not in names:
            node.controls.remove(index)
    for index, (name, initial, limits, value) in enumerate(metadata):
        old_index = node.controls.find(name)
        if old_index < 0:
            control = node.controls.add()
            control.name = name
            old_index = len(node.controls) - 1
        if old_index != index:
            node.controls.move(old_index, index)
        control = node.controls[index]
        control.initial = initial
        control.bounded = limits is not None
        control["value"] = value
        lo, hi = limits if limits is not None else (-3.4028234663852886e38, 3.4028234663852886e38)
        control.id_properties_ui("value").update(default=initial, min=lo, max=hi, soft_min=lo, soft_max=hi)


class SuaxPoint(bpy.types.Node):
    bl_idname = "BlendfxSuaxPoint"
    bl_label = "suax · Punto"

    source: bpy.props.PointerProperty(name="Script suax", type=bpy.types.Text)
    controls: bpy.props.CollectionProperty(type=SuaxFloat)
    schema_hash: bpy.props.StringProperty(options={"HIDDEN"})
    point: bpy.props.FloatVectorProperty(name="Punto inicial", size=3)
    result: bpy.props.FloatVectorProperty(name="Resultado", size=3)
    has_result: bpy.props.BoolProperty(default=False)
    message: bpy.props.StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, tree):
        return tree.bl_idname == BlendfxTree.bl_idname

    def init(self, context):
        self.width = 270
        self.source = bpy.data.texts.new("punto.suax")
        self.source.write("param altura float = 1 [0..10]\npt.pos += vec3(0, altura, 0)\n")

    def draw_buttons(self, context, layout):
        layout.prop(self, "source", text="")
        layout.prop(self, "point")
        controls = layout.column()
        controls.enabled = _pending is None
        for control in self.controls:
            controls.prop(control, '["value"]', text=control.name, slider=control.bounded)
        row = layout.row()
        row.enabled = _pending is None and self.source is not None
        row.context_pointer_set("blendfx_node", self)
        row.operator("blendfx.preview_point")
        if self.has_result:
            layout.label(text="Resultado: " + ", ".join(f"{v:.5g}" for v in self.result))
        if self.message:
            layout.label(text=self.message)


_pending = None
_engine = None


def _poll():
    global _pending
    node, job, digest = _pending
    try:
        result = job.poll()
        if result is None:
            return 0.05
        _sync_controls(node, job.parameters())
        node.schema_hash = digest
        node.result = result
        node.has_result = True
        node.message = ""
        node.use_custom_color = False
    except RuntimeError as exc:
        try:
            node.message = str(exc)
            node.use_custom_color = True
            node.color = (0.55, 0.08, 0.05)
        except ReferenceError:
            pass
    except ReferenceError:
        pass  # El usuario borró el nodo o deshizo la operación.
    _pending = None
    return None


class PreviewPoint(bpy.types.Operator):
    bl_idname = "blendfx.preview_point"
    bl_label = "Probar punto"

    def execute(self, context):
        global _pending, _engine
        node = getattr(context, "blendfx_node", None)
        if _pending is not None or not isinstance(node, SuaxPoint) or node.source is None:
            return {"CANCELLED"}
        try:
            from . import blendfx_bridge
            # Evita copiar un datablock arbitrariamente grande en el hilo de Blender.
            lines = node.source.lines
            if len(lines) > 4097:
                raise ValueError("suax admite hasta 4096 bytes")
            size = len(lines) - 1
            for line in lines:
                size += len(line.body.encode("utf-8"))
                if size > 4096:
                    raise ValueError("suax admite hasta 4096 bytes")
            if _engine is None:
                _engine = blendfx_bridge.PreviewEngine()
            source = node.source.as_string()
            digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
            edits = {c.name: c["value"] for c in node.controls if c["value"] != c.initial}
            job = _engine.start_preview(source, tuple(node.point), edits, digest != node.schema_hash)
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            node.message = str(exc)
            self.report({"ERROR"}, node.message)
            return {"CANCELLED"}
        node.message = "Calculando…"
        _pending = node, job, digest
        bpy.app.timers.register(_poll, first_interval=0.05)
        return {"FINISHED"}


def _add_menu(self, context):
    if context.space_data.tree_type == BlendfxTree.bl_idname:
        op = self.layout.operator("node.add_node", text=SuaxPoint.bl_label)
        op.type = SuaxPoint.bl_idname
        op.use_transform = True


class NewGraph(bpy.types.Operator):
    bl_idname = "blendfx.new_graph"
    bl_label = "Crear grafo blendfx"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == "NODE_EDITOR"

    def execute(self, context):
        context.area.ui_type = BlendfxTree.bl_idname
        tree = bpy.data.node_groups.new("blendfx", BlendfxTree.bl_idname)
        tree.use_fake_user = True
        tree.nodes.new(SuaxPoint.bl_idname)
        context.space_data.node_tree = tree
        return {"FINISHED"}


def _draw_header(self, context):
    if context.space_data.tree_type == BlendfxTree.bl_idname:
        self.layout.template_ID(context.space_data, "node_tree", new="blendfx.new_graph")


_classes = (SuaxFloat, BlendfxTree, SuaxPoint, PreviewPoint, NewGraph)


@bpy.app.handlers.persistent
def _reset_job(_unused=None):
    global _pending, _engine
    _engine = None
    if bpy.app.timers.is_registered(_poll):
        bpy.app.timers.unregister(_poll)
    _pending = None


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.app.handlers.load_pre.append(_reset_job)
    bpy.types.NODE_MT_add.append(_add_menu)
    bpy.types.NODE_HT_header.append(_draw_header)


def unregister():
    _reset_job()
    bpy.app.handlers.load_pre.remove(_reset_job)
    bpy.types.NODE_HT_header.remove(_draw_header)
    bpy.types.NODE_MT_add.remove(_add_menu)
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)

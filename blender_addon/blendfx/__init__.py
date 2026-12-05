"""Editor de nodos blendfx para Blender 4.3+."""
import hashlib
from pathlib import Path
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
        example = layout.column(align=True)
        example.enabled = _pending is None
        example.context_pointer_set("blendfx_node", self)
        example.operator("blendfx.load_wave", icon="TEXT")
        example.operator("blendfx.load_noise", icon="TEXT")
        layout.prop(self, "point")
        controls = layout.column()
        controls.enabled = _pending is None
        for control in self.controls:
            controls.prop(control, '["value"]', text=control.name, slider=control.bounded)
        row = layout.row()
        row.enabled = _pending is None and self.source is not None
        row.context_pointer_set("blendfx_node", self)
        row.operator("blendfx.preview_point")
        bake = layout.row()
        bake.enabled = row.enabled and _can_bake(context)
        bake.context_pointer_set("blendfx_node", self)
        bake.operator("blendfx.bake_mesh")
        animation = layout.row()
        animation.context_pointer_set("blendfx_node", self)
        if _pending and _pending[0] == self and isinstance(_pending[3], AnimationBake):
            animation.enabled = not _pending[3].cancelled
            animation.operator("blendfx.cancel_animation")
        else:
            animation.enabled = bake.enabled
            animation.operator("blendfx.bake_animation")
        if self.has_result:
            layout.label(text="Resultado: " + ", ".join(f"{v:.5g}" for v in self.result))
        if self.message:
            layout.label(text=self.message)


_pending = None
_engine = None
MAX_ANIMATION_FRAMES = 250
MAX_KEY_BYTES = 64 << 20


def _can_bake(context):
    obj = context.active_object
    return obj is not None and obj.type == "MESH" and obj.mode == "OBJECT"


class MeshBake:
    """Instantánea evaluada. Solo el hilo de Blender toca los datablocks."""

    def __init__(self, context, max_points, samples=0):
        depsgraph = context.evaluated_depsgraph_get()
        obj = context.active_object.evaluated_get(depsgraph)
        count = len(obj.data.vertices)
        if not 1 <= count <= max_points:
            raise ValueError(f"La malla evaluada debe tener entre 1 y {max_points} vértices")
        # Cada clave de malla almacena tres float32 por vértice.
        if samples * count * 12 > MAX_KEY_BYTES:
            limit = MAX_KEY_BYTES // (count * 12)
            raise ValueError(f"Con {count} vértices caben hasta {limit} fotogramas en 64 MiB de claves")
        self.ready = False
        self.name = context.active_object.name + " · blendfx"
        self.matrix = obj.matrix_world.copy()
        self.collection = context.scene.collection
        self.object = None
        self.mesh = bpy.data.meshes.new_from_object(obj, preserve_all_data_layers=True, depsgraph=depsgraph)
        try:
            # Las asignaciones de material a nivel de objeto también pasan a la copia estática.
            for i, slot in enumerate(obj.material_slots):
                if slot.link == "OBJECT":
                    self.mesh.materials[i] = slot.material.original if slot.material else None
        except Exception:
            self.discard()
            raise

    def coordinates(self):
        import numpy as np
        xyz = np.empty(3 * len(self.mesh.vertices), dtype=np.float32)
        self.mesh.vertices.foreach_get("co", xyz)
        return xyz

    def discard(self):
        try:
            if self.object is not None:
                bpy.data.objects.remove(self.object, do_unlink=True)
        except ReferenceError:
            pass
        self.object = None
        try:
            if self.mesh is not None and self.mesh.users == 0:
                bpy.data.meshes.remove(self.mesh)
        except ReferenceError:
            pass
        self.mesh = None

    def staging_object(self):
        if self.object is None:
            self.object = bpy.data.objects.new(self.name, self.mesh)
            self.object.matrix_world = self.matrix
        return self.object

    def publish(self):
        obj = self.staging_object()
        self.collection.objects.link(obj)
        self.object = None
        self.mesh = None
        return obj.name


class AnimationBake(MeshBake):
    def __init__(self, context, max_points, frame_range, dt, source, edits, changed):
        self.first, self.last = frame_range
        samples = self.last - self.first + 1
        if not 2 <= samples <= MAX_ANIMATION_FRAMES:
            raise ValueError(f"Elige entre 2 y {MAX_ANIMATION_FRAMES} fotogramas consecutivos")
        super().__init__(context, max_points, samples)
        self.name += " animada"
        self.frame = self.first
        self.dt = dt
        self.source = source
        self.edits = edits
        self.changed = changed
        self.cancelled = False
        self.action = None

    def start(self):
        from . import blendfx_bridge
        self.base = blendfx_bridge.AnimationInput(self.coordinates())
        return self.start_sample()

    def start_sample(self):
        timeline = (self.frame * self.dt, self.dt, max(0, self.frame))
        return _engine.start_animation_sample(self.source, self.base, self.edits, self.changed, timeline)

    def store_sample(self, result):
        obj = self.staging_object()
        if self.frame == self.first:
            self.mesh.vertices.foreach_set("co", result)
            self.mesh.update()
        key = obj.shape_key_add(name=f"Fotograma {self.frame}", from_mix=False)
        keys = self.mesh.shape_keys
        if self.frame == self.first:
            keys.use_relative = False
        else:
            key.points.foreach_set("co", result)
        key.interpolation = "KEY_LINEAR"
        if self.frame == self.last:
            for frame, value in ((self.first, keys.key_blocks[0].frame), (self.last, key.frame)):
                keys.eval_time = value
                if not keys.keyframe_insert(data_path="eval_time", frame=frame):
                    raise RuntimeError("No se pudo animar el tiempo de las claves de forma")
                self.action = keys.animation_data.action
            # Blender 5 usa canales por slot. Blender 4.3 expone fcurves en la acción.
            if hasattr(self.action, "fcurve_ensure_for_datablock"):
                curve = self.action.fcurve_ensure_for_datablock(keys, "eval_time")
            else:
                curve = self.action.fcurves.find("eval_time")
            for point in curve.keyframe_points:
                point.interpolation = "LINEAR"
            curve.update()

    def discard(self):
        super().discard()
        action = getattr(self, "action", None)
        self.action = None
        if action is not None and action.users == 0:
            bpy.data.actions.remove(action)


class CommitMesh(bpy.types.Operator):
    bl_idname = "blendfx.commit_mesh"
    bl_label = "Crear malla blendfx"
    bl_options = {"INTERNAL", "UNDO"}

    def execute(self, context):
        if _pending is None or _pending[3] is None or not _pending[3].ready:
            return {"CANCELLED"}
        node, _, _, bake = _pending
        name = bake.publish()
        node.message = f"Copia creada: {name}"
        return {"FINISHED"}


def _poll():
    global _pending
    node, job, digest, bake = _pending
    finished = True
    try:
        result = job.poll_mesh() if bake else job.poll()
        if result is None:
            finished = False
            return 0.05
        if isinstance(bake, AnimationBake):
            if bake.cancelled:
                node.message = "Animación cancelada"
                return None
            bake.store_sample(result)
            if bake.frame < bake.last:
                bake.frame += 1
                node.message = f"Calculando fotograma {bake.frame} de {bake.last}"
                _pending = node, bake.start_sample(), digest, bake
                finished = False
                return 0.01
        _sync_controls(node, job.parameters())
        node.schema_hash = digest
        if bake:
            if not isinstance(bake, AnimationBake):
                bake.mesh.vertices.foreach_set("co", result)
                bake.mesh.update()
            bake.ready = True
            if bpy.ops.blendfx.commit_mesh() != {"FINISHED"}:
                raise RuntimeError("No se pudo enlazar la copia en la escena")
        else:
            node.result = result
            node.has_result = True
            node.message = ""
        node.use_custom_color = False
    except (RuntimeError, ValueError, MemoryError, ReferenceError, TypeError) as exc:
        try:
            node.message = str(exc)
            node.use_custom_color = True
            node.color = (0.55, 0.08, 0.05)
        except ReferenceError:
            pass
    finally:
        # Un trabajo en curso conserva su instantánea hasta el siguiente tick.
        if finished:
            if bake:
                bake.discard()
            _pending = None
    return None


def _start_job(operator, context, mesh=False, frame_range=None):
    global _pending, _engine
    node = getattr(operator, "_target_node", None) or getattr(context, "blendfx_node", None)
    if _pending is not None or not isinstance(node, SuaxPoint) or node.source is None:
        return {"CANCELLED"}
    bake = None
    try:
        from . import blendfx_bridge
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
        changed = digest != node.schema_hash
        scene = context.scene
        dt = scene.render.fps_base / scene.render.fps
        timeline = ((scene.frame_current + scene.frame_subframe) * dt, dt, max(0, scene.frame_current))
        if mesh:
            if not _can_bake(context):
                raise ValueError("Selecciona una malla en modo Objeto")
            if frame_range is None:
                bake = MeshBake(context, blendfx_bridge.MAX_MESH_POINTS)
                job = _engine.start_mesh(source, bake.coordinates(), edits, changed, timeline)
            else:
                bake = AnimationBake(context, blendfx_bridge.MAX_MESH_POINTS, frame_range, dt, source, edits, changed)
                job = bake.start()
        else:
            job = _engine.start_preview(source, tuple(node.point), edits, changed, timeline)
    except (ImportError, OSError, ValueError, RuntimeError, TypeError, MemoryError) as exc:
        if bake:
            bake.discard()
        node.message = str(exc)
        operator.report({"ERROR"}, node.message)
        return {"CANCELLED"}
    node.message = "Calculando…"
    _pending = node, job, digest, bake
    bpy.app.timers.register(_poll, first_interval=0.05)
    return {"FINISHED"}


class PreviewPoint(bpy.types.Operator):
    bl_idname = "blendfx.preview_point"
    bl_label = "Probar punto"

    def execute(self, context):
        return _start_job(self, context)


def _load_example(operator, context, filename):
    node = getattr(context, "blendfx_node", None)
    if _pending is not None or not isinstance(node, SuaxPoint):
        return {"CANCELLED"}
    path = Path(__file__).parent / "examples" / filename
    try:
        node.source = bpy.data.texts.load(str(path), internal=True)
    except (OSError, RuntimeError) as exc:
        operator.report({"ERROR"}, str(exc))
        return {"CANCELLED"}
    return {"FINISHED"}


class LoadWave(bpy.types.Operator):
    bl_idname = "blendfx.load_wave"
    bl_label = "Cargar onda temporal"
    bl_description = "Abrir el ejemplo en un nuevo texto y usarlo en este nodo"
    bl_options = {"UNDO"}

    def execute(self, context):
        return _load_example(self, context, "onda_temporal.suax")


class LoadNoise(bpy.types.Operator):
    bl_idname = "blendfx.load_noise"
    bl_label = "Cargar relieve con ruido"
    bl_description = "Abrir el ejemplo de relieve animado con ruido simplex 3D"
    bl_options = {"UNDO"}

    def execute(self, context):
        return _load_example(self, context, "relieve.suax")


class BakeMesh(bpy.types.Operator):
    bl_idname = "blendfx.bake_mesh"
    bl_label = "Crear copia de la malla activa"
    bl_description = "Ejecutar suax en cada vértice de la malla evaluada y crear un objeto"

    def execute(self, context):
        return _start_job(self, context, mesh=True)


class BakeAnimation(bpy.types.Operator):
    bl_idname = "blendfx.bake_animation"
    bl_label = "Crear copia animada"
    bl_description = "Evaluar suax por fotograma sobre la malla actual y guardar claves de forma"

    first: bpy.props.IntProperty(name="Desde", default=1, min=-1048574, max=1048574)
    last: bpy.props.IntProperty(name="Hasta", default=24, min=-1048574, max=1048574)

    def invoke(self, context, event):
        self._target_node = getattr(context, "blendfx_node", None)
        scene = context.scene
        self.first = scene.frame_preview_start if scene.use_preview_range else scene.frame_start
        self.last = scene.frame_preview_end if scene.use_preview_range else scene.frame_end
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        return _start_job(self, context, mesh=True, frame_range=(self.first, self.last))


class CancelAnimation(bpy.types.Operator):
    bl_idname = "blendfx.cancel_animation"
    bl_label = "Cancelar animación"

    def execute(self, context):
        if not _pending or _pending[0] != getattr(context, "blendfx_node", None):
            return {"CANCELLED"}
        bake = _pending[3]
        if not isinstance(bake, AnimationBake):
            return {"CANCELLED"}
        bake.cancelled = True
        _pending[0].message = "Cancelando…"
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


_classes = (SuaxFloat, BlendfxTree, SuaxPoint, PreviewPoint, LoadWave, LoadNoise, BakeMesh,
            BakeAnimation, CancelAnimation, CommitMesh, NewGraph)


@bpy.app.handlers.persistent
def _reset_job(_unused=None):
    global _pending, _engine
    _engine = None
    if bpy.app.timers.is_registered(_poll):
        bpy.app.timers.unregister(_poll)
    if _pending is not None and _pending[3] is not None:
        _pending[3].discard()
    _pending = None


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        handlers.append(_reset_job)
    bpy.types.NODE_MT_add.append(_add_menu)
    bpy.types.NODE_HT_header.append(_draw_header)


def unregister():
    _reset_job()
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        handlers.remove(_reset_job)
    bpy.types.NODE_HT_header.remove(_draw_header)
    bpy.types.NODE_MT_add.remove(_add_menu)
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)

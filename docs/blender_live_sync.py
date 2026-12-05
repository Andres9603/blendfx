import bpy
import numpy as np

def extract_evaluated_mesh_zero_copy(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph):
    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    try:
        mesh.calc_loop_triangles()

        v_count = len(mesh.vertices)
        tri_count = len(mesh.loop_triangles)

        # Reservar bloques contiguos sin inicializar en cero (máxima velocidad en C)
        positions = np.empty(v_count * 3, dtype=np.float32)
        normals = np.empty(v_count * 3, dtype=np.float32)
        uvs = np.zeros(v_count * 2, dtype=np.float32)
        indices = np.empty(tri_count * 3, dtype=np.uint32)

        # Volcado masivo desde estructuras C de Blender hacia NumPy
        mesh.vertices.foreach_get("co", positions)
        mesh.vertices.foreach_get("normal", normals)
        mesh.loop_triangles.foreach_get("vertices", indices)

        # Matriz de transformación 4x4 transpuesta a column-major (estándar glam/WGSL)
        model_matrix = np.array(eval_obj.matrix_world.transposed(), dtype=np.float32).ravel()

        return positions, normals, uvs, indices, model_matrix
    finally:
        eval_obj.to_mesh_clear()

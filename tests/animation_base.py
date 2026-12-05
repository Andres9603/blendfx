"""Prueba del puente nativo con blendfx_bridge en PYTHONPATH, sin abrir Blender."""
import time

import numpy as np
import blendfx_bridge as bridge


def collect(job):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        result = job.poll_mesh()
        if result is not None:
            return result.reshape(-1, 3)
        time.sleep(0.002)
    raise TimeoutError("El fotograma no terminó")


engine = bridge.PreviewEngine()
source = "param paso float = 1\npt.pos += vec3(paso, sim.frame, sim.index)"
coords = np.arange(65 * 3, dtype=np.float32).reshape(-1, 3)
expected = coords.copy()
first = bridge.AnimationInput(coords.ravel())
coords += 100
other = bridge.AnimationInput(coords.ravel())
indices = np.arange(len(coords))


def frame(base, number, original):
    clock = (number / 24, 1 / 24, number)
    values = original.copy()
    values[:, 0] += 1
    values[:, 1] += number
    values[:, 2] += indices
    result = collect(engine.start_animation_sample(source, base, timeline=clock))
    np.testing.assert_array_equal(result, values)
    return result


# Ni las ediciones del array original ni del resultado alteran la base.
frame(first, 1, expected)[:] = -500
frame(first, 5, expected)
frame(first, 1, expected)
frame(other, 1, coords)
np.testing.assert_array_equal(collect(engine.start_mesh("pt.pos += vec3(2)", coords.ravel())), coords + 2)
frame(first, 7, expected)
for invalid in ([0, 1], [], [0, float("nan"), 1]):
    try:
        bridge.AnimationInput(np.array(invalid, dtype=np.float32))
    except RuntimeError:
        continue
    raise AssertionError("El puente aceptó una base inválida")
print("OK: base aislada, reutilización, cambio de malla y validación de entradas")

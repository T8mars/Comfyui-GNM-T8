"""Run only within a factory-startup, offline Blender via validate_alembic.py."""
import json
import math
from pathlib import Path
import sys
import time

import bpy
import numpy as np


def verify(folder, info):
    start = time.perf_counter()
    source = folder/"cache/performance.abc"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    nominal = float(info["fps"])
    scene.render.fps = max(1, round(nominal))
    scene.render.fps_base = scene.render.fps / nominal
    rate = scene.render.fps / scene.render.fps_base
    result = bpy.ops.wm.alembic_import(filepath=str(source), relative_path=False, set_frame_range=True,
                                       as_background_job=False, scale=1.)
    assert result == {"FINISHED"}
    obj, = [item for item in scene.objects if item.type=="MESH"]
    assert obj.name=="GNMHead"
    np.testing.assert_array_equal(np.array(obj.matrix_world), np.eye(4))
    assert len(obj.data.vertices)==info["vertices"] and len(obj.data.polygons)==info["triangles"]
    topology = np.empty(len(obj.data.loops), dtype=np.int32)
    obj.data.loops.foreach_get("vertex_index", topology)
    with np.load(folder/"indices.npz", allow_pickle=False) as ref:
        np.testing.assert_array_equal(topology.reshape(-1, 3), ref["faces"])
        shots, seconds = ref["shots"], ref["clock"]
    truth = np.load(folder/"truth.npy", mmap_mode="r", allow_pickle=False)
    assert len(seconds)==len(truth)==len(shots)==info["frames"]
    buffer = np.empty(truth.shape[1:], dtype="f")

    def error(t, expected):
        frame = t * rate
        integral = math.floor(frame)
        scene.frame_set(integral, subframe=frame-integral)
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        evaluated.data.vertices.foreach_get("co", buffer.ravel())
        delta = float(np.max(np.abs(buffer-expected)))
        assert math.isfinite(delta)
        return delta

    modifiers = [m for m in obj.modifiers if m.type == "MESH_SEQUENCE_CACHE"]
    if len(seconds)>1:
        assert len(modifiers)==1
    imported = [scene.frame_start, scene.frame_end]
    default_interpolation = bool(modifiers and modifiers[0].use_vertex_interpolation)
    whole = [error(when, truth[i]) for i, when in enumerate(seconds)]
    if modifiers:
        modifiers[0].use_vertex_interpolation = True
    midpoints, cuts = [], []
    for i in range(1, len(seconds)):
        cut = shots[i-1] != shots[i]
        if cut:
            mid = truth[i-1]
            cuts.append(error(seconds[i], truth[i]))
        else:
            mid = .5*(truth[i-1]+truth[i])
        midpoints.append(error((seconds[i-1]+seconds[i])/2, mid))
    last = error(info["duration_s"]-info["last_hold_s"]*.5, truth[-1])
    values = dict(frames=len(whole), midpoints=len(midpoints), cuts=len(cuts),
                  import_range=imported, scene_fps=rate,
                  topology_matches=True, object_transform_identity=True,
                  default_interpolation=default_interpolation,
                  max_vertex_axis_m=max(whole), worst_frame_1based=int(np.argmax(whole))+1,
                  max_midpoint_axis_m=max(midpoints, default=0.), max_cut_axis_m=max(cuts, default=0.),
                  last_hold_axis_m=last, elapsed_s=time.perf_counter()-start)
    print(folder.name, values, flush=True)
    # Blender's binary32 scene time quantises late subframes, especially for
    # long clips. Report actual distances separately for all four checks.
    assert max(whole)<1.e-4 and max(midpoints, default=0.)<1.e-4
    assert max(cuts, default=0.)<1.e-5 and last<1.e-6
    return values


if __name__ == "__main__":
    out = Path(sys.argv[sys.argv.index("--")+1]).resolve()
    tests = json.loads((out/"writer.json").read_text("utf8"))
    assert bpy.app.build_options.alembic
    result = dict(blender=bpy.app.version_string, runs={})
    for label, item in tests["runs"].items():
        if label not in ("single","base","gap","uniform","fractional","variable","long"):
            raise ValueError("Unexpected fixture")
        result["runs"][label] = verify(out/label, item)
    with (out/"blender.json").open("x", encoding="utf8") as fp:
        json.dump(result, fp, allow_nan=False, indent=2)

"""Opt-in CPU test using a real host, the official sample image and local models.

Set GNM_TEST_HOST to the local ComfyUI checkout directory. GNM_TEST_IMAGE,
GNM_TEST_MODELS and GNM_TEST_PACKAGE can override the default local paths.
Only local V3 schemas and GNM nodes are exercised. No host server or video plug-in.
"""

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def check_schema(path, classes):
    """Compare serialized widget order against the host's generated V3 schema."""
    graph = json.loads(path.read_text("utf8"))
    for item in graph["nodes"]:
        node = item["type"]
        if not node.startswith("GNM"):
            continue
        fields = classes[node].INPUT_TYPES()
        widgets = [
            name for group in ("required", "optional")
            for name, (kind, *_) in fields.get(group, {}).items()
            if isinstance(kind, list) or kind in ("STRING", "INT", "FLOAT", "BOOLEAN", "COMBO")
        ]
        if (node in ("GNMDetectTrack", "GNMAnalyzeVideo") and widgets[-1:] == ["cut_frames"]
                and len(widgets) > len(item["widgets_values"])):
            # Original and repair examples use automatic cuts by default.
            spec = fields["optional"]["cut_frames"]
            assert spec[0] == "STRING" and spec[1]["default"] == ""
            widgets.pop()
        if (node == "GNMAnalyzeVideo" and widgets[-1:] == ["anchor_frame"]
                and len(widgets) == len(item["widgets_values"]) + 1):
            # The archived 1.1 graph omits the new, optional repair branch.
            assert fields["optional"]["anchor_frame"][1]["default"] == 0
            assert fields["optional"]["repair_take"][0] == "GNM_PARAMS"
            widgets.pop()
        assert len(widgets) == len(item["widgets_values"]), (node, fields, widgets)
        for port in item["inputs"]:
            assert port["name"] in fields.get("required", {}) or port["name"] in fields.get("optional", {})


def check_streaming(plugin, path):
    """Compare host-decoded component batches with chunked VIDEO reads, pixel by pixel."""
    import shutil
    import numpy as np
    from comfy_api.latest import InputImpl
    from importlib import import_module
    from unittest.mock import patch
    video = import_module(plugin.__name__ + ".video")
    source = InputImpl.VideoFromFile(str(path))
    for offset, duration, chunk in (
        (0., 1.3, 1), (.23, 3.1, 7), (1.5, 3., 8), (-2., 0., 9),
        (-20., 2.3, 5), (0., 0., 31), (1.2, .8, 3),
    ):
        selected = source.as_trimmed(offset, duration, strict_duration=False)
        if chunk == 3:
            selected = selected.as_cropped(10, 10, 250, 288)
        expected = video.RGBFrames(selected.get_components().images)
        frames = video.VideoFrames(selected, chunk, lambda *args: None)
        assert len(frames) == len(expected)
        for i in range(len(frames)):
            assert np.array_equal(frames[i], expected[i]), (offset, duration, i)
        assert frames.peak_frames <= chunk
        if frames.streaming:
            assert frames.decode_passes == 1
        assert np.array_equal(frames[0], expected[0])  # rewind for prediction
        print("Native VIDEO match", len(frames), "chunk", chunk, expected.shape, frames.first_time)
        frames.reset()
        assert frames._reader is None and frames.chunk is None
        if chunk in (3, 7):
            # Older hosts can lack the fast iterator. Verify the same pixel
            # contract through the public get_components() fallback.
            with patch.object(video, "_can_stream", return_value=False):
                fallback = video.VideoFrames(selected, chunk, lambda *args: None)
            assert not fallback.streaming and fallback.index_cached
            for i in range(len(fallback)):
                assert np.array_equal(fallback[i], expected[i])
            fallback.reset()
            print("Native VIDEO fallback match", len(fallback), "chunk", chunk)
        del expected

    # Touch only our private copy. Keep the VIDEO object, change its source
    # and verify that the old reader refuses stale metadata and closes.
    with tempfile.TemporaryDirectory(prefix="gnm-refresh-") as temp:
        private = Path(temp) / "sample.mp4"
        shutil.copy2(path, private)
        selected = InputImpl.VideoFromFile(str(private)).as_trimmed(0., .8, False)
        frames = video.VideoFrames(selected, 2, lambda *args: None)
        assert frames[0].size > 0
        frames.reset()
        status = private.stat()
        os.utime(private, ns=(status.st_atime_ns, status.st_mtime_ns + 2_000_000_000))
        try:
            frames[3]
        except ValueError as exc:
            assert "改变" in str(exc)
        else:
            raise AssertionError("Reader accepted a changed input")
        refreshed = video.VideoFrames(selected, 2, lambda *args: None)
        assert not refreshed.index_cached
        assert refreshed[0].size > 0
        refreshed.reset()
        print("Native VIDEO cache invalidated after local source change")


def exercise():
    # Isolate the test process before loading any third-party library. Allow
    # only asyncio's local socketpair, never an external DNS lookup or socket.
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1",
                      TRANSFORMERS_OFFLINE="1", GRADIO_ANALYTICS_ENABLED="False")

    def local_only(event, args):
        if event in ("socket.connect", "socket.sendto", "socket.getaddrinfo", "socket.gethostbyname"):
            address = args[-1][0] if event in ("socket.connect", "socket.sendto") else args[0]
            if address not in ("127.0.0.1", "::1", "localhost", None):
                raise OSError("Network disabled for this integration test")

    sys.addaudithook(local_only)
    host = Path(os.environ["GNM_TEST_HOST"]).resolve()
    package = Path(os.environ.get("GNM_TEST_PACKAGE", ROOT / "ComfyUI_GNM")).resolve()
    models = Path(os.environ.get("GNM_TEST_MODELS", ROOT / "models")).resolve()
    bundled = (package / "gnmstudio/api.py").is_file()
    sys.path.insert(0, str(host))
    if not bundled:
        sys.path.insert(1, str(ROOT))
    sys.argv[:] = ["main.py", "--cpu", "--offline"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import folder_paths
    import importlib.util
    import numpy as np
    import torch
    from PIL import Image
    from unittest.mock import patch
    if os.environ.get("GNM_TEST_IMAGE"):
        image = Path(os.environ["GNM_TEST_IMAGE"])
    else:
        image = next((ROOT / "work/up").glob("*/gnm/prediction/fitter/sample_data/single_image/image_01.jpg"),
                     ROOT / "examples/First-Take/portrait.jpg")
    spec = importlib.util.spec_from_file_location("test_gnm_custom", package / "__init__.py")
    plugin = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = plugin
    spec.loader.exec_module(plugin)
    extension = asyncio.run(plugin.comfy_entrypoint())
    registered = {cls.GET_SCHEMA().node_id: cls for cls in asyncio.run(extension.get_node_list())}
    assert len(registered) == 16
    plugin = sys.modules.get(spec.name + ".ComfyUI_GNM", plugin)
    workflows = {}
    for folder in (package / "example_workflows", Path(plugin.__file__).parent / "example_workflows",
                   Path(plugin.__file__).parent / "extras"):
        for flow in folder.glob("*.json"):
            chosen = workflows.setdefault(flow.name, flow)
            assert chosen.read_bytes() == flow.read_bytes(), f"Conflicting workflow copies: {flow.name}"
    assert len(workflows) == 8
    for flow in workflows.values():
        check_schema(flow, registered)
    print("V3 schemas", len(registered), "workflows", len(workflows), flush=True)
    folder_paths.add_model_folder_path("gnm", str(models), is_default=True)

    def call(node, **args):
        return registered[node].execute(**args).result

    # No host executor or web service is needed to test the tensor boundary.
    with tempfile.TemporaryDirectory(prefix="gnm-comfy-") as temp, torch.inference_mode(), \
            patch.object(plugin.host, "interrupt"), \
            patch.object(plugin.host, "progress", return_value=lambda *args: None):
        folder_paths.set_output_directory(temp)
        rgb = Image.open(image).convert("RGB")
        frames = torch.tensor(np.array(rgb), dtype=torch.float32)[None] / 255
        assets = call("GNMLoadAssets", device="cpu")[0]
        if os.environ.get("GNM_TEST_PACKAGE"):
            assert Path(plugin.host.core().__file__).resolve().is_relative_to(package)
        obs, overlay, _ = call("GNMDetectTrack", images=frames, assets=assets)
        assert overlay.shape == frames.shape
        take, = call("GNMPredictHead", images=frames, assets=assets, track=obs)
        assert take.valid.all()
        call("GNMSaveTake", params=take, prefix="role")
        role, _ = call("GNMLoadTake", file="@role")
        mesh, = call("GNMToMesh", params=role, assets=assets)
        curves, _, _ = call("GNMExpressionCurves", params=role, assets=assets)
        call("GNMSaveTake", curves=curves, prefix="openxr")
        call("GNMSaveTake", curves=curves, params=role, prefix="paired")
        depth, mask = call("GNMRenderPass", params=role, assets=assets, mode="depth")
        assert depth.shape == frames.shape and mask.shape == frames.shape[:-1] and mask.max() > 0
        assert np.shape(curves["values"]) == (1, 68)
        assert mesh.vertices.shape[0] == mesh.faces.shape[0] == 1
        assert mesh.vertices.shape[-1] == mesh.faces.shape[-1] == 3
        print("Native MESH", list(mesh.vertices.shape), list(mesh.faces.shape))
        folder = Path(temp) / "GNM"
        assert next(folder.glob("openxr_*/curves.csv")).stat().st_size > 0
        paired, = folder.glob("paired_*")
        assert all((paired / filename).is_file() for filename in ("curves.csv", "curves.json", "take.npz", "manifest.json"))
        if os.environ.get("GNM_TEST_REFERENCE"):
            reference = Path(os.environ["GNM_TEST_REFERENCE"])
            with np.load(reference, allow_pickle=False) as baseline:
                for key in ("identity", "expression", "rotations", "translation", "points", "K"):
                    delta = np.max(np.abs(getattr(role, key) - baseline[key]))
                    print("Max absolute difference", key, float(delta))
                    assert delta < 1e-5
            if reference.with_suffix(".json").is_file():
                baseline = json.loads(reference.with_suffix(".json").read_text("utf8"))
                assert baseline["names"] == curves["names"]
                delta = np.max(np.abs(np.array(baseline["values"]) - np.array(curves["values"])))
                print("Max absolute difference OpenXR", float(delta))
                assert delta < 1e-5
            ref_depth = reference.parent / "depth.png"
            if ref_depth.is_file():
                pixels = (depth[0].numpy() * 255).round().astype(int)
                delta = np.max(np.abs(np.asarray(Image.open(ref_depth)).astype(int) - pixels))
                print("Max absolute difference depth", int(delta))
                assert delta == 0
        if os.environ.get("GNM_TEST_VIDEO_TAKE"):
            previous = plugin.host.core().load_take(os.environ["GNM_TEST_VIDEO_TAKE"])
            target, = call("GNMTemplate", assets=assets)
            new, = call("GNMEditRetarget", target=target, driver=previous, smooth=1)
            assert np.array_equal(new.valid, previous.valid)
            values, _, _ = call("GNMExpressionCurves", assets=assets, params=new)
            assert np.shape(values["values"]) == (len(previous), 68)
            print("Retarget and OpenXR", len(previous), "frames")
        if os.environ.get("GNM_TEST_VIDEO"):
            check_streaming(plugin, Path(os.environ["GNM_TEST_VIDEO"]))
        if bundled:
            assert "gnmstudio" not in sys.modules and "desktop" not in sys.modules
            print("Private core loaded inside the node package only")
        print("All local V3 numerical checks passed", flush=True)


@unittest.skipUnless(os.environ.get("GNM_TEST_HOST"), "set GNM_TEST_HOST to opt in")
class TestComfyIntegration(unittest.TestCase):
    def test_real_host(self):
        subprocess.run([sys.executable, "-B", __file__, "--exercise"], check=True, cwd=ROOT)


if __name__ == "__main__":
    if "--exercise" in sys.argv:
        exercise()
    else:
        unittest.main()

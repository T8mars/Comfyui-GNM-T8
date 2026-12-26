"""End-to-end handling of requested vs actual Tensor Core calculations."""
from __future__ import annotations
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from desktop import app, workflow as wf
from gnmstudio import api, takes, device_benchmark
from test_device_benchmark import Fake
from test_ui import TkSession, descendants, invoke, take


ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get("GNM_TEST_MODELS", ROOT/"models"))
SAMPLE = Path(os.environ.get("GNM_UI_SAMPLE", ROOT/"examples/First-Take"))/"source.mp4"


class BenchEngine(Fake):
    fallback = ""
    error = 0.

    def analyze(self, images, mode, fps, progress):
        t, q = super().analyze(images, mode, fps, progress)
        if self.device in api.TENSOR_DEVICES:
            n = len(t)
            exact = self.device == "tensor_exact"
            count = 0 if self.fallback or exact else n
            q.meta["tensor_core"] = dict(
                tensor_frames=count, fp32_frames=n-count, checks=0 if self.fallback else (n if exact else 2),
                different_checks=0 if self.fallback else 2, predicted_frames=n, fallback_reason=self.fallback)
            q.translation[:, 1] += self.error
        return t, q


def check_data(exact=False, fallback="", error=0., length=32):
    BenchEngine.created = []
    BenchEngine.fail = False
    BenchEngine.delta = 0.
    BenchEngine.fallback = fallback
    BenchEngine.error = error
    with patch.object(api, "Engine", BenchEngine), patch.object(device_benchmark, "perf_counter",
            side_effect=[0, 14, 0, 10, 0, 8, 0, 11, 0, 13, 0, 9, 0, 8, 0, 9]):
        return api.benchmark_tensor(".", [None]*length, exact=exact)


class TestTensorDecision(unittest.TestCase):
    def test_numeric_error_or_fallback_cannot_be_a_speedup(self):
        row = check_data()
        self.assertGreater(row["speedup"], 1.03)
        self.assertEqual(row["recommended"], "tensor")
        self.assertTrue(all(m.closed for m in BenchEngine.created))
        row = check_data(error=.00002)
        self.assertFalse(row["within_limits"])
        self.assertEqual(row["recommended"], "cuda")
        self.assertIsNone(row["speedup"])
        for exact in (False, True):
            row = check_data(exact=exact, fallback="不可用")
            self.assertIsNone(row["speedup"])
            self.assertEqual(row["recommended"], "cuda")
            self.assertIn("回退", row["reason"])

    def test_each_check_must_preserve_fp32_in_exact_mode(self):
        row = check_data(exact=True)
        self.assertTrue(row["identical"])
        self.assertIsNone(row["speedup"])
        with self.assertRaisesRegex(RuntimeError, "不一致"):
            check_data(exact=True, error=1.e-8)
        self.assertTrue(all(m.closed for m in BenchEngine.created))

    def test_cancel_releases_own_engine(self):
        class Stop(Exception): pass
        def abort(i, total, text):
            if i > 4*8:
                raise Stop
        BenchEngine.created, BenchEngine.fail = [], False
        with patch.object(api, "Engine", BenchEngine), self.assertRaises(Stop):
            api.benchmark_tensor(".", [None]*8, progress=abort)
        self.assertTrue(all(m.closed for m in BenchEngine.created))

    def test_mixed_fallback_metadata_is_not_advertised_as_tensor_only(self):
        e = api.Engine(".", device="tensor")
        self.addCleanup(e.close)
        class Backend:
            def status(self):
                return dict(tensor_frames=3, fp32_frames=5, checks=2, fallback_reason="超出阈值")
        class Model:
            backend = Backend()
        result = take(8)
        e._prediction_status(result, Model(), 8)
        self.assertEqual(result.meta["prediction"], "CUDA Tensor Core + CUDA FP32")
        self.assertIn("回退", app.Studio._tensor_summary(result.meta["tensor_core"]))
        self.assertRaises(RuntimeError, e._prediction_status, result, Model(), 9)


class TestTensorPanel(TkSession):
    def test_analysis_details_show_results_and_rollback(self):
        s = self.s
        sample = take()
        sample.meta.update(cuda_fused_graph=True, prediction="CUDA Tensor Core + CUDA FP32",
                           tensor_core=dict(checks=2, tensor_frames=3, fp32_frames=4, exact=False,
                                            fallback_reason="超限", checked_max_abs={"rotations.rotmats": .00001},
                                            tolerances={"rotations.rotmats": .000005}))
        s.replace(None, sample)
        self.wait()
        s.analysis_button.invoke()
        pop = self.popup()
        view = next(descendants(pop, app.tk.Text))
        lines = view.get("1.0", "end")
        for term in ("回退", "超限", "旋转矩阵", "融合优化", "Tensor Core 3 帧", "未抽中", "5e-06"):
            self.assertIn(term, lines)
        invoke(pop, "关闭")
        self.wait()
        self.assertIs(s.take, sample)

    def test_local_tensor_comparison_preserves_current_project_and_requires_explicit_save(self):
        s = self.s
        s.demo_path = SAMPLE.with_name("scene.json")
        s.replace(None, take())
        old, cfg = s.take, s.cfg.copy()
        self.wait()
        for mode, fallback in (("tensor", ""), ("tensor_exact", ""), ("tensor", "当前显卡不支持")):
            requested = next(k for k,v in wf.DEVICES.items() if v==mode)
            s.settings()
            panel = self.popup()
            selector = next(descendants(panel, app.ttk.Combobox))
            selector.set(requested)
            selector.event_generate("<<ComboboxSelected>>")
            self.root.update()
            data = check_data(exact=mode=="tensor_exact", fallback=fallback)
            with patch.object(api, "benchmark_tensor", return_value=data) as run:
                invoke(panel, "本机测速…")
                self.wait()
            self.assertEqual(len(run.call_args.args[1]), 32)
            self.assertEqual(run.call_args.kwargs["exact"], mode=="tensor_exact")
            result = self.popup()
            self.assertIs(result.benchmark, data)
            title = "选择逐帧核验" if mode=="tensor_exact" else "选择 Tensor Core"
            action = next(w for w in descendants(result, app.tk.Button) if w.cget("text")==title)
            self.assertEqual(str(action["state"])=="disabled", bool(fallback))
            invoke(result, "选择 CUDA" if fallback else title)
            panel = self.popup()
            self.assertEqual(next(descendants(panel, app.ttk.Combobox)).get(),
                             "CUDA · 精确预测" if fallback else requested)
            invoke(panel, "取消")
            self.wait()
            self.assertIs(s.take,old)
            self.assertEqual(s.cfg,cfg)
            self.assertFalse(self.settings.exists())


@unittest.skipUnless(os.environ.get("GNM_TEST_TENSOR")=="1","requires a supported SM 12.0 device")
class TestTensorProduct(unittest.TestCase):
    def test_baseline_is_per_engine_and_survives_repair(self):
        media = wf.Media([SAMPLE])
        self.addCleanup(media.close)
        frames = [f.copy() for f in media[96:104]]
        original = os.environ.get("GNM_CUDA_FUSED")
        strict = api.Engine(MODELS, device="cuda", threads=8)
        base = api.Engine(MODELS, device="cuda_base", threads=8)
        self.addCleanup(strict.close)
        self.addCleanup(base.close)
        with patch("gnmstudio.cuda.tensor._open_library", side_effect=AssertionError("must use original CUDA")):
            _, t = base.analyze(frames, fps=media.fps, cuts=(4,))
            self.assertTrue(t.valid.all())
            self.assertIs(t.meta["cuda_fused_graph"], False)
            self.assertNotIn("tensor_core", t.meta)
            self.assertEqual(t.meta["prediction"], "CUDA FP32")
            self.assertEqual(t.meta["pipeline"], "cpu_tracking_cuda_prediction")
            repaired, _ = base.repair_shot(frames, t, 5, t.boxes[5])
            self.assertIs(repaired.meta["shot_repairs"][-1]["cuda_fused_graph"], False)
        _, r = strict.analyze(frames, fps=media.fps, cuts=(4,))
        self.assertEqual(os.environ.get("GNM_CUDA_FUSED"), original)
        self.assertEqual(r.meta["cuda_fused_graph"], (original or "1").strip()!="0")
        for key in takes.SHAPES:
            self.assertEqual(getattr(r, key).tobytes(), getattr(t, key).tobytes(), key)

    def test_two_shots_reuse_repair_low_memory_and_no_valid(self):
        media = wf.Media([SAMPLE])
        self.addCleanup(media.close)
        selection = media[96:104]
        views = [frame.copy() for frame in selection]
        ref = api.Engine(MODELS, device="cuda", threads=8)
        try:
            _, original = ref.analyze(views, fps=media.fps, cuts=(4,))
        finally:
            ref.close()
        for device in ("tensor", "tensor_exact"):
            e = api.Engine(MODELS, device=device, threads=8)
            try:
                track, result = e.analyze(views, fps=media.fps, cuts=(4,))
                detail = result.meta["tensor_core"]
                self.assertFalse(detail["fallback_reason"], detail)
                self.assertEqual(detail["checks"], 8 if device=="tensor_exact" else 2)
                self.assertTrue(result.valid.all())
                self.assertEqual(result.meta["pipeline"], "cpu_tracking_cuda_prediction"
                                 if device=="tensor_exact" else "cpu_tracking_tensor_prediction")
                repeat = e.predict(views, track)
                for key in takes.SHAPES:
                    np.testing.assert_array_equal(getattr(repeat, key), getattr(result, key))
                    if device=="tensor_exact":
                        np.testing.assert_array_equal(getattr(result, key), getattr(original, key))
                self.assertEqual(repeat.meta["tensor_core"]["predicted_frames"], 8)
                track.valid[1:3] = False
                gap = e.predict(views, track)
                self.assertEqual(gap.meta["tensor_core"]["predicted_frames"], 6)
                self.assertEqual(gap.meta["tensor_core"]["checks"], 6 if device=="tensor_exact" else 3)
                repaired, _ = e.repair_shot(views, result, 5, result.boxes[5])
                self.assertNotIn("tensor_core", repaired.meta)
                self.assertEqual(repaired.meta["initial_analysis"]["tensor_core"], detail)
                self.assertEqual(repaired.meta["shot_repairs"][-1]["tensor_core"]["predicted_frames"], 4)
                track.valid[:] = False
                self.assertNotIn("tensor_core", e.predict(views, track).meta)
                with tempfile.TemporaryDirectory() as tmp:
                    path = wf.save_project(Path(tmp), "设备", None, result, None, {}, api)
                    restored = wf.open_project(path, api)[1]
                    self.assertEqual(restored.meta["tensor_core"], detail)
                    job = wf.Export(api=api, engine=e, media=None, take=result, state={},
                                    offset=0, first=0, last=7, current=0, fmt="表演参数 NPZ",
                                    output=tmp, name="核验")
                    with patch.object(wf.Export, "camera", return_value={}):
                        output = job.run(lambda *args: None)
                    manifest = json.loads((output/"manifest.json").read_text("utf8"))
                    self.assertEqual(manifest["model"]["tensor_core"], detail)
            finally:
                e.close()
        e = api.Engine(MODELS, device="tensor_exact", low_memory=True)
        try:
            single = views[:1]
            t = e.track(single, box=original.boxes[0], manual=True)
            q = e.predict(single, t, signature="inference")
            self.assertEqual(q.meta["tensor_core"]["checks"], 1)
            self.assertFalse(e._models)
        finally:
            e.close()

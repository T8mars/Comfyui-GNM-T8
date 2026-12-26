"""Benchmark UI with a real, read-only sample and synthetic timing results."""
from __future__ import annotations

from pathlib import Path
import threading
from unittest.mock import patch

import numpy as np

from desktop import app, workflow as wf
from gnmstudio import api
from test_ui import TkSession, descendants, invoke, take


def example(cuda=True):
    data = dict(frames=8, valid=8, threads=4, cpu_cold_s=1.3, cpu_hot_s=.52,
                cuda_cold_s=2.09, cuda_hot_s=.25, speedup=2.08, vertex_max_mm=.000085,
                openxr_max=.000025, peak_shift=0, peaks_checked=7, aligned=8,
                observations_match=True, repeatable=True, recommended="cuda", reason="测试结果通过")
    if not cuda:
        for key in ("cuda_cold_s", "cuda_hot_s", "speedup", "vertex_max_mm", "openxr_max", "peak_shift"):
            data[key] = None
        data.update(peaks_checked=0, aligned=0, recommended="cpu", reason="本机 CUDA 不可用，请检查驱动")
    return data


class TestDeviceBenchmark(TkSession):
    def setUp(self):
        super().setUp()
        self.s.demo_path = Path(__file__).resolve().parents[1]/"examples/First-Take/scene.json"
        self.s.replace(None, take())
        self.s.parameters["yaw"]._set(-11.)
        self.wait()
        self.original = self.s.take, self.s.snapshot(), self.s.cfg.copy()
        self.model = self.base/"本地模型"
        self.model.mkdir()

    def settings_panel(self):
        self.s.settings()
        pop = self.popup()
        model = next(descendants(pop, app.tk.Entry))
        model.delete(0, "end")
        model.insert(0, str(self.model))
        choices = list(descendants(pop, app.ttk.Combobox))
        choices[2].set("4")
        choices[3].set("头部网格")
        next(descendants(pop, app.ttk.Checkbutton)).invoke()
        return pop

    def test_original_cuda_is_measured_and_restored_without_changing_the_open_project(self):
        panel = self.settings_panel()
        selector = next(descendants(panel, app.ttk.Combobox))
        selector.set("CUDA · 基础 FP32")
        selector.event_generate("<<ComboboxSelected>>")
        self.root.update()
        data = dict(example(), standard_cuda=True, cuda_fused_graph=False)
        with patch.object(api, "benchmark_device", return_value=data) as bench:
            invoke(panel, "本机测速…")
            self.wait()
        self.assertIs(bench.call_args.kwargs["standard"], True)
        panel = self.popup()
        self.assertIn("建议使用 基础 CUDA", {w.cget("text") for w in descendants(panel, app.tk.Label)})
        invoke(panel, "选择 基础 CUDA")
        panel = self.popup()
        self.assert_preserved(panel)
        self.assertEqual(next(descendants(panel, app.ttk.Combobox)).get(), "CUDA · 基础 FP32")
        invoke(panel, "取消")

    def assert_preserved(self, panel):
        self.assertIs(self.s.take, self.original[0])
        self.assertEqual(self.s.snapshot(), self.original[1])
        self.assertEqual(self.s.cfg, self.original[2])
        self.assertFalse(self.settings.exists())
        self.assertTrue(self.s.has_unsaved)
        self.assertEqual(next(descendants(panel, app.tk.Entry)).get(), str(self.model))
        choices = list(descendants(panel, app.ttk.Combobox))
        self.assertEqual(choices[2].get(), "4")
        self.assertEqual(choices[3].get(), "头部网格")
        self.assertTrue(next(descendants(panel, app.ttk.Checkbutton)).instate(["selected"]))

    def test_sample_is_decoded_in_worker_and_device_requires_confirmation(self):
        s = self.s
        def measure(root, images, fps, threads, progress):
            self.assertNotEqual(threading.current_thread(), threading.main_thread())
            self.assertEqual((root, threads, fps, len(images)), (str(self.model), 4, 10., 8))
            self.assertTrue(self.engine.closed)
            self.assertIsNone(s.engine)
            reference = wf.Media([s.demo_path.with_name("source.mp4")])
            try:
                for frame, rgb in enumerate(images, 96):
                    np.testing.assert_array_equal(rgb, reference[frame])
            finally:
                reference.close()
            progress(5, 8, "测速中")
            return example()
        with patch.object(api, "benchmark_device", side_effect=measure) as bench:
            invoke(self.settings_panel(), "本机测速…")
            self.wait()
        self.assertEqual(bench.call_count, 1)
        panel = self.popup()
        text = " ".join(w.cget("text") for w in descendants(panel, app.tk.Label))
        for item in ("建议使用 CUDA", "0.520 秒", "2.08×", "0.000085 mm", "0.0000250", "0 帧"):
            self.assertIn(item, text)
        invoke(panel, "选择 CUDA")
        settings = self.popup()
        self.assert_preserved(settings)
        self.assertEqual(next(descendants(settings, app.ttk.Combobox)).get(), "CUDA · 精确预测")
        invoke(settings, "取消")
        self.assertEqual(s.cfg, self.original[2])
        self.assertFalse(self.settings.exists())

    def test_cuda_unavailable_keeps_cpu_and_explains_unavailable_comparison(self):
        with patch.object(api, "benchmark_device", return_value=example(False)):
            invoke(self.settings_panel(), "本机测速…")
            self.wait()
        panel = self.popup()
        text = " ".join(w.cget("text") for w in descendants(panel, app.tk.Label))
        self.assertIn("建议使用 CPU", text)
        self.assertIn("CUDA 不可用", text)
        self.assertNotIn("0 帧", text)
        action = next(w for w in descendants(panel, app.tk.Button) if w.cget("text") == "选择 CUDA")
        self.assertEqual(str(action["state"]), "disabled")
        invoke(panel, "返回设置")
        self.assert_preserved(self.popup())
        self.assertEqual(next(descendants(self.popup(), app.ttk.Combobox)).get(), self.s.cfg["device"])

    def test_cancel_failure_and_retry_keep_unapplied_settings(self):
        s = self.s
        started, release = threading.Event(), threading.Event()
        def block(*args, progress, **kw):
            started.set()
            release.wait(5)
            progress(1, 2, "检查取消")
            return example()
        with patch.object(api, "benchmark_device", side_effect=block):
            invoke(self.settings_panel(), "本机测速…")
            self.assertTrue(started.wait(4))
            s.stop_btn.invoke()
            release.set()
            self.wait()
        self.assertIn("取消", s.notice.get())
        self.assert_preserved(self.popup())
        with patch.object(api, "benchmark_device", side_effect=RuntimeError("模型文件缺失")):
            invoke(self.popup(), "本机测速…")
            self.wait()
        self.assertIn("模型文件缺失", self.errors.pop())
        self.assert_preserved(self.popup())
        with patch.object(api, "benchmark_device", return_value=example()):
            invoke(self.popup(), "本机测速…")
            self.wait()
        invoke(self.popup(), "选择 CPU")
        panel = self.popup()
        self.assert_preserved(panel)
        self.assertEqual(next(descendants(panel, app.ttk.Combobox)).get(), "仅 CPU")

    def test_unverified_sample_and_declined_measurement_do_not_release_or_change_project(self):
        panel = self.settings_panel()
        self.s.demo_path = self.base/"scene.json"
        with patch.object(api, "benchmark_device", side_effect=AssertionError("must not run")) as benchmark:
            with patch.object(app.messagebox, "askyesno", return_value=False):
                invoke(panel, "本机测速…")
                self.wait()
            self.assertIs(panel, self.popup())
            invoke(panel, "本机测速…")
            self.wait()
            self.assertIn("缺少内置样片", self.errors.pop())
            (self.base/"source.mp4").write_bytes(b"not the included sample")
            invoke(self.popup(), "本机测速…")
            self.wait()
            self.assertIn("内容已更换", self.errors.pop())
            benchmark.assert_not_called()
        self.assertFalse(self.engine.closed)
        self.assert_preserved(self.popup())

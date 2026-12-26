"""The video export queue owns only its CPU sessions, never the user's."""
from __future__ import annotations

import threading
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from desktop import render_queue as queue, workflow


class RenderEngine:
    workers = []

    def __init__(self, roots, device="cuda", quality="fast", threads=8):
        self.roots, self.device = roots, device
        self.threads, self.quality = threads, quality
        self.low_memory = self.closed = False
        if device == "cpu":
            self.workers.append(self)

    def close(self):
        self.closed = True


class TestRenderQueue(unittest.TestCase):
    def setUp(self):
        self.reader = threading.get_ident()
        RenderEngine.workers.clear()
        self.api = SimpleNamespace(Engine=RenderEngine)
        self.main = RenderEngine(["models"])
        self.read, self.written = [], []

    def prepare(self, i):
        self.assertEqual(threading.get_ident(), self.reader)
        self.read.append(i)
        self.assertLessEqual(len(self.read) - len(self.written), 3)
        return i, (i,)

    def progress(self, n, total, text):
        self.assertEqual(threading.get_ident(), self.reader)

    def tearDown(self):
        self.assertFalse(self.main.closed)
        for worker in RenderEngine.workers:
            self.assertTrue(worker.closed)
            self.assertEqual(worker.device, "cpu")
            self.assertEqual(worker.roots, self.main.roots)
        self.assertFalse([t for t in threading.enumerate() if t.name.startswith("StudioFrame")])

    def stream(self, fn, progress=None):
        return queue.ordered(self.main, self.api, 3, range(10,30), self.prepare, fn, progress or self.progress)

    def test_out_of_order_completion_still_writes_in_order(self):
        ready = threading.Event()
        def render(session, i):
            self.assertFalse(session.closed)
            if i == 10:
                self.assertTrue(ready.wait(3))
            if i == 11:
                ready.set()
            return i*3, -i
        for i, source, pixels, mask in self.stream(render):
            self.assertEqual((i, i*3, -i), (source, pixels, mask))
            self.written.append(i)
        self.assertEqual(self.written, list(range(10,30)))
        self.assertEqual(self.read, self.written)
        self.assertEqual(len(RenderEngine.workers), 2)

    def test_cancel_and_writer_close_release_workers(self):
        def render(engine, i):
            return i, i
        def stop(n, total, text):
            if n == 2:
                raise workflow.Cancelled()
        with self.assertRaises(workflow.Cancelled):
            for i, *_ in self.stream(render, stop):
                self.written.append(i)
        self.assertEqual(self.written, [10,11])
        self.read.clear()
        self.written.clear()
        stream = self.stream(render)
        next(stream)
        stream.close()
        self.assertEqual(len(self.read), 3)

    def test_exception_does_not_publish_or_leak_workers(self):
        def render(engine, i):
            if i == 12:
                raise ValueError("测试帧失败")
            return i, i
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "测试帧失败"):
                with workflow.publish(tmp, "片段") as (scratch, path):
                    for i, *_ in self.stream(render):
                        self.written.append(i)
                        (scratch/str(i)).write_bytes(b"ok")
            self.assertEqual(self.written, [10, 11])
            self.assertFalse(path.exists())
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_session_and_memory_limits(self):
        def select(n=150, mode="叠加", source=1920*1080, target=1280*720, ss=False):
            return queue.choose(self.main, self.api, n, mode, target, source, ss)
        with patch.object(queue.os, "cpu_count", return_value=12), patch.object(queue, "_available_mib", return_value=4096) as mem:
            self.assertEqual(select(), 3)
            self.assertEqual(select(119), 1)
            self.assertEqual(select(mode="法线"), 1)
            self.assertEqual(select(ss=True), 1)
            self.assertEqual(select(target=512*512), 1)
            self.assertEqual(select(source=3840*2160), 1)
            self.main.low_memory = True
            self.assertEqual(select(), 1)
            self.main.low_memory = False
            self.main.threads = 4
            self.assertEqual(select(), 2)
            self.main.threads = 2
            self.assertEqual(select(), 1)
            self.main.threads = 8
            mem.return_value = 1600
            self.assertEqual(select(), 2)
            mem.return_value = 1024
            self.assertEqual(select(), 1)

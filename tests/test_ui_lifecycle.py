"""Temporary inspector widgets must unregister only their own Tcl callbacks."""
from __future__ import annotations

import gc
import tkinter as tk
import weakref

from desktop import components as ui
from test_ui import TkSession, take


class TestTransientWidgets(TkSession):
    def test_repeated_destroy_leaves_the_shared_variable_and_no_dangling_widgets(self):
        value = tk.DoubleVar(self.root, 1.)
        tab = tk.StringVar(self.root, "first")
        changes = []
        token = value.trace_add("write", lambda *_: changes.append(value.get()))
        self.addCleanup(value.trace_remove, "write", token)
        watchers = value.trace_info()
        widgets = []
        for _ in range(9):
            frame = tk.Frame(self.root)
            control = ui.Parameter(frame, "强度", value, (0., 2.), .01, 1., lambda: None,
                                   lambda *a, **kw: None, self.s.status)
            item = ui.Tabs(frame, tab, ("first", "second"), lambda: None)
            widgets.extend([weakref.ref(control), weakref.ref(item)])
            frame.destroy()
            del control, item, frame
        gc.collect()
        self.assertEqual(len(value.trace_info()), 1)
        self.assertEqual(value.trace_info(), watchers)
        self.assertFalse(tab.trace_info())
        self.assertEqual(sum(ref() is not None for ref in widgets), 0)
        value.set(.6)
        self.assertEqual(changes, [.6])
        tab.set("second")

    def test_dismissing_scroll_area_preserves_other_root_bindings(self):
        before = {seq: self.root.bind(seq).strip() for seq in ("<FocusIn>", "<MouseWheel>")}
        for _ in range(4):
            area = ui.ScrollArea(self.root)
            area.destroy()
        for seq in before:
            self.assertEqual(len(self.root.bind(seq).strip()), len(before[seq]))
            self.assertEqual(self.root.bind(seq).strip(), before[seq])

    def test_releasing_a_dialog_keeps_other_destroy_handlers(self):
        parent = ui.tk.Frame(self.root)
        calls = []
        parent.bind("<Destroy>", lambda event: calls.append("first"), add="+")
        middle = parent.bind("<Destroy>", lambda event: calls.append("popup"), add="+")
        parent.bind("<Destroy>", lambda event: calls.append("last"), add="+")
        ui.unbind_one(parent, "<Destroy>", middle)
        self.assertNotIn(middle, parent.bind("<Destroy>"))
        parent.destroy()
        self.assertEqual(calls, ["first", "last"])

    def test_browser_can_close_repeatedly_without_a_tcl_search_trace(self):
        for _ in range(5):
            browser = self.s.browse_projects()
            self.assertEqual(len(browser.query.trace_info()), 1)
            browser.pop.destroy()
            self.assertFalse(browser.query.trace_info())
            browser.query.set("now closed")
        self.wait()

    def test_close_inspector_controls_without_waiting_for_gc(self):
        enabled = gc.isenabled()
        gc.disable()
        try:
            for _ in range(3):
                area = ui.ScrollArea(self.root)
                section = ui.Disclosure(area.body, "检查")
                tab = ui.Tabs(section.body, tk.StringVar(self.root, "A"), ("A", "B"), self.s.refresh)
                refs = [weakref.ref(w) for w in (area, section, tab, tab.var)]
                area.destroy()
                del area, section, tab
                self.assertTrue(all(ref() is None for ref in refs))
        finally:
            if enabled:
                gc.enable()

    def test_reopening_quality_focuses_existing_window_and_close_drops_all_controls(self):
        s = self.s
        s.replace(None, take())
        self.wait()
        enabled = gc.isenabled()
        gc.disable()
        try:
            for _ in range(3):
                s.quality_dialog()
                pop = s.quality_panel.pop
                refs = [weakref.ref(w) for w in (s.quality_panel, pop, s.quality_panel.spp)]
                s.quality_dialog()
                self.assertIs(pop, s.quality_panel.pop)
                pop.destroy()
                del pop
                self.root.update()
                self.assertIsNone(s.quality_panel)
                self.assertTrue(all(ref() is None for ref in refs))
        finally:
            if enabled:
                gc.enable()

    def test_update_dialog_and_shutdown_drop_callbacks_without_gc(self):
        enabled = gc.isenabled()
        gc.disable()
        try:
            s = self.s
            s.updates()
            self.root.update()
            service = weakref.ref(s.updater)
            popup = weakref.ref(s.updater.window)
            mode = weakref.ref(s.updater.mode_var)
            s.updater.window.destroy()
            self.root.update()
            self.assertIsNone(mode())
            self.assertIsNone(popup())
            self.assertIsNotNone(service())
            s.retry_action = s.export
            self.root.destroy()
            self.assertIsNone(s.retry_action)
            self.assertIsNone(service())
        finally:
            if enabled:
                gc.enable()

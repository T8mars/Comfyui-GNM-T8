"""Exercise native desktop dialogs and actual local file writes."""
import gc
import json
from pathlib import Path
import tkinter as tk
from unittest.mock import patch
import weakref

from desktop import live_profile_ui as ui
from test_animation import MeshEngine
from test_ui import TkSession, descendants, invoke, take


class TestExchangeUi(TkSession):
    def setUp(self):
        super().setUp()
        self.s.replace(None,take())
        self.wait()
        self.s.show_export()
        self.wait()

    def editor(self):
        refs = []
        build = ui.build_dialog
        def capture(*args):
            editor = build(*args)
            refs.append(weakref.ref(editor))
            return editor
        with patch.object(ui,"build_dialog",side_effect=capture):
            invoke(self.root,"编辑 Live2D 参数映射")
        return self.popup(),refs[0]()

    def load(self, pop, doc):
        file = self.base/"自定义 角色.json"
        file.write_text(json.dumps(doc),encoding="utf-8")
        with patch.object(ui.filedialog,"askopenfilename",return_value=str(file)):
            invoke(pop,"读取角色参数…")
        self.root.update()

    def picker(self, ed, key, query):
        ed.pickers[key].invoke()
        dialog = next(w for w in ed.pop.winfo_children() if isinstance(w,tk.Toplevel))
        dialog.attributes("-alpha",0)
        field, = list(descendants(dialog,tk.Entry))
        field.insert(0,query)
        listing, = list(descendants(dialog,tk.Listbox))
        self.assertEqual(listing.size(),1)
        invoke(dialog,"选择")
        self.root.update()
        return dialog

    def test_read_search_bind_save_restore_and_undo(self):
        pop,ed = self.editor()
        self.load(pop,dict(Parameters=[dict(Id="PARAM_ANGLE_X",Name="左右转头"),
                                       dict(Id="MyLeftEye",Name="左眼开合")]))
        self.assertEqual(ed.rows()["ParamAngleX"]["id"],"PARAM_ANGLE_X")
        self.assertEqual(sum(f.get() for f in ed.flags.values()),1)
        self.assertEqual(ed.calibrate_btn["state"],"disabled")
        self.picker(ed,"ParamEyeLOpen","左眼")
        self.assertEqual(ed.rows()["ParamEyeLOpen"]["id"],"MyLeftEye")
        self.assertEqual(sum(f.get() for f in ed.flags.values()),2)
        conflict = self.picker(ed,"ParamAngleY","左眼")
        self.assertIn("已绑定",self.errors.pop())
        invoke(conflict,"取消")
        ed.fields["ParamAngleX"]["id"].set("Wrong")
        invoke(pop,"应用到工程")
        self.assertIn("角色",self.errors.pop())
        ed.fields["ParamAngleX"]["id"].set("PARAM_ANGLE_X")
        preset = self.base/"定制映射.json"
        with patch.object(ui.filedialog,"asksaveasfilename",return_value=self.base/"模型.model3.json"):
            invoke(pop,"另存预设…")
            self.assertIn("另选",self.errors.pop())
        with patch.object(ui.filedialog,"asksaveasfilename",return_value=preset):
            invoke(pop,"另存预设…")
        self.assertNotIn("自定义",preset.read_text("utf-8"))
        invoke(pop,"解除校验")
        self.assertIsNone(ed.catalog)
        invoke(pop,"恢复默认")
        self.assertEqual(sum(f.get() for f in ed.flags.values()),11)
        with patch.object(ui.filedialog,"askopenfilename",return_value=preset):
            invoke(pop,"载入预设…")
        invoke(pop,"应用到工程")
        self.wait()
        self.assertEqual(self.s.live2d["ParamEyeLOpen"]["id"],"MyLeftEye")
        self.assertFalse(self.s.live2d["ParamAngleZ"]["enabled"])
        saved = self.project()
        self.s.undo()
        self.assertEqual(self.s.live2d["ParamEyeLOpen"]["id"],"ParamEyeLOpen")
        self.s.open_project(saved)
        self.wait()
        self.assertFalse(self.s.live2d["ParamAngleZ"]["enabled"])

    def test_numeric_calibration_empty_and_trace_cleanup(self):
        pop,ed = self.editor()
        variable = ed.fields["ParamAngleX"]["id"]
        self.load(pop,dict(ids=["A"]))
        self.assertFalse(any(f.get() for f in ed.flags.values()))
        invoke(pop,"应用到工程")
        self.assertIn("至少",self.errors.pop())
        self.load(pop,dict(ids=["ParamAngleX","ParamEyeLOpen","Fixed"],count=3,
                           minimumValues=[-25,0,1],maximumValues=[35,1,1],defaultValues=[5,0,1]))
        denied = self.picker(ed,"ParamAngleZ","Fixed")
        self.assertIn("固定",self.errors.pop())
        invoke(denied,"取消")
        invoke(pop,"按角色校准")
        self.assertEqual(ed.rows()["ParamAngleX"]["offset"],5)
        self.assertEqual(ed.rows()["ParamEyeLOpen"]["gain"],-1)
        variable.set("")
        ed.checks["ParamAngleX"].invoke()
        self.assertFalse(ed.rows()["ParamAngleX"]["enabled"])
        self.assertTrue(variable.trace_info())
        invoke(pop,"取消")
        self.root.update()
        self.assertEqual(variable.trace_info(),[])
        ref = weakref.ref(ed)
        del ed
        gc.collect()
        self.assertIsNone(ref())
        self.assertNotIn("enabled",self.s.live2d["ParamEyeLOpen"])

    def test_mapping_dialog_uses_final_size_to_place_actions_on_screen(self):
        pop,ed = self.editor()
        self.root.update()
        for axis,margin in (("x",12),("y",80)):
            dim = "width" if axis=="x" else "height"
            origin = getattr(self.root,"winfo_root"+axis)()
            extent = getattr(self.root,"winfo_"+dim)()
            available = getattr(pop,"winfo_screen"+dim)()-margin
            size = getattr(pop,"winfo_"+dim)()
            pos = getattr(pop,"winfo_root"+axis)()
            if size < available:
                # Client coordinates include the OS-dependent window border
                # and title bar. The initial 1-pixel canvas must never drive
                # placement, which would leave a roughly 200 px displacement.
                target = max(0,min(origin+(extent-size)//2,available-size))
                self.assertLess(abs(pos-target),65)
        invoke(pop,"取消")

    def test_alembic_button_writes_verified_archive_and_manifest(self):
        with patch.object(self.engine,"mesh",MeshEngine().mesh,create=True):
            invoke(self.root,"导出 Alembic 选段 · ABC")
            self.wait()
        folder = self.s.last_export
        self.assertTrue((folder/"manifest.json").is_file())
        self.assertTrue((folder/"performance.abc").is_file())
        report = json.loads((folder/"replay.json").read_text("utf-8"))
        self.assertEqual(report["verified_samples"],10)
        self.assertEqual(report["cut_frames_1based"],[5])

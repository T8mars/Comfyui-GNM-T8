"""Offline coverage for both the native node and Studio motion exporters."""
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np

from gnmstudio import animation
from gnmstudio.animation_clock import write_clocks
from gnmstudio.live_profile import (LIVE2D, calibrate_channel, live2d_mapping,
                                    load_mapping, match_catalog, read_catalog, save_mapping)
from test_animation import curves


class LiveProfiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def file(self, obj, name="binding.json"):
        path = self.folder/name
        path.write_text(json.dumps(obj), encoding="utf-8-sig")
        return path

    def test_preset_manifest_and_12_compatibility(self):
        old = {"ParamAngleX": {"gain": "-0.5", "id": "Yaw"}}
        self.assertEqual(live2d_mapping(old)["ParamAngleX"],
                         dict(id="Yaw", gain=-.5, min=-30., max=30., offset=0.))
        old["ParamEyeLOpen"] = {"enabled": False, "id": "Yaw"}
        complete = live2d_mapping(old)
        out = save_mapping(self.folder/"转头.json", old)
        self.assertNotIn(self.folder.name, out.read_text("utf-8"))
        for file in (self.file(old, "bare.json"), self.file(dict(live2d=old), "manifest.json"), out):
            self.assertEqual(load_mapping(file), complete)
        bad = self.file(dict(format="gnm-live2d-profile", schema=2, live2d=old))
        with self.assertRaises(ValueError):
            load_mapping(bad)

    def test_model_reference_and_aliases(self):
        names = ["PARAM_EYE_L_OPEN", "ParamAngleY", "PARAM_ANGLE_X", "Param-Angle-X", "A"]
        self.file(dict(Parameters=[dict(Id=name, Name="测试") for name in names]), "角色.cdi3.json")
        path = self.file(dict(FileReferences={"DisplayInfo": "./角色.cdi3.json"}))
        catalog = read_catalog(path)
        rows = match_catalog(catalog, {"ParamMouthForm": {"id": "A"}})
        self.assertEqual({k:v["id"] for k,v in rows.items() if v.get("enabled", True)},
                         {"ParamEyeLOpen": names[0], "ParamAngleY": names[1], "ParamMouthForm": "A"})
        self.assertEqual(catalog.labels["A"], "测试")
        for name in ("../x.cdi3.json", "//host/q/test.cdi3.json", "D:/x.cdi3.json",
                     "https://test/q.cdi3.json", "a.cdi3.json:stream.cdi3.json", "nul.cdi3.json", ""):
            with self.subTest(name=name), self.assertRaises(ValueError):
                read_catalog(self.file(dict(FileReferences={"DisplayInfo": name})))

    def test_sdk_limits_and_neutral_calibration(self):
        ids = ["ParamAngleX", "ParamEyeLOpen", "ParamEyeROpen", "ParamMouthOpenY"]
        cat = read_catalog(self.file(dict(ids=ids, count=4, minimumValues=[-25,0,0,0],
                                         maximumValues=[35,1,0,2], defaultValues=[5,0,0,.2])))
        rows = match_catalog(cat)
        self.assertFalse(rows["ParamEyeROpen"]["enabled"])
        self.assertEqual(calibrate_channel(ids[0], cat.limits[ids[0]]),
                         dict(gain=1., offset=5., min=-25., max=35.))
        self.assertEqual(calibrate_channel(ids[1], cat.limits[ids[1]]),
                         dict(gain=-1., offset=1., min=0., max=1.))
        self.assertEqual(calibrate_channel(ids[3], cat.limits[ids[3]]),
                         dict(gain=1.8, offset=.2, min=0., max=2.))
        with self.assertRaises(ValueError):
            calibrate_channel(ids[2], cat.limits[ids[2]])

    def test_two_sided_defaults_at_either_endpoint_keep_both_directions(self):
        for key, (_, low, high) in LIVE2D.items():
            if not low < 0 < high:
                continue
            for rest in (-2., 4., 4.-1.e-8):
                with self.subTest(key=key, rest=rest):
                    p = calibrate_channel(key, (-2., rest, 4.))
                    values = np.array([low, 0., high])*p["gain"] + p["offset"]
                    np.testing.assert_allclose(values, [-2., 1., 4.])
        # Keep a distinct, off-centre rest position when both sides fit.
        self.assertEqual(calibrate_channel("ParamMouthForm", (-1., .25, 1.)),
                         dict(gain=.75, offset=.25, min=-1., max=1.))

    def test_one_sided_eye_and_jaw_calibration_preserves_rest_and_inversion(self):
        for key in ("ParamEyeLOpen", "ParamEyeROpen"):
            self.assertEqual(calibrate_channel(key, (0., 1., 2.)),
                             dict(gain=1., offset=0., min=0., max=2.))
            self.assertEqual(calibrate_channel(key, (-1., -1., 1.)),
                             dict(gain=-2., offset=1., min=-1., max=1.))
        self.assertEqual(calibrate_channel("ParamMouthOpenY", (-1., 1., 1.)),
                         dict(gain=-2., offset=1., min=-1., max=1.))

    def test_calibration_requires_resolvable_player_range(self):
        for limits in ((-1., 0., np.inf), (0., 0., 1.e-10),
                       (1., 1., 1.+1.e-8), (0., 0., 1.e-9)):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                calibrate_channel("ParamMouthForm", limits)

    def test_mouth_form_calibration_export_and_manual_preset_are_independent(self):
        key = "ParamMouthForm"
        cat = read_catalog(self.file(dict(ids=[key], count=1, minimumValues=[-1.],
                                         defaultValues=[1.], maximumValues=[1.])))
        c = curves(5)
        for side in ("l", "r"):
            c["values"][:, c["names"].index("lip_corner_puller_"+side)] = [0,0,0,.5,1]
            c["values"][:, c["names"].index("lip_corner_depressor_"+side)] = [1,.5,0,0,0]

        def exported(name, profile):
            path = self.folder/(name+".motion3.json")
            animation.save_live2d(path, c, profile)
            lines = json.loads(path.read_text("utf8"))["Curves"]
            return next(line["Segments"][1::3] for line in lines if line["Id"] == key)

        manual = {key: dict(gain=2., offset=1.)}
        preset = save_mapping(self.folder/"custom.json", manual)
        rows = match_catalog(cat, manual)
        self.assertEqual(exported("matched", rows), [-1,0,1,1,1,1])
        rows[key].update(calibrate_channel(key, cat.limits[key]))
        expected = [-1,-.5,0,.5,1,1]
        self.assertEqual(exported("fitted", rows), expected)
        self.assertEqual(exported("default", None), expected)
        self.assertEqual(exported("preset", load_mapping(preset)), [-1,0,1,1,1,1])
        self.assertEqual(manual, {key: dict(gain=2., offset=1.)})

    def test_malformed_profiles_and_catalogs(self):
        for row in (dict(enabled=0), dict(id=" "), dict(id="abc\\"), dict(id="a\nb"), dict(min=False),
                    dict(gain=1e39), dict(offset="Infinity"), dict(max=1e-25, min=-1e-25),
                    dict(max=1.0000000003,min=1.),dict(id="ParamEyeROpen"),dict(flag=True)):
            with self.subTest(row=row), self.assertRaises(ValueError):
                live2d_mapping({"ParamAngleX":row})
        with self.assertRaises(ValueError):
            live2d_mapping({k:dict(enabled=False) for k in LIVE2D})
        for doc in (dict(ids=["A","A"]),dict(ids=["A"], count=True),dict(ids=["A"],minimumValues=[]),
                    dict(ids=["A"],minimumValues=[0],maximumValues=[1],defaultValues=[4]),
                    dict(Parameters=[dict(Id="A"),dict(Id="A")]),dict(Parameters=[])):
            with self.subTest(doc=doc), self.assertRaises(ValueError):
                read_catalog(self.file(doc))
        invalid = self.file({})
        invalid.write_text('{"ids":["A"],"ids":["B"]}', encoding="utf8")
        with self.assertRaises(ValueError):
            read_catalog(invalid)

    def test_adaptive_plain_json_and_zero_crossfade(self):
        n = 6000
        c = curves(n)
        c["shots"] = np.arange(n)//77
        c["values"][:,-1] = (np.arange(n)%13)/24
        profile = {k:dict(enabled=False) for k in LIVE2D}
        profile["ParamMouthOpenY"] = dict(id="Mouth", gain=.75, offset=.05)
        main = self.folder/"performance.motion3.json"
        animation.save_live2d(main, c, profile, split_long=True)
        before = main.read_bytes()
        events = []
        report = write_clocks(self.folder, c, np.int32(52), lambda a,b,m: events.append((a,b)))
        self.assertEqual(events, sorted(events))
        self.assertEqual(events[-1][0],events[-1][1])
        self.assertEqual(before, main.read_bytes())
        sync = report["sync"]
        self.assertLessEqual(sync["max_hold_s"],.001)
        self.assertLessEqual(sync["max_hold_ratio"],.02)
        self.assertGreater(sync["segments"],1)
        base = self.folder/sync["folder"]
        spec = json.loads((self.folder/sync["index"]).read_text("utf-8"))
        self.assertEqual(spec["source_first_frame_1based"],52)
        first = 0
        expected = np.r_[c["values"][:,-1]*1.2+.05,c["values"][-1,-1]*1.2+.05]
        for part in spec["segments"]:
            self.assertEqual(part["first_frame_1based"],first+1)
            stop = part["last_frame_1based"]
            doc = json.loads((base/part["file"]).read_text("utf-8"))
            row, = doc["Curves"]
            self.assertEqual(row["Id"],"Mouth")
            seg = row["Segments"]
            self.assertEqual(doc["Meta"]["TotalPointCount"],len(seg[::3]))
            self.assertEqual(doc["Meta"]["TotalSegmentCount"],len(seg[2::3]))
            self.assertEqual(sum(k==2 for k in seg[2::3]),stop//77-first//77)
            keys = np.array(seg[::3], dtype="f")
            poses = np.array(seg[1::3])
            self.assertTrue((np.diff(keys)>0).all())
            clock = np.r_[0.,np.cumsum(np.full(stop-first,1/30,dtype="f"),dtype="f")]
            values = np.interp(clock, keys, poses)
            # motion3 kind 2 holds the old value until the next key.
            pos = np.searchsorted(keys,clock,side="right") - 1
            stepped = np.r_[seg[2::3],0][pos] == 2
            values[stepped] = poses[pos[stepped]]
            np.testing.assert_allclose(values, expected[first:stop+1], rtol=0, atol=1e-8)
            first = stop
        self.assertEqual(first, n)

    def test_interrupt_cleans_variant_and_short_export_has_none(self):
        c = curves(451)
        main = self.folder/"performance.motion3.json"
        animation.save_live2d(main, c, split_long=True)
        def stop(i,n,label):
            if "兼容分段" in label:
                raise InterruptedError()
        with self.assertRaises(InterruptedError):
            write_clocks(self.folder,c,1,stop)
        self.assertFalse((self.folder/"performance_sync").exists())
        self.assertFalse(list(self.folder.glob(".gnm-sync-*")))
        other = self.folder/"single"
        other.mkdir()
        animation.save_live2d(other/main.name, c, split_long=False)
        self.assertNotIn("sync",write_clocks(other,c,1))
        self.assertFalse((other/"performance_sync").exists())

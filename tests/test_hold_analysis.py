"""Timing, exactness and cancellation for optional run-length analysis."""
from unittest import TestCase
import tempfile
from pathlib import Path

import numpy as np
from desktop import hold_analysis as holds
from gnmstudio import takes


def progress(*_):
    pass


def picture():
    return np.full((36, 54, 3), 5, np.uint8)


class Session:
    def __init__(self):
        self.calls = 0

    def analyze(self, images, *, fps, cuts, mode, **kwargs):
        n = len(images)
        self.calls += 1
        self.last = n, cuts
        track = takes.blank(n, 54, 36, fps, mode)
        track.source.update(glr_review={"accepted": n-1, "fallback": 1, "fallback_frames": [n-1]})
        if cuts is not None:
            track.source["cut_frames"] = list(cuts)
        for j in range(n):
            track.valid[j] = bool(images[j].max())
            track.sigmas[j,:,:] = int(track.valid[j])
            track.points[j,:,:] = j
            track.shots[j] = sum(i <= j for i in (cuts or ()))
        take = takes.initialize(track, np.eye(3))
        take.expression[:, 0] = np.arange(n)
        return track, take


class HoldAnalysis(TestCase):
    def test_exact_including_unsampled_pixels_and_no_nonadjacent_merge(self):
        f = picture()
        g = f.copy()
        g[-1, -1, 2] += 1
        images = [f, f, g, g, f, f, f]
        plan = holds.inspect_frames(images, None, progress)
        np.testing.assert_array_equal(plan.starts, [0,2,4])
        np.testing.assert_array_equal(plan.gather, [0,0,1,1,2,2,2])
        self.assertIsNone(plan.reduced_cuts)
        self.assertEqual(plan.summary, dict(frames=7, analyzed=3, reused=4, groups=3, longest=3))
        plan = holds.inspect_frames(images, (1,3,5), progress)
        self.assertEqual(plan.reduced_cuts, (1,3,5))
        self.assertEqual(holds.inspect_frames(images, (), progress).reduced_cuts, ())

    def test_preserve_cut_missing_review_and_expanded_time(self):
        f = picture()
        frames = [f]*3 + [f*0]*3 + [f]*5
        engine = Session()
        track, take = holds.analyze(engine, frames, fps=25, mode='video', cuts=(2,8),
                                    camera=None, box=None, manual=False, progress=progress)
        self.assertEqual(engine.last, (5, (1,4)))
        for t in (track,take):
            np.testing.assert_array_equal(t.valid, [1]*3 + [0]*3 + [1]*5)
            np.testing.assert_array_equal(t.points[:,0,0], [0,0,1,2,2,2,3,3,4,4,4])
            np.testing.assert_array_equal(t.shots, [0]*2 + [1]*6 + [2]*3)
            np.testing.assert_array_equal(t.times, np.arange(11)/25)
        for meta in (track.source, take.source, take.meta):
            self.assertEqual(meta["cut_frames"], [2,8])
            self.assertEqual(meta["glr_review"], dict(accepted=5, fallback=3, fallback_frames=[8,9,10]))
        self.assertFalse(take.interpolated.any())
        np.testing.assert_array_equal(take.expression[:,0], [0,0,1,2,2,2,3,3,4,4,4])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"重复帧.npz"
            takes.save_take(path, take)
            loaded = takes.load_take(path)
            self.assertEqual(take.meta, loaded.meta)
            for k in takes.SHAPES:
                np.testing.assert_array_equal(getattr(loaded,k),getattr(take,k))

    def test_cached_manual_cut_and_review_are_mapped_both_ways(self):
        f = picture()
        frames = [f]*4 + [f+1]*3 + [f+2]*3
        original = Session()
        kwargs = dict(fps=25,mode="video",cuts=(2,),manual=False,box=None,camera=None,progress=progress)
        track,take = holds.analyze(original,frames,**kwargs)

        def predict(reduced,cached,progress,camera):
            self.assertEqual((len(reduced),len(cached)),(4,4))
            self.assertEqual(cached.source["glr_review"]["fallback_frames"],[3])
            self.assertEqual(cached.source["cut_frames"],[1])
            return takes.initialize(cached,np.eye(3))

        original.predict = predict
        t2,a2 = holds.analyze(original,frames,cached=track,**kwargs)
        self.assertEqual(original.calls,1)
        self.assertFalse(track.source["hold_analysis"]["reused_track"])
        self.assertTrue(t2.source["hold_analysis"]["reused_track"])
        self.assertEqual(t2.source["cut_frames"],[2])
        self.assertEqual(a2.meta["glr_review"]["fallback_frames"],[7,8,9])
        self.assertEqual(track.source["glr_review"], t2.source["glr_review"])
        t2.points[-1] = 9
        self.assertFalse(np.array_equal(track.points[-1], t2.points[-1]))
        # Four new samples as before, but a different repeat pattern.
        altered = [f]*5+[f+1]*2+[f+2]*3
        t3,_ = holds.analyze(original,altered,cached=track,**kwargs)
        self.assertEqual(original.calls,2)
        self.assertFalse(t3.source["hold_analysis"]["reused_track"])

    def test_all_same_and_no_matches(self):
        for decimation, count in ((True,1),(False,8)):
            frames = [picture()*(1 if decimation else i+1) for i in range(8)]
            engine = Session()
            track, take = holds.analyze(engine, frames, fps=24, mode='video', cuts=None, manual=False,
                                         camera=None, box=None, progress=progress)
            self.assertEqual(engine.last, (count,None))
            self.assertEqual((len(track),len(take)),(8,8))
            self.assertEqual(track.source['hold_analysis']['analyzed'],count)
            self.assertNotIn("cut_frames", take.meta)
            self.assertEqual(take.meta['glr_review']['fallback'],8 if decimation else 1)

    def test_cancel_scan_bad_cut_or_decode(self):
        engine = Session()
        def cancel(i,n,s):
            if i==4:
                raise InterruptedError
        with self.assertRaises(InterruptedError):
            holds.analyze(engine,[picture()]*9,fps=30,mode='video',progress=cancel,
                          box=None,camera=None,manual=False)
        for frames, cuts in (([],None),([picture()],(1,)),([picture(),picture()[:31]],None),
                             ([picture(),picture().astype(float)],None),([picture()],(0,))):
            with self.assertRaises(ValueError):
                holds.analyze(engine,frames,fps=30,mode='video',progress=progress,
                              box=None,camera=None,manual=False,cuts=cuts)
        self.assertEqual(engine.calls,0)

    def test_reuses_decoder_buffer_and_reads_forward(self):
        class Reader:
            buf = picture()
            keys = []
            def __len__(self):
                return 30
            def __getitem__(self,i):
                self.keys.append(i)
                self.buf[-1,-1,0] = i//10
                return self.buf

        reader = Reader()
        groups = holds.inspect_frames(reader,None,progress)
        np.testing.assert_array_equal(groups.starts,[0,10,20])
        reduced = holds._Retained(reader,groups.starts,progress)
        for _ in range(2):
            reader.keys.clear()
            self.assertEqual([int(reduced[i][-1,-1,0]) for i in range(3)],[0,1,2])
            self.assertEqual(reader.keys,list(range(21)))

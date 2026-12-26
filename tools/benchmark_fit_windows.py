"""Real JAX window boundary stress check with time-expanded First-Take observations."""
import argparse
import copy
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gnmstudio import api
from gnmstudio.takes import SHAPES
from gnmstudio.fitter import _median_residual
from tools.benchmark import Monitor


def sequence(source, n):
    # One continuous synthetic shot. Hold each 10fps observation for three slots
    # at 30fps, reversing at the end of shot 1. This tests sampler boundaries,
    # not landmark tracking at native 30fps.
    indices = np.arange(n) // 3 % 198
    indices = np.minimum(indices, 198 - indices)
    q = source.slice(0, 100)
    assert len(q) == 100 and q.valid.all() and not q.shots.any()
    for k in SHAPES:
        setattr(q, k, getattr(q, k)[indices].copy())
    q.fps = 30.
    q.times = np.arange(n, dtype=np.float64) / q.fps
    return q


def run(args):
    args.output.mkdir(exist_ok=False, parents=True)
    source = api.load_take(args.source)
    engine = api.Engine(args.models)
    head = copy.copy(engine._get('head'))
    head.prune_vertices(np.array(source.meta['landmark_indices']))
    results = []
    for n in args.frames:
        q = sequence(source, n)
        def residual(t):
            return _median_residual(head, t, np.arange(n), vars(t))
        before = residual(q)
        events = []
        def progress(i, total, text):
            if i % args.steps == 0 and (not events or events[-1][0] != i):
                events.append([i, round(perf_counter() - start, 4)])
                print(n, i, total, events[-1][1], text, flush=True)
        with Monitor() as monitor:
            start = perf_counter()
            fitted = engine.refine(q, args.steps, progress, fast_video=args.fast_video)
            elapsed = perf_counter() - start
        report = fitted.meta['refinement']
        assert report['executed_steps'] == (1 + max(1, (n - 2) // 64 + 1)) * args.steps
        assert not report['unchanged_frames']
        assert report['fast_video'] == (args.fast_video and n>1)
        ref = args.output / f'{n}.npz'
        api.save_take(ref, fitted)
        r = api.load_take(ref)
        for name in SHAPES:
            np.testing.assert_array_equal(getattr(r, name), getattr(fitted, name))
        np.testing.assert_array_equal(r.times, q.times)
        after = residual(r)
        sizes = np.linalg.norm(r.expression[1:] - r.expression[:-1], axis=-1)
        edges = [64 * k + 1 for k in range(1, 1 + (n-2)//64)]
        sample = sorted(set([0, n-1] + [i for j in edges for i in range(j-1, min(j+2,n))]))
        data = dict(frames=n, steps=args.steps, elapsed_s=elapsed, events=events,
                    memory=monitor.report(), report=report, before_median_px=float(np.median(before)),
                    after_median_px=float(np.median(after)), after_p95_px=float(np.percentile(after,95)),
                    expression_jump_max=float(np.max(sizes)), new_window_starts=edges,
                    boundary_samples=[dict(frame=i, reprojection_px=float(after[i]),
                                      expression_jump=float(sizes[i-1]) if i else None) for i in sample])
        print(n, data['after_median_px'], 'time', elapsed, flush=True)
        results.append(data)
        (args.output / 'windows.json').write_text(
            json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    engine.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--source', type=Path, default=ROOT/'examples/First-Take/original.npz')
    p.add_argument('--models', type=Path, default=ROOT/'models')
    p.add_argument('--frames', type=int, nargs='+', default=[64, 65, 66, 449, 450])
    p.add_argument('--steps', type=int, default=250)
    p.add_argument('--fast-video',action='store_true', help='use the optional reduced v4 video objective')
    run(p.parse_args())

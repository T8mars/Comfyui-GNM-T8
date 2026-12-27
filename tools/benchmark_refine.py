"""Reproduce a JAX video comparison without mixing timings with validation.

Run once without --fast-video, then again in a fresh process with --fast-video
and --reference pointing to the first output directory. Compare existing
window sweeps with --windows-reference. No input paths or images are logged.
"""
from __future__ import annotations

import argparse
from copy import copy
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gnmstudio._files import file_digest
from gnmstudio import api
from gnmstudio.fitter import _median_residual
from tools.benchmark import Monitor, evaluate, summary


def compare(engine, fitted, reference):
    """Compare all aligned vertices in camera space, not just control points."""
    for k in ('valid', 'times', 'shots', 'points', 'sigmas', 'boxes'):
        np.testing.assert_array_equal(getattr(fitted, k), getattr(reference, k))
    if (fitted.width, fitted.height, fitted.meta['landmark_indices']) != (
            reference.width, reference.height, reference.meta['landmark_indices']):
        raise ValueError('Mismatched cameras or landmark layouts')
    ids = np.flatnonzero(fitted.valid)
    indices = np.asarray(fitted.meta['landmark_indices'])
    head = copy(engine._get('head'))
    head.prune_vertices(indices)
    report = evaluate(fitted, reference, engine)
    for take, key in ((fitted, 'run'), (reference, 'reference')):
        pose = {name: getattr(take, name)[ids] for name in
                ('identity', 'expression', 'rotations', 'translation', 'K')}
        report[key + '_residual_px'] = summary(_median_residual(head, take, ids, pose))
        meta = take.meta['refinement']
        report[key + '_unchanged'] = meta['unchanged_frames']
        report[key + '_steps'] = meta['executed_steps']
    if report['run_steps'] != report['reference_steps']:
        raise ValueError('Different solver budgets')
    return report


def write(path, report):
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), 'utf8')


def measure(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    engine = api.Engine(args.models)
    try:
        if args.windows_reference:
            sweeps = {}
            files = sorted(args.source.glob('*.npz'))
            if not files:
                raise ValueError('Specify the window run directory with --source')
            for path in files:
                fitted = api.load_take(path)
                reference = api.load_take(args.windows_reference / path.name)
                sweeps[path.stem] = data = compare(engine, fitted, reference)
                write(out/'windows-delta.json', sweeps)
                print(path.stem, data['frame_max_mm'], data['absolute_delta']['OpenXR'], flush=True)
            return
        with args.source.open('rb') as stream:
            src = file_digest(stream, 'sha256').hexdigest()
        obj = dict(input_sha256=src, fast_video=args.fast_video, steps=args.steps, runs=[])
        ref = None
        if args.reference:
            data = json.loads((args.reference/'metrics.json').read_text('utf8'))
            if data['input_sha256'] != src or data['steps'] != args.steps:
                raise ValueError('Different reference inputs or presets')
            ref = api.load_take(args.reference/'take.npz')
        take = api.load_take(args.source)
        obj.update(frames=len(take), valid=int(take.valid.sum()))
        previous = None
        for i in range(1 + args.repeats):
            events = []
            def progress(j, total, msg):
                if j and (j % 100 == 0 or j == total) and (not events or events[-1][0] != j):
                    events.append([j, round(perf_counter() - start, 4)])
                    print(i, j, total, events[-1][1], msg, flush=True)
            with Monitor() as monitor:
                start = perf_counter()
                fitted = engine.refine(take, args.steps, progress, fast_video=args.fast_video)
                elapsed = perf_counter() - start
            item = dict(cold=i == 0, elapsed_s=elapsed, memory=monitor.report(), events=events,
                        refinement=fitted.meta['refinement'])
            if not i:
                api.save_take(out/'take.npz', fitted)
                previous = api.load_take(out/'take.npz')
            item['repeat_max_delta'] = {k: float(np.max(np.abs(getattr(fitted, k)-getattr(previous, k))))
                                        for k in ('identity', 'expression', 'rotations', 'translation', 'K')}
            obj['runs'].append(item)
            write(out/'metrics.json', obj)
            print('run', i, 'elapsed', elapsed, 'delta', item['repeat_max_delta'], flush=True)
        if args.repeats:
            obj['hot_median_s'] = float(np.median([r['elapsed_s'] for r in obj['runs'][1:]]))
        if ref is not None:
            obj['comparison'] = detail = compare(engine, previous, ref)
            print('delta', detail['frame_max_mm'], detail['absolute_delta']['OpenXR'], flush=True)
        write(out/'metrics.json', obj)
    finally:
        engine.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--source', type=Path, default=ROOT/'examples/First-Take/original.npz')
    p.add_argument('--models', type=Path, default=ROOT/'models')
    p.add_argument('--steps', type=int, default=250)
    p.add_argument('--repeats', type=int, default=0, help='additional warm runs')
    p.add_argument('--fast-video', action='store_true')
    ref = p.add_mutually_exclusive_group()
    ref.add_argument('--reference', type=Path)
    ref.add_argument('--windows-reference', type=Path)
    options = p.parse_args()
    if options.repeats < 0 or options.steps < 1:
        p.error('Expected positive steps and non-negative warm runs')
    measure(options)

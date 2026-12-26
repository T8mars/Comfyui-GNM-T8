"""Exercise motion3 through an optional, local live2d-py 1.1.1 runtime.

Supply a model3.json for a locally licensed, bound test model. This script
does not download any files, initialize a renderer or record images. Run
only on your own trusted fixtures in a separate validation environment.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


def offline(event, args):
    if event.startswith('socket.'):
        raise PermissionError('Network operations disabled during motion validation')


def read_clock(path, keys):
    """Validate the Studio time sidecar and align actual frames with motion keys."""
    if not path.name.endswith('.motion3.json'):
        raise ValueError('Expected a .motion3.json file')
    csv_file = path.with_name(path.name[:-len('.motion3.json')] + '.clock.csv')
    with csv_file.open(encoding='utf-8-sig', newline='') as fp:
        rows = list(csv.DictReader(fp))
    if (not 2 <= len(rows) <= 200001 or rows[-1]['event'] != 'end' or rows[-1]['frame_1based']
            or any(row['event'] != 'frame' for row in rows[:-1])):
        raise ValueError('Expected frame rows followed by one end row')
    frames = [int(row['frame_1based']) for row in rows[:-1]]
    if frames[0] < 1 or any(frame != frames[0]+i for i,frame in enumerate(frames)):
        raise ValueError('Unexpected Studio frame order')
    seconds = np.array([row['elapsed_s'] for row in rows],np.float64)
    delta = np.array([row['delta_s_float32'] for row in rows],np.float32)
    target = np.array([row['clock_s_float32'] for row in rows],np.float32)
    if (not np.isfinite(seconds).all() or not np.isfinite(delta).all() or not np.isfinite(target).all()
            or delta[0] != 0 or seconds[0] != 0 or (np.diff(seconds) <= 0).any() or (delta[1:] <= 0).any()
            or not np.array_equal(np.cumsum(delta,dtype=np.float32),target)
            or not np.allclose(target,seconds,rtol=np.finfo('f').eps*2,atol=1.e-12)):
        raise ValueError('Invalid Studio playback clock')
    # motion3 keys use fixed nine-decimal seconds. Keep real VFR frames even
    # if their interval and value look like a short hold after a hard cut.
    lookup = {format(t,'.9f'):i for i,t in enumerate(keys)}
    ids = np.array([lookup.get(format(t,'.9f'),-1) for t in seconds])
    if (len(lookup) != len(keys) or ids[0] != 0 or ids[-1] != len(keys)-1 or (np.diff(ids) <= 0).any()):
        raise ValueError('Clock and motion timelines do not match')
    return delta, np.setdiff1d(np.arange(len(keys)),ids)


def evaluate(runtime, model_path, motion_path, *, midpoint=False, clock_csv=False):
    motion = json.loads(motion_path.read_text('utf8'))
    lines = motion['Curves']
    names = [line['Id'] for line in lines]
    reference = np.array([line['Segments'][1::3] for line in lines]).T
    times = np.array(lines[0]['Segments'][0::3])
    kinds = np.array([line['Segments'][2::3] for line in lines]).T
    # A cut may carry a subframe hold just before the next regular key. Test
    # actual playback cadence rather than advancing the player at helper keys.
    guard = np.flatnonzero((kinds[:-1] == 2).all(axis=1)
                           & (reference[1:-1] == reference[2:]).all(axis=1)
                           & (np.diff(times)[1:] < .26 * np.diff(times)[:-1])) + 1
    steps = None
    if clock_csv:
        steps,guard = read_clock(motion_path,times)
        if (not (kinds[guard-1] == 2).all() or not (reference[guard] == reference[guard+1]).all()):
            raise ValueError('CSV skipped an ordinary motion key')
    guard_time = float(np.max(times[guard+1] - times[guard], initial=0.))
    if len(guard):
        reference = np.delete(reference, guard, axis=0)
        times = np.delete(times, guard)
        kinds = np.delete(kinds, guard, axis=0)
    cuts = np.flatnonzero((kinds == 2).all(axis=1)) + 1
    if midpoint:
        cuts *= 2
        samples = np.empty((len(reference)*2-1, len(names)))
        samples[::2] = reference
        samples[1::2] = np.where(kinds == 2, reference[:-1], (reference[1:] + reference[:-1]) / 2)
        reference = samples
        between = np.empty(len(times)*2-1)
        between[::2] = times
        between[1::2] = (times[1:] + times[:-1])/2
        times = between
    model = runtime.Model()
    model.LoadModelJson(str(model_path), False)
    model.SetAutoBlink(False)
    model.SetAutoBreath(False)
    ids = model.GetParamIds()
    missing = sorted(set(names) - set(ids))
    if missing:
        raise ValueError(f'Unbound parameter IDs: {missing}')
    indices = [ids.index(name) for name in names]
    group = 'GNM_validation'
    if group in model.GetMotionGroups():
        raise ValueError('Validation motion group name is already in use')
    index = model.LoadExtraMotion(group, str(motion_path))
    model.StartMotion(group, index, 3)
    rows = []
    clock = np.float32(0)
    drift = 0.
    for i, seconds in enumerate(times):
        # Fix accumulated float32 playback clock drift on subframe checks.
        # The ordinary run uses uncorrected sample durations.
        dt = (np.float32(seconds) - clock if midpoint else
              steps[i] if steps is not None else
              seconds - times[i-1] if i else 0.)
        model.UpdateMotion(float(dt))
        if not i and model.IsMotionFinished():
            raise ValueError('Cubism runtime rejected the motion file')
        clock = np.float32(clock + np.float32(dt))
        drift = max(drift, abs(float(clock)-seconds))
        rows.append([model.GetParamValueByIndex(index) for index in indices])
    errors = np.abs(np.array(rows) - reference)
    angles = np.array([name.startswith('ParamAngle') for name in names])
    fps = motion['Meta']['Fps']
    return dict(samples=len(rows), bound=len(indices), parameters=model.GetParamCount(),
                cut_guards=len(guard), max_guard_ms=1000*guard_time,
                max_clock_drift_frames=float(drift*fps), max_cut_error=float(errors[cuts].max(initial=0.)),
                max_angle_deg=float(errors[:, angles].max(initial=0.)),
                max_other_abs=float(errors[:, ~angles].max(initial=0.)),
                fps=fps, duration=motion['Meta']['Duration'],
                max_abs=float(errors.max()), p95_abs=float(np.percentile(errors, 95)),
                max_by_id=dict(zip(names, errors.max(axis=0).tolist())))


def verify(paths, model, threshold, *, clock_csv=False):
    sys.addaudithook(offline)
    import live2d
    live2d.init()
    report = dict(bridge=live2d.__version__, sdk=live2d.__csm_version__, motions={},
                  threshold=threshold, passed=True)
    try:
        for path in paths:
            primary = 'studio_clock' if clock_csv else 'samples'
            results = {key: evaluate(live2d, model, path, midpoint=mid, clock_csv=clock_csv)
                       for key, mid in ((primary, False), ('including_half_frames', True))}
            report['motions'][path.name] = results
            for label, data in results.items():
                print(path.name, label, data['samples'], 'max_abs', data['max_abs'], flush=True)
                if not data['max_abs'] <= threshold:
                    report['passed'] = False
    finally:
        live2d.dispose()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--motion', type=Path, nargs='+', required=True)
    parser.add_argument('--threshold', type=float, default=0.001)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--clock-csv', action='store_true',
                        help='Use the companion .clock.csv exported by Studio for whole-frame playback')
    options = parser.parse_args()
    if not np.isfinite(options.threshold) or options.threshold < 0:
        parser.error('Expected a non-negative, finite threshold')
    if len({p.name for p in options.motion}) != len(options.motion):
        parser.error('Please use different motion filenames')
    report = verify([p.resolve() for p in options.motion], options.model.resolve(), options.threshold, clock_csv=options.clock_csv)
    with options.report.open('x', encoding='utf8') as out:
        json.dump(report, out, indent=2, allow_nan=False)
    if not report['passed']:
        sys.exit('FAIL Cubism Native motion error above threshold. See the report for clock drift.')
    print('PASS Cubism Native motion round trip')

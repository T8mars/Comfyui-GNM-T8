"""Optional local Live2D motion and animated glTF exporters."""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import numpy as np
from scipy.spatial.transform import Rotation
from .takes import atomic
from .live_profile import live2d_mapping
from .gltf import binary_scene
from .render import _geometry, _normals, save_mesh

def _timestamps(seconds, fps, n, *, hold_last=False, last_duration=None):
    """Both target runtimes store key times in single precision."""
    if not 1 <= n <= 200000 or not 0 < fps <= 10000:
        raise ValueError('帧数或帧率超出动画支持范围')
    times = np.asarray(seconds, dtype=np.float64)
    if times.shape != (n,) or not np.isfinite(times).all():
        raise ValueError('时间戳数量不符或存在无效时间')
    times = times - times[0]  # Never change the input take / cached OpenXR curves.
    if hold_last:
        if last_duration is None:
            last_duration = 1 / fps
        if (isinstance(last_duration, (bool, np.bool_)) or
                not isinstance(last_duration, (int, float, np.integer, np.floating))
                or not math.isfinite(last_duration) or last_duration <= 0):
            raise ValueError('末帧持续时间必须为正数')
        times = np.r_[times, times[-1] + last_duration]
    if (times[-1] > np.finfo('f').max or not np.isfinite(times).all()
            or (hold_last and (fps < 1e-9 or (np.diff(times) < 1e-9).any()))
            or (np.diff(times.astype('f')) <= 0).any()):
        raise ValueError('动画时间戳应严格递增，请检查帧率和片段长度')
    return times


def _valid_frames(flags, n):
    flags = np.asarray(flags)
    return flags.shape == (n,) and flags.dtype.kind in 'biuf' and np.all(flags == 1)


def _glb_times(seconds, step):
    """Use the last representable instant at each original STEP sample."""
    result = seconds.astype('<f4')
    if step:
        # Blender converts float32 seconds to scene frames. Rounding a STEP
        # key into the future can display the previous pose for a full frame.
        # Shift only upward-rounded times, by exactly one representable unit.
        future = result > seconds
        result[future] = np.nextafter(result[future], np.float32(0))
        if (np.any(result[1:] <= result[:-1]) or
                np.any(result[1:] <= (seconds[1:] + seconds[:-1]) * .5)):
            raise ValueError('GLB 时间戳过密，切镜无法准确定位，请缩短片段')
    return result


def _shot_ids(values, n):
    shots = np.asarray(values)
    if (shots.shape != (n,) or shots.dtype.kind not in 'iu' or np.any(shots < 0)
            or np.any(shots[1:] < shots[:-1])):
        raise ValueError('动画镜头编号应为按帧排列的递增或相同的非负整数')
    return shots


def _motion_channels(curves, n):
    """Convert bounded blocks instead of duplicating the full 68-channel project."""
    names = curves['names']
    if (isinstance(names, str) or not all(isinstance(name, str) for name in names)
            or len(set(names)) != len(names)):
        raise ValueError('OpenXR 通道名称无效或重复')
    raw, rotations = curves['values'], curves['rotations']
    if len(raw) != n or len(rotations) != n:
        raise ValueError('OpenXR 通道、旋转和帧数不一致')
    result = {}
    for start in range(0, n, 2048):
        stop = min(n, start + 2048)
        block = _motion_block(names, raw[start:stop], rotations[start:stop], stop - start)
        if start == 0 and stop == n:
            return block
        for name, (values, lo, hi) in block.items():
            if start == 0:
                result[name] = np.empty(n, dtype=float), lo, hi
            result[name][0][start:stop] = values
    return result


def _motion_block(names, raw, rotations, n):
    values = np.asarray(raw, dtype=float)
    rot = np.asarray(rotations, dtype=float)
    if (values.shape != (n, len(names))
            or rot.shape != (n, 4, 3) or not np.isfinite(values).all()
            or not np.isfinite(rot).all()):
        raise ValueError('OpenXR 通道、旋转和帧数据不一致或包含无效数值')
    lookup = dict(zip(names, values.T))
    def avg(base): return (lookup[base+'_l']+lookup[base+'_r'])*.5
    # Compose neck + head. Remove the camera-space rest rotation before Cubism mapping.
    R=Rotation.from_rotvec(rot[:,0])*Rotation.from_rotvec(rot[:,1])
    xyz=(Rotation.from_rotvec([math.pi,0,0]).inv()*R).as_euler('xyz',degrees=True)
    # Cubism +X looks screen-right. OpenXR's left is the actor's left.
    # Tilt towards screen-right is clockwise and thus negative about local Z.
    return {
        'ParamAngleX':(xyz[:,1],-30,30),'ParamAngleY':(-xyz[:,0],-30,30),
        'ParamAngleZ':(-xyz[:,2],-30,30),
        'ParamEyeLOpen':(1-lookup['eyes_closed_l'],0,1),
        'ParamEyeROpen':(1-lookup['eyes_closed_r'],0,1),
        'ParamEyeBallX':(avg('eyes_look_left')-avg('eyes_look_right'),-1,1),
        'ParamEyeBallY':(avg('eyes_look_up')-avg('eyes_look_down'),-1,1),
        'ParamMouthOpenY':(lookup['jaw_drop']*1.6,0,1),
        'ParamMouthForm':(avg('lip_corner_puller')-avg('lip_corner_depressor'),-1,1),
        'ParamBrowLY':(lookup['outer_brow_raiser_l']-lookup['brow_lowerer_l'],-1,1),
        'ParamBrowRY':(lookup['outer_brow_raiser_r']-lookup['brow_lowerer_r'],-1,1),
    }


def _decimal(x):
    # Cubism Native's JSON reader rejects Python's legal JSON literals like 1e-06.
    # Fixed precision keeps sub-pixel values instead of chopping small values to zero.
    if x == 0:
        return '0'
    if x == 1:
        return '1'
    value = format(float(x), '.9f').rstrip('0').rstrip('.')
    return '0' if value == '-0' else value


def _motion_labels(times):
    """Keep ordinary motion3 text stable, but never merge distinct player keys."""
    labels = [_decimal(t) for t in times]
    stored = np.asarray(labels, dtype='f')
    if np.any(np.diff(stored) <= 0):
        # At a float32 midpoint, nine-place text can round a key onto its
        # neighbour even though the two original timestamps were distinct.
        # Keep decimal notation for Native's parser. Recheck the actual text.
        for i in np.flatnonzero(stored != np.asarray(times, dtype='f')):
            labels[i] = np.format_float_positional(float(times[i]), trim='-')
        if np.any(np.diff(np.asarray(labels, dtype='f')) <= 0):
            raise ValueError('Live2D 关键帧时间过密，请缩短选段')
    return labels


def _cut_guards(times, shots, labels=None):
    """Avoid a one-frame lag when a float32 player accumulates frame durations.

    Keep the original timestamps and values. Only at hard cuts, add a step to
    the new value just before the sample, followed by a short constant hold.
    The normal guard is 0.5% of a frame. If a reference float32 player at
    source cadence falls behind, cover its lag locally at each cut. Cap the
    shift at 0.2 frames and 10 ms. Never change ordinary interpolated samples.
    """
    guards = {}
    cuts = np.flatnonzero(np.diff(shots))
    if not len(cuts):
        return guards
    clock = np.cumsum(np.diff(times).astype('f'), dtype='f')
    for i in cuts:
        start, stop = times[i:i+2]
        span = stop - start
        lag = max(0., stop - float(clock[i]))
        edge = stop - min(.2 * span, .010, .005 * span + lag)
        # A sub-nanosecond guard can round back to the key itself on disk.
        # Test the actual serialized times rather than the float64 intermediates.
        label = _decimal(edge)
        left, right = labels[i:i+2] if labels is not None else (_decimal(start), _decimal(stop))
        if np.float32(left) < np.float32(label) < np.float32(right):
            guards[i] = '2,' + label + ','
    return guards


def _mapped_channels(channels, mapping):
    """Convert one active channel at a time. Validation precedes any writes."""
    for name, (signal, _, _) in channels.items():
        row = mapping[name]
        dest = row['id']
        with np.errstate(over='ignore', invalid='ignore'):
            signal = signal * row['gain'] + row['offset']
        if not np.isfinite(signal).all():
            raise ValueError(f'Live2D 参数 {dest} 超出数值范围')
        yield dest, np.clip(signal, row['min'], row['max'])


def save_live2d(path, curves, mapping=None, progress=None, *, split_long=False):
    """Write motion3. Optionally include short parts for float-clock players."""
    try:
        n = len(curves['valid'])
        if not _valid_frames(curves['valid'], n):
            raise ValueError('Live2D 导出前请修补无效帧或选择有效区间')
        fps = float(curves['fps'])
        times = _timestamps(curves['times'], fps, n, hold_last=True,
                            last_duration=curves.get('source_last_duration_seconds'))
        shots = _shot_ids(curves['shots'] if 'shots' in curves else np.zeros(n, int), n)
        channels = _motion_channels(curves, n)
    except KeyError as exc:
        raise ValueError(f'生成 Live2D 所需的 OpenXR 字段或通道缺失 {exc}') from exc
    except (TypeError, OverflowError) as exc:
        raise ValueError('Live2D 需要有效的帧率、OpenXR 通道和时间轴') from exc
    mapping = live2d_mapping({} if mapping is None else mapping)
    channels = {k: v for k, v in channels.items() if mapping[k].get('enabled', True)}
    path = Path(path)
    part_frames = 450
    split = split_long and n > part_frames
    units = n * len(channels)
    if not split:
        _write_motion(path, times, fps, shots, channels, mapping, progress, 0, units)
        return path

    name = path.name[:-len('.motion3.json')] if path.name.lower().endswith('.motion3.json') else path.stem
    parts = path.with_name(name + '_segments')
    if parts.exists():
        raise FileExistsError('分段目录已存在，请另选导出位置或文件名')
    path.parent.mkdir(parents=True, exist_ok=True)
    # Prepare both products on the destination volume. A failed or cancelled
    # export must leave an existing motion file and any user data untouched.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        main = Path(tmp) / 'main.motion3.json'
        staging = Path(tmp) / 'parts'
        staging.mkdir()
        _write_motion(main, times, fps, shots, channels, mapping, progress, 0, units*2)
        index = dict(schema=1, fps=fps, frames=n, duration_s=float(times[-1]), segments=[])
        for number, start in enumerate(range(0, n, part_frames), 1):
            stop = min(n, start+part_frames)
            # Share the boundary key with the next part. This preserves linear
            # interpolation or a hard cut, including for variable frame times.
            keys = slice(start, stop+1)
            local = times[keys] - times[start]
            segment = {name: (values[keys], lo, hi) for name, (values, lo, hi) in channels.items()}
            file = f'part_{number:04d}.motion3.json'
            _write_motion(staging / file, local, fps, shots[keys], segment, mapping, progress,
                          units + start*len(channels), units*2)
            index['segments'].append(dict(file=file, first_frame_1based=start+1, last_frame_1based=stop,
                                          start_s=float(times[start]), duration_s=float(local[-1])))
        (staging / 'index.json').write_text(json.dumps(index, indent=2, allow_nan=False), encoding='utf-8')
        staging.rename(parts)
        try:
            main.replace(path)
        except OSError:
            parts.rename(staging)
            raise
    return path


def _motion_header(duration, fps, count, segment_count, *, duration_label=None):
    # Explicit 0s prevent the SDK default 1-second fade from erasing short takes.
    meta = dict(Loop=False, AreBeziersRestricted=True, FadeInTime=0, FadeOutTime=0,
                CurveCount=count, TotalSegmentCount=segment_count*count,
                TotalPointCount=(segment_count+1)*count,
                UserDataCount=0, TotalUserDataSize=0)
    prefix = '{"Duration":' + (duration_label or _decimal(duration)) + ',"Fps":' + _decimal(fps) + ','
    meta = prefix + json.dumps(meta, separators=(',', ':'))[1:]
    return '{"Version":3,"Meta":' + meta + ',"Curves":[\n'


def _write_motion(path, times, fps, shots, channels, mapping, progress, offset, total):
    n = len(times) - 1
    count = len(channels)
    segments = _motion_labels(times)
    guards = _cut_guards(times, shots, segments)
    # Reuse the timestamp buffer. A long motion can contain 200,000 keys.
    for i in range(1, n+1):
        cut = i < len(shots) and shots[i] != shots[i-1] and i-1 not in guards
        segments[i-1] = ('2,' if cut else '0,') + segments[i] + ','
    last = segments.pop()
    with atomic(path) as tmp, tmp.open('w', encoding='utf-8', newline='\n') as out:
        out.write(_motion_header(times[-1], fps, count, n + len(guards), duration_label=last))
        for channel, (dest, values) in enumerate(_mapped_channels(channels, mapping)):
            if channel:
                out.write(',\n')
            out.write('{"Target":"Parameter","Id":' + json.dumps(dest, ensure_ascii=False))
            out.write(',"Segments":[0,' + _decimal(values[0]))
            for start in range(0, n, 1024):
                if progress:
                    progress(offset + channel*n + start, total,
                             '写入 Live2D 分段曲线' if offset else '写入 Live2D 表演曲线')
                stop = min(n, start+1024)
                # Format plain floats in bounded blocks. The very last segment
                # either holds its final sample or reaches the next part's key.
                samples = values[start+1:stop+1].tolist()
                if len(samples) < stop - start:
                    samples.append(float(values[-1]))
                chunk = []
                for i, sample in enumerate(samples, start):
                    value = _decimal(sample)
                    if i in guards:
                        chunk.append(',' + guards[i] + value)
                    chunk.append(',' + segments[i] + value)
                out.write(''.join(chunk))
            out.write(']}')
        out.write('],"UserData":[]}\n')
        if progress:
            done = offset + count*n
            progress(done, total, 'Live2D 动作完成' if done == total else '正在写入 Live2D 分段')


def save_animation(path, engine, take, progress=None, *, sparse_weights=None):
    """Export Y-up morphs. Request sparse_weights=False for legacy readers."""
    if sparse_weights is not None and type(sparse_weights) is not bool:
        raise ValueError('稀疏权重应使用 True、False 或 None')
    n = len(take)
    if not _valid_frames(take.valid, n):
        raise ValueError('动画导出前请修补无效帧或选择连续有效片段')
    shots = _shot_ids(take.shots, n)
    if n > 4096:
        raise ValueError('动画 GLB 每段最多 4096 帧，请分段导出')
    if Path(path).suffix.lower() != '.glb':
        raise ValueError('动画网格文件扩展名必须是 .glb')
    seconds = _timestamps(take.times, float(take.fps), n)
    if progress:
        progress(0, n, '准备动画 GLB')
    if n == 1:
        v, f = engine.mesh(take)
        if progress:
            progress(1, 1, '写入单帧静态 GLB')
        return save_mesh(path, v, f)
    base, faces = _geometry(*engine.mesh(take, 0))
    if not faces.size:
        raise ValueError('动画缺少三角网格')
    gl = np.array([1, -1, -1], '<f4')
    base_normals = _normals(base, faces).astype('<f4') * gl
    base = base.astype('<f4') * gl
    cuts = np.flatnonzero(np.diff(shots)) + 1
    # A single glTF sampler has a single interpolation mode. A multi-shot take
    # must not cross-fade two subjects, including when played at another rate.
    interpolation = 'STEP' if take.mode == 'video' and cuts.size else 'LINEAR'
    times = _glb_times(seconds, interpolation == 'STEP')
    # The stock engine is deterministic from its four parameter arrays. Its
    # vertex cache is intentionally small, while a repeated take may be long.
    # Keep only a token -> accessor pair, never another full mesh per frame.
    # Custom engines can depend on the frame number or change the topology.
    from .api import Engine
    token = (Engine._mesh_token if type(engine) is Engine and
             getattr(engine.mesh, '__func__', None) is Engine.mesh else None)
    first = token(take, 0) if token else None
    with binary_scene(path, 'GNM Head', frames=n) as scene:
        attributes = dict(POSITION=scene.write(base), NORMAL=scene.write(base_normals))
        indices = scene.write(faces.astype('<u4').ravel(), 'SCALAR', 34963)
        targets = []
        shared = {}
        for i in range(1, n):
            if progress:
                progress(i, n, '生成 GLB 变形帧')
            key = token(take, i) if token else None
            if key is not None and key == first and key not in shared:
                shared[key] = dict(POSITION=scene.write(np.zeros_like(base)),
                                   NORMAL=scene.write(np.zeros_like(base_normals)))
            if key not in shared:
                v, f = _geometry(*engine.mesh(take, i))
                if v.shape != base.shape or not np.array_equal(f, faces):
                    raise ValueError('网格拓扑在片段内发生改变')
                # Never merge rounded poses. For nonstandard engines use exact
                # evaluated positions and check every frame's topology.
                if key is None:
                    key = hashlib.sha256(np.ascontiguousarray(v)).digest()
                if key not in shared:
                    shared[key] = dict(POSITION=scene.write(v.astype('<f4') * gl - base),
                                       NORMAL=scene.write(_normals(v, f).astype('<f4') * gl - base_normals))
            targets.append(shared[key])
        ti = scene.write(times, 'SCALAR', None)
        wt = scene.weights(n, sparse=sparse_weights)
        scene.mesh['primitives'].append(dict(attributes=attributes, indices=indices,
                                             targets=targets, material=0))
        scene.mesh.update(weights=[0.] * (n-1),
                          extras=dict(targetNames=[f'Frame_{i:05d}' for i in range(2, n+1)]))
        scene.doc['materials'] = [dict(doubleSided=True, pbrMetallicRoughness=dict(
            baseColorFactor=[0.79, 0.78, 0.76, 1], metallicFactor=0, roughnessFactor=0.72))]
        scene.doc['animations'] = [dict(
            name='Performance',
            extras=dict(fps=float(take.fps), frames=n, cutIndices=cuts.tolist()),
            samplers=[dict(input=ti, output=wt, interpolation=interpolation)],
            channels=[dict(sampler=0, target=dict(node=0, path='weights'))])]
        if progress:
            progress(n, n, '动画 GLB 完成')
    return Path(path)

"""Map 33 single-camera observations to the articulated GNM v4 Body.

Each limb solves in its parent's instantaneous frame. Segment lengths come
from the selected Body bind pose, never from a noisy per-frame detection.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from . import body_recovery as recovery
from .body import identity_coefficients
from .body_motion import Motion, MAX_FRAMES, _depth_settings


def _length(a):
    return np.linalg.norm(a, axis=-1)


def _unit(v, fallback):
    mag = _length(v)[..., None]
    return np.where(mag > 1e-7, v / np.maximum(mag, 1e-7), fallback)


def _dot(a, b):
    return np.sum(a * b, axis=-1)


def _turn(v):
    return Rotation.from_rotvec(np.ascontiguousarray(v).reshape(-1, 3)).as_matrix().reshape(*v.shape, 3)


def _vectors(m):
    return Rotation.from_matrix(np.ascontiguousarray(m).reshape(-1, 3, 3)).as_rotvec().reshape(m.shape[:-1])


def _apply(m, v):
    return (m @ np.asarray(v)[..., None])[..., 0]


def _inv(m):
    return m.swapaxes(-2, -1)


def _frame(x, up):
    x = _unit(x, np.array([1., 0., 0.]))
    side = np.where((np.abs(x[..., 1]) > .8)[..., None], [0., 0., 1.], [0., 1., 0.])
    z = _unit(np.cross(x, up), _unit(np.cross(x, side), [0., 0., 1.]))
    return np.stack((x, np.cross(z, x), z), axis=-1)


def _swing(a, b, limit=np.pi, amount=1.):
    """Shortest arc. Make the exact antipode finite and deterministic."""
    a = _unit(a, [1., 0., 0.])
    b = _unit(b, a)
    cross = np.cross(a, b)
    angle = np.minimum(np.arctan2(_length(cross), _dot(a, b)), limit) * amount
    side = np.where((np.abs(a[..., 1]) > .8)[..., None], [0., 0., 1.], [0., 1., 0.])
    axis = _unit(cross, _unit(np.cross(a, side), [0., 0., 1.]))
    return _turn(axis * np.asarray(angle)[..., None])


def _fraction(rotation, amount, limit=np.pi):
    v = _vectors(rotation)
    amount = np.minimum(limit / np.maximum(_length(v), 1e-7), 1.) * amount
    return _turn(v * np.asarray(amount)[..., None])


def _reliability(probability):
    return np.clip((probability - .12) / .5, 0., 1.)


def _foot_rotation(direction, pitch):
    """Sole-facing frame. Keep heel/forefoot pitch separate from ankle height."""
    yaw = np.arctan2(direction[:, 0], direction[:, 2])
    zeros = np.zeros_like(yaw)
    return _turn(np.column_stack([zeros, yaw, zeros])) @ _turn(np.column_stack([-pitch, zeros, zeros]))


def _limb(bind, parent, i, j, k, a, b, c, vis, *, arm):
    # First point the proximal segment along the target. A single segment
    # supplies no information about twist. A bent limb adds a second axis.
    first = bind[j] - bind[i]
    second = bind[k] - bind[j]
    swing = _swing(_apply(parent, first), b - a, np.deg2rad(162), _reliability(vis[:, 0]))
    upper = swing @ parent
    axis = _unit(_apply(upper, first), [0., -1., 0.])
    pole = _apply(upper, [0., 0., 1. if arm else -1.])
    side = _unit(np.cross(axis, pole), [1., 0., 0.])
    pole = np.cross(side, axis)
    target = _unit(c - b, axis)
    bend = _length(np.cross(target, axis))
    angle = np.arctan2(_dot(side, target), _dot(pole, target))
    bound = np.deg2rad(104 if arm else 65)
    # Fade toward an untwisted limb near extension. Suppress a discontinuity
    # at the +/-pi wrap when the pose plane is seen edge-on or inverted.
    angle = np.clip(angle, -bound, bound) * np.clip((np.pi - np.abs(angle)) / .42, 0., 1.)
    strength = np.clip((bend - .12) / .38, 0., 1.) * _reliability(vis[:, 1])
    upper = _turn(axis * (angle * strength)[:, None]) @ upper
    # Solve the distal joint in the resulting frame. Exact target directions
    # are retained for visible segments within the anatomical limits.
    lower = _swing(_apply(upper, second), c - b, np.deg2rad(156), _reliability(vis[:, 1])) @ upper
    return _inv(parent) @ upper, _inv(upper) @ lower, lower


def _solve_batch(model, base, bind, p, prob):
    """p is in GNM world axes, +X toward subject left, +Y up, +Z forward."""
    size = len(p)
    ids = {name: i for i, name in enumerate(model.joint_names)}
    if len(ids) != 64 or ids.get("hips") != 0:
        raise ValueError("需使用 GNM Body v4 关节顺序")
    rest = model.bone_aligned_to_world_aligned_rotations(np.deg2rad(base.degrees.astype(float)))
    local = np.broadcast_to(_turn(rest), (size, 64, 3, 3)).copy()
    hips = (p[:, 23] + p[:, 24]) * .5
    shoulders = (p[:, 11] + p[:, 12]) * .5
    up = _unit(shoulders - hips, [0., 1., 0.])
    # Pelvic inclination and shoulder inclination are independent. Allocate
    # the relative trunk rotation across the three actual GNM spine joints.
    hip_dir = bind[ids["left_leg"]] - bind[ids["right_leg"]]
    shoulder_dir = bind[ids["left_arm"]] - bind[ids["right_arm"]]
    root = _frame(p[:, 23] - p[:, 24], .3 * up + [0., .7, 0.]) @ _inv(_frame(hip_dir, [0., 1., 0.]))
    chest = _frame(p[:, 11] - p[:, 12], up) @ _inv(_frame(shoulder_dir, [0., 1., 0.]))
    local[:, 0] = root
    spine = _inv(root) @ chest
    for name, fraction in (("spine_1", .42), ("spine_2", .34), ("spine_3", .24)):
        local[:, ids[name]] = _fraction(spine, fraction)

    # The head uses the ear baseline and a forward axis toward the nose.
    # At low visibility or in profile gradually follow the chest instead.
    face_x = p[:, 7] - p[:, 8]
    forward = p[:, 0] - (p[:, 7] + p[:, 8]) * .5
    head = _frame(face_x, np.cross(forward, face_x))
    strength = (_reliability(prob[:, [0, 7, 8]].min(axis=1)) *
                np.clip((_length(face_x) - .035) / .055, 0., 1.))
    neck = _inv(chest) @ head
    local[:, ids["neck"]] = _fraction(neck, .42 * strength, np.deg2rad(83))
    local[:, ids["head"]] = _fraction(neck, .58 * strength, np.deg2rad(83))

    for side, offset in (("left_", 0), ("right_", 1)):
        sign = 1 if offset == 0 else -1
        shoulder, arm, elbow, hand = [ids[side + k] for k in ("shoulder", "arm", "elbow", "hand")]
        a, b, c = 11 + offset, 13 + offset, 15 + offset
        vector = _unit(p[:, b] - p[:, a], [0., -1., 0.])
        lift = np.clip((_dot(vector, up) + .45) * .30, 0, .40) * _reliability(prob[:, b])
        local[:, shoulder] = _turn(np.column_stack([0 * lift, 0 * lift, lift * sign]))
        plane = chest @ local[:, shoulder]
        visible = np.minimum(prob[:, [a, b]], prob[:, [b, c]])
        local[:, arm], local[:, elbow], lower = _limb(
            bind, plane, arm, elbow, hand, p[:, a], p[:, b], p[:, c], visible, arm=True)
        index, pinky = 19 + offset, 17 + offset
        palm = .5 * (p[:, index] + p[:, pinky]) - p[:, c]
        direction = bind[ids[side + "hand_middle_2"]] - bind[hand]
        reliable = _reliability(prob[:, [index, pinky, c]].min(axis=1))
        local[:, hand] = _swing(direction, _apply(_inv(lower), palm), np.deg2rad(65), reliable)

        leg, knee, foot, toe = [ids[side + k] for k in ("leg", "knee", "foot", "toe_base")]
        a, b, c, end = 23 + offset, 25 + offset, 27 + offset, 31 + offset
        visible = np.minimum(prob[:, [a, b]], prob[:, [b, c]])
        local[:, leg], local[:, knee], shin = _limb(
            bind, root, leg, knee, foot, p[:, a], p[:, b], p[:, c], visible, arm=False)
        foot_vector = _unit(p[:, end] - p[:, 29 + offset], [0., 0., 1.])
        # The ankle sits above the sole. Using the ankle-to-toe direction
        # directly here tends to point feet at the floor, especially in a squat.
        target = _foot_rotation(foot_vector, np.clip(foot_vector[:, 1], -.7, .7) * .55)
        reliable = _reliability(prob[:, [c, end]].min(axis=1))
        local[:, foot] = _fraction(_inv(shin) @ target, reliable, np.deg2rad(90))
        local[:, toe] = np.eye(3)

    angles = model.world_aligned_to_bone_aligned_rotations(_vectors(local))
    return np.rad2deg(angles).astype("f")


def _smooth(data, weight, times, radius, interval):
    """Symmetric confidence-weighted filter with actual frame times."""
    if not radius or len(data) == 1:
        return data
    sigma = max(.001, min(.1, interval * (.55 * radius + .15)))
    out = np.zeros_like(data)
    total = np.zeros_like(weight)
    for j in range(-min(radius, len(data) - 1), min(radius, len(data) - 1) + 1):
        dst = slice(max(0, -j), len(data) - max(0, j))
        src = slice(max(0, j), len(data) + min(0, j))
        distance = (times[src] - times[dst]) / sigma
        gain = (np.exp(-.5 * distance**2)[:, None] * weight[src]).astype("f")
        out[dst] += data[src] * gain[..., None]
        total[dst] += gain
    return out / np.maximum(total[..., None], 1e-6)


def _calibrate(observations, world):
    """Fuse apparent directions and monocular depth while keeping metric bone lengths."""
    xy = observations[:, :, :2]
    hip = (xy[:, 23] + xy[:, 24]) * .5
    centered = xy - hip[:, None]
    a = np.array([11, 12, 11, 12, 13, 14, 23, 24, 25, 26])
    b = np.array([23, 24, 13, 14, 15, 16, 25, 26, 27, 28])
    pixels = _length(xy[:, a] - xy[:, b])
    metric = _length(world[:, a, :2] - world[:, b, :2])
    visible = observations[:, :, 2] >= recovery._THRESHOLD
    supported = visible[:, a] & visible[:, b] & (pixels >= 3)
    scale = recovery._median(np.where(supported, metric / np.maximum(pixels, 1), np.nan), .003)
    scale = np.clip(scale, 1e-6, .2)
    camera = world.copy()
    camera[:, :, :2] = .5 * (camera[:, :, :2] + centered * scale[:, None, None])
    camera *= [1, -1, -1]
    return camera, hip, scale


def _contact_bridge(model, bind, legs, target, visible, gaps, times, translation, degrees, progress):
    """Infer the pelvis and knee bend across brief, bounded losses of foot contact."""
    # Endpoint root estimates must be computed before in-place IK.
    # Otherwise a gap that crosses a 512-frame block changes the pose.
    pos = np.searchsorted(visible, gaps)
    a, b = visible[pos-1], visible[pos]
    before = visible[np.maximum(0, pos-2)]
    after = visible[np.minimum(len(visible)-1, pos+1)]
    anchors, inverse = np.unique(np.concatenate((a, b, before, after)), return_inverse=True)
    roots = np.empty((len(anchors), 3))
    knees = np.empty((len(anchors), 2, 3))
    for start in range(0, len(anchors), 512):
        if progress:
            progress(start, len(anchors), "正在检查遮挡前后的落脚点")
        rows = anchors[start:start+512]
        fk = _leg_positions(model, bind, legs, degrees[rows])
        knees[start:start+512] = fk[:, :, 1]
        roots[start:start+512] = (target-fk[:, :, 2]).mean(axis=1)
    left, right, pre, post = np.split(roots[inverse], 4)
    span = times[b]-times[a]
    mix = (times[gaps]-times[a]) / span
    bridge = left + (right-left) * mix[:, None]
    da, db = times[a]-times[before], times[after]-times[b]
    # Use a limited Hermite correction for clear motion. At high frame
    # rates extrapolating a one-pixel error over a long gap is unstable.
    trusted = ((a-before == 1) & (after-b == 1) & (da <= .36) & (db <= .36)
               & (span <= 8*np.minimum(da, db)) & (abs(right[:, 1]-left[:, 1]) > .06))
    rise = (left-pre) * (span/np.maximum(.001, da))[:, None]
    fall = (post-right) * (span/np.maximum(.001, db))[:, None]
    change = right-left
    curve = (rise-change)*(1.-mix[:, None]) - (fall-change)*mix[:, None]
    correction = np.clip(.7 * curve * (mix*(1.-mix)*trusted)[:, None], -.05, .05)
    bridge[:, [0, 2]] += correction[:, [0, 2]]
    # The pelvis is still measured. Keep substantial vertical motion
    # (e.g. the lowest point of a squat), suppress pixel-scale noise.
    y = translation[:, 1]
    dy = (y[gaps]-y[a]) - mix*(y[b]-y[a])
    bridge[:, 1] += np.clip(dy, -.12, .12) * np.clip((abs(dy)-.02)/.03, 0., 1.)
    # Predict the bend plane from the last and next reliable knees.
    # The second leg keeps its own pose if only one side was hidden.
    left, right = np.split(knees[inverse[:2*len(a)]], 2)
    bend = left + (right-left) * mix[:, None, None]
    return bridge, bend


def _moves_together(footmarks, hips, scale):
    """Detect small shared image translations below the ordinary step threshold."""
    if len(hips) < 12:
        return False
    # Both feet must follow the pelvis with similar direction, amplitude
    # and timing. Vertical hip motion alone is expected in a squat.
    track = np.concatenate((footmarks, hips.mean(axis=1, keepdims=True)), axis=1)
    if len(track) >= 24:
        # Average out independent landmark noise on very small moves.
        track = track[:len(track)//3*3].reshape(-1, 3, 3, 2).mean(axis=1)
    low, high = np.percentile(track, [5, 95], axis=0)
    if np.min(np.linalg.norm(high-low, axis=1))*scale < .02:
        return False
    track = np.clip(track, low, high)
    track -= track.mean(axis=0, keepdims=True)
    energy = (track**2).sum(axis=(0, 2))
    residual = ((track[:, :2]-track[:, 2:])**2).sum(axis=(0, 2))
    return bool(np.all(residual < .35*np.minimum(energy[:2], energy[2])))


def _plant(model, bind, indices, times, points, world, degrees, translation, locked, scale, progress,
           joint_source):
    """Pin both feet only if they remain still throughout a shot.

    The image-space test is independent from the often unstable monocular
    depth estimate. It rejects a moving subject, jumps, and camera pans.
    Solve one common root and two bend-plane constrained two-link legs.
    """
    if len(indices) < 4 or times[indices[-1]] - times[indices[0]] < .45:
        return
    # Use only complete, measured contacts as references. Losing the feet
    # briefly should not remove support from the entire squat. Reject a
    # possible step, an unbounded gap, or any gap without a tracked pelvis.
    complete = (joint_source[indices, 23:33] == 0).all(axis=1)
    visible = indices
    gaps = None
    if not complete.all():
        if (complete.mean() < .9 or not complete[0] or not complete[-1] or
                len(indices) != indices[-1] - indices[0] + 1):
            return
        visible = indices[complete]
        gaps = indices[~complete]
        pos = np.searchsorted(visible, gaps)
        a, b = visible[pos-1], visible[pos]
        if (np.any(times[b]-times[a] > 1.25) or
                np.any(times[gaps]-times[gaps-1] > .36) or
                np.any(times[gaps+1]-times[gaps] > .36) or
                np.any(joint_source[gaps, 23:25] != 0)):
            return
        reference = np.median(points[visible, 27:33, :2], axis=0)
        feet = points[indices, 27:33]
        observed = ((joint_source[indices, 27:33] == 0) & (feet[:, :, 2] >= .8))
        if np.any(observed & (_length(feet[:, :, :2]-reference) * scale > .1)):
            return
    pts = points[visible, 27:33]
    if np.mean(np.min(pts[:, :2, 2], axis=1) >= .6) < .9:
        return
    footmarks = .5 * (pts[:, :2, :2] + pts[:, 4:, :2])
    drift = _length(footmarks - np.median(footmarks, axis=0)) * scale
    if np.quantile(drift, .97) > .075 or np.max(drift) > .125:
        return
    # The feet are fixed. If both hips and knees are also motionless on
    # screen, suppress depth jitter induced by tiny changes in the knee bend.
    # Preserve excursions supported by either joint or a brief strong motion.
    pelvis = points[visible, 23:27, :2]
    if _moves_together(footmarks, pelvis[:, :2], scale):
        return
    spread = _length(pelvis - np.median(pelvis, axis=0)) * scale
    motion = max(np.quantile(spread, .95), .5*np.max(spread))
    if gaps is not None and motion < .04:
        # The pelvis may dip while the lower legs are hidden.
        offset = points[gaps, 23:25, :2] - np.median(pelvis[:, :2], axis=0)
        motion = max(motion, .5*np.max(_length(offset.mean(axis=1)))*scale)
    steady = np.clip((.04-motion) / .015, 0., 1.)
    ids = {name: i for i, name in enumerate(model.joint_names)}
    legs = [[ids[side + p] for p in ("leg", "knee", "foot")] for side in ("left_", "right_")]
    ankle = [leg[2] for leg in legs]
    # Use a near-standing reference if there is one. If all poses are
    # crouched, the first few hips still define a consistent local origin.
    if steady > .5:
        # On a nearly static shot the highest samples are just the noise
        # peaks. Spread the support evenly across the whole visible track.
        ref = visible[np.linspace(0, len(visible)-1, min(256, len(visible)), dtype=int)]
    else:
        ref = visible[np.argsort(-translation[visible, 1])[:min(len(visible), 40)]]
    ref_fk = _leg_positions(model, bind, legs, degrees[ref])
    estimates = ref_fk[:, :, 2] + translation[ref, None]
    target = np.median(estimates, axis=0)
    if steady > .5:
        target = np.mean(np.clip(estimates, target-.03, target+.03), axis=0)
    target[:, 1] = bind[ankle, 1]
    lengths = _length(np.diff(bind[np.asarray(legs)], axis=1))
    forward = np.median(world[visible, 31:33] - world[visible, 29:31], axis=0) * [1., -1., -1.]
    feet = _foot_rotation(forward, np.zeros(2))
    # Use the same balance rule with and without an occlusion. A brief
    # dropout must not change how distant observed frames are solved.
    balance = 0.
    if steady > 0.:
        starts = (target-ref_fk[:, :, 2]).mean(axis=1)
        scatter = np.percentile(_length(starts-np.median(starts, axis=0)), 90)
        extent = _length(ref_fk[:, :, 2]-ref_fk[:, :, 0]) / lengths.sum(axis=1)
        # A held crouch, seated pose or bent leg must keep its own height.
        upright = np.clip((np.percentile(extent, 10)-.94)/.03, 0., 1.)
        balance = steady * upright * np.clip((scatter-.01)/.02, 0., 1.)
        knee_center = np.median(ref_fk[:, :, 1], axis=0)
        clearance = .005 * lengths.sum(axis=1).min()
    if gaps is not None:
        bridge, bend = _contact_bridge(model, bind, legs, target, visible, gaps, times,
                                      translation, degrees, progress)
        hidden = (joint_source[gaps, 25:29].reshape(-1, 2, 2) != 0).any(axis=1)
        # These estimates now draw on both ends of the gap. Record them
        # as interpolated instead of held, never as measured detections.
        joint_source[gaps, 25:33] = np.minimum(joint_source[gaps, 25:33], 1)
    for start in range(0, len(indices), 512):
        if progress:
            progress(start, len(indices), "正在稳定双脚")
        current = indices[start:start + 512]
        fk = _leg_positions(model, bind, legs, degrees[current])
        root = (target - fk[:, :, 2]).mean(axis=1)
        if gaps is not None:
            lo, hi = np.searchsorted(gaps, [current[0], current[-1]+1])
            local = gaps[lo:hi] - current[0]
            lost = hidden[lo:hi]
            # A missing toe alone does not invalidate either ankle. Each
            # measured foot continues to constrain the common root.
            per_leg = target - fk[local, :, 2]
            root[local] = np.where(lost[:, :, None], bridge[lo:hi, None], per_leg).mean(axis=1)
            fk[local, :, 1] = np.where(lost[:, :, None], bend[lo:hi], fk[local, :, 1])
        if balance:
            root[:, 0] += balance * (translation[current, 0]-root[:, 0])
            fk[:, :, 1] += balance * (knee_center-fk[:, :, 1])
        root[:, 2] *= 1.-steady
        # Lower the hips just enough to stay inside both reach spheres.
        h = target - fk[:, :, 0]
        lateral = (h - root[:, None])[:, :, [0, 2]]
        reach_sq = (lengths.sum(axis=1) - 1e-5)**2 - _dot(lateral, lateral)
        cap = h[:, :, 1] + np.sqrt(np.maximum(0., reach_sq))
        limit = cap.min(axis=1)
        root[:, 1] = np.minimum(root[:, 1], limit)
        if balance:
            # At full extension, millimetres of vertical noise can cause
            # centimetres of knee travel. Keep a small bend on a stable,
            # nearly straight stance. Scale the margin with the avatar.
            root[:, 1] += balance * (limit-clearance-root[:, 1])
        translation[current] = root
        angles = model.bone_aligned_to_world_aligned_rotations(np.deg2rad(degrees[current].astype(float)))
        pelvic = _turn(angles[:, 0])
        hips = fk[:, :, 0] + root[:, None]
        knee = fk[:, :, 1] + root[:, None]
        delta = target - hips
        length = np.maximum(1e-6, _length(delta))
        direction = delta / length[..., None]
        adjacent = (length**2 + lengths[:, 0]**2 - lengths[:, 1]**2) / (2 * length)
        height = np.sqrt(np.maximum(0., lengths[:, 0]**2 - adjacent**2))
        offset = knee - hips
        pole = offset - direction * _dot(offset, direction)[..., None]
        fallback = pelvic[:, None, :, 2]
        fallback = fallback - direction * _dot(fallback, direction)[..., None]
        aim = _unit(pole + .012 * fallback, _unit(fallback, [0., 0., 1.]))
        knees = hips + adjacent[..., None] * direction + height[..., None] * aim
        for side, (i, j, k) in enumerate(legs):
            upper, lower, shin = _limb(bind, pelvic, i, j, k, hips[:, side], knees[:, side],
                                        target[side], np.ones((len(current), 2)), arm=False)
            angles[:, i] = _vectors(upper)
            angles[:, j] = _vectors(lower)
            angles[:, k] = _vectors(_inv(shin) @ feet[side])
        fixed = np.rad2deg(model.world_aligned_to_bone_aligned_rotations(angles))
        for joints in legs:
            degrees[current[:, None], joints] = fixed[:, joints]
        locked[current] = True


def _leg_positions(model, bind, legs, values):
    angles = model.bone_aligned_to_world_aligned_rotations(np.deg2rad(values.astype(float)))
    root = _turn(angles[:, 0])[:, None]
    i, j, k = np.asarray(legs).T
    hip = bind[0] + _apply(root, bind[i] - bind[0])
    upper = root @ _turn(angles[:, i])
    knee = hip + _apply(upper, bind[j] - bind[i])
    ankle = knee + _apply(upper @ _turn(angles[:, j]), bind[k] - bind[j])
    return np.stack([hip, knee, ankle], axis=2)


def _fill(degrees, translation, valid, times, filled, lo, hi, fps, *, ease=False):
    """Interpolate bounded holes on SO(3); never bridge cuts or long losses."""
    anchors = np.flatnonzero(valid[lo:hi]) + lo
    if not len(anchors):
        return
    left, right = anchors[0], anchors[-1]
    degrees[lo:left] = degrees[left]
    degrees[right + 1:hi] = degrees[right]
    translation[lo:left] = translation[left]
    translation[right + 1:hi] = translation[right]
    for index in np.flatnonzero(np.diff(anchors) > 1):
        a, b = anchors[index:index + 2]
        span = times[b] - times[a]
        gap = slice(a + 1, b)
        if b - a - 1 > 8 or span > min(.8, .25 + 1 / fps):
            degrees[gap] = degrees[a]
            translation[gap] = translation[a]
            if not ease:
                continue
            # Avoid a one-frame pop after a long hold. This brief transition
            # is not a recovered trajectory and stays marked as missing.
            window = min(.18, 5/fps)
            start = max(a + 1, int(np.searchsorted(times, times[b] - window)))
            if start >= b:
                continue
            gap = slice(start, b)
            mix = 1. - (times[b]-times[gap])/window
        else:
            mix = (times[gap] - times[a]) / span
            filled[gap] = True
        left = _turn(np.deg2rad(degrees[a].astype(float)))
        right = _turn(np.deg2rad(degrees[b].astype(float)))
        relative = _vectors(_inv(left) @ right)
        interp = left[None] @ _turn(mix[:, None, None] * relative)
        degrees[gap] = np.rad2deg(_vectors(interp))
        translation[gap] = translation[a] + mix[:, None] * (translation[b] - translation[a])


def solve(model, base, world, points, confidence, shots, times, *, width, height,
          fps, last_duration, offset=0, radius=2, stabilize=True, progress=None,
          depth_mode="auto", focal_px=None, support=None):
    """Retarget detections onto the selected GNM shape. All arrays are frame-major."""
    n = len(times)
    if (type(width) is not int or type(height) is not int or
            not 1 <= min(width, height) <= max(width, height) <= 32768):
        raise ValueError("身体动作原片尺寸无效")
    meta = dict(depth_mode=depth_mode, focal_px=focal_px,
                effective_focal_px=float(max(width, height)) if focal_px is None else focal_px)
    _depth_settings(meta)
    if not 1 <= n <= MAX_FRAMES or not 0 < fps <= 10000:
        raise ValueError("动作片段长度或帧率无效")
    if (world.shape != (n, 33, 3) or points.shape != world.shape or confidence.shape != (n,)
            or times.shape != (n,) or shots.dtype.kind not in "iu"
            or shots.shape != (n,) or not np.isfinite(times).all() or np.any(times[1:] <= times[:-1])
            or not np.isfinite(world).all() or not np.isfinite(points).all()
            or not np.isfinite(confidence).all() or world.min() < -100 or world.max() > 100
            or points.min() < -1.e6 or points.max() > 1.e6
            or points[..., 2].min() < 0 or points[..., 2].max() > 1
            or confidence.min() < 0 or confidence.max() > 1
            or shots.min() < 0 or shots.max() >= n
            or type(radius) is not int or not 0 <= radius <= 30):
        raise ValueError("关节点或视频时序与动作片段不匹配")
    joint_source = (points[..., 2] < recovery._THRESHOLD).astype(np.uint8) * 3
    # A weakly localised shoulder/hip rotates several downstream limbs,
    # so require more support for the parent frame than for a fingertip.
    for j in recovery._TORSO:
        joint_source[points[:, j, 2] < .5, j] = 3
    if support is not None:
        if not isinstance(support, np.ndarray) or support.dtype != bool or support.shape != (n, 33):
            raise ValueError("身体动作辅助观测格式无效")
        joint_source[~support] = 3
    # A global person score is not sufficient if every tracked limb and
    # the torso vanished. Keep detector coordinates for review either way.
    valid = (confidence > 0) & ((joint_source[:, recovery._MAIN] == 0).sum(axis=1) >= 4)
    if not valid.any():
        raise ValueError("没有检测到清晰的完整人物。请选择单人、手脚可见的全身视频。")
    confidence = np.where(valid, confidence, 0.).astype("f")
    joint_source[~valid] = 3
    bind = model.joint_positions_bind_pose(identity_coefficients(model, base)).astype(float)
    degrees = np.broadcast_to(base.degrees.astype("f"), (n, 64, 3)).copy()
    translation = np.zeros((n, 3), "f")
    filled = np.zeros(n, bool)
    locked = np.zeros(n, bool)
    depth_confidence = np.zeros(n, "f")
    center = np.array([width/2., height/2.])
    focal_estimate = None
    boundaries = np.r_[0, np.flatnonzero(np.diff(shots)) + 1, n]
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        indices = np.flatnonzero(valid[lo:hi]) + lo
        if progress:
            progress(int(lo), n, "正在计算身体关节")
        if not len(indices):
            continue
        recovery.flag_spikes(world, points, joint_source, times, lo, hi)
        depth = None
        if depth_mode == "auto":
            fitted = 0. if focal_px is not None else recovery.estimate_focal(
                indices, times, points, world, joint_source, center)
            focal = fitted or float(meta["effective_focal_px"])
            depth = recovery.root_depth(model.joint_names, bind, indices, times, points, world,
                                        joint_source, focal, center, progress)
            if depth is not None:
                translation[indices, 2], depth_confidence[indices], distance = depth
                if fitted:
                    if focal_estimate is None:
                        focal_estimate = np.zeros(n, "f")
                    focal_estimate[lo:hi] = fitted
        bounds = (recovery.limb_reference(indices, points, world, joint_source)
                  if depth is None and focal_px is None else {})
        torso = recovery.torso_reference(points[lo:hi], world[lo:hi], joint_source[lo:hi],
                                         valid[lo:hi], times[lo:hi], fps)
        # A long disappearance is also a smoothing boundary. A short hole
        # will be repaired below in rotation space at its presentation times.
        split = np.flatnonzero((np.diff(indices) > 1) | (np.diff(times[indices]) > max(.4, 2 / fps))) + 1
        anchor = None
        for run in np.split(indices, split):
            # A shared time scale keeps both sides of a VFR block boundary
            # on the same filter, including the halo of neighbouring frames.
            interval = float(np.median(np.diff(times[run]))) if len(run) > 1 else 1 / fps
            for first in range(0, len(run), 512):
                last = min(len(run), first + 512)
                start = max(0, first - radius)
                chunk = run[start:last + radius]
                keep = slice(first - start, last - start)
                target = run[first:last]
                if progress:
                    progress(int(target[0]), n, "正在解算局部旋转")
                data = points[chunk]
                data[:, :, 2][joint_source[chunk] != 0] = 0.
                geometry = world[chunk]
                for j, reference in torso.items():
                    row = reference[chunk-lo]
                    data[:, j, :2] = row[:, :2]
                    geometry[:, j] = row[:, 2:]
                    data[joint_source[chunk, j] != 0, j, 2] = .5
                p, hip, scale = _calibrate(data, geometry)
                if bounds:
                    recovery.limit_foreshortening(p, data, geometry, bounds)
                reliability = data[:, :, 2]
                weights = reliability**2
                t = times[chunk]
                p = _smooth(p, weights, t, radius, interval)
                hip = _smooth(hip[:, None, :], weights[:, [23, 24]].min(1, keepdims=True),
                              t, radius, interval)[:, 0]
                degrees[target] = _solve_batch(model, base, bind, p[keep], reliability[keep])
                if anchor is None:
                    anchor = hip[0], float(np.median(scale[:min(15, len(scale))]))
                if depth is None:
                    translation[target, :2] = (hip[keep] - anchor[0]) * anchor[1] * [1., -1.]
                else:
                    projected = (hip[keep]-center) * (distance-translation[target, 2:3])
                    translation[target, :2] = (projected - (anchor[0]-center)*distance) * [1., -1.] / focal
        pelvis = (joint_source[indices, 23:25] == 0).all(axis=1)
        if not pelvis.all():
            plan = recovery._plan(pelvis, times[indices], fps)
            if plan is None:
                translation[indices, :2] = 0.
            else:
                missing, a, b, mix = plan
                left = translation[indices[a], :2]
                translation[indices[missing], :2] = left + mix[:, None]*(translation[indices[b], :2]-left)
                translation[indices, :2] -= translation[indices[0], :2]
        recovery.repair_limbs(model, bind, base, joint_source[lo:hi], degrees[lo:hi],
                              times[lo:hi], valid[lo:hi], fps)
        if stabilize and depth is None and len(indices) >= .85 * (hi - lo):
            _plant(model, bind, indices, times, points, world, degrees, translation,
                   locked, anchor[1], progress, joint_source)
        _fill(degrees, translation, valid, times, filled, lo, hi, fps, ease=True)
    if progress:
        progress(n, n, "身体动作解算完成")
    return Motion(degrees, base.shape.astype("f"), base.expression.astype("f"), translation,
                  np.asarray(times, "<f8"), np.asarray(shots, "<i4"), valid, filled, np.zeros(n, bool), locked,
                  confidence, points, width, height, offset, radius, float(fps), float(last_duration),
                  joint_source=joint_source, depth_confidence=depth_confidence,
                  depth_base=translation[:, 2].copy(), meta=meta, focal_estimate=focal_estimate).validate()

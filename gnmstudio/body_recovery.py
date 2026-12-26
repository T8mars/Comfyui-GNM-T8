"""Temporal repair and conservative single-view depth for GNM Body.

All estimates are relative to the current shot. A fixed pinhole camera, its
principal point at image centre and a roughly matching GNM shape are assumed.
A zoom cannot be distinguished reliably from a change in distance.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


# Correspondence is by GNM name, independent of the ordering of limbs in a rig.
_EDGES = np.array([[11, 23], [12, 24], [11, 12], [23, 24],
                   [23, 25], [24, 26], [25, 27], [26, 28],
                   [11, 13], [12, 14], [13, 15], [14, 16]])
_MAIN = np.array([11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28])
_TORSO = (11, 12, 23, 24)
_NAMES = [side + bone for bone in ("arm", "elbow", "hand", "leg", "knee", "foot")
          for side in ("left_", "right_")]
_THRESHOLD = .35


def _median(data, default=0.):
    """Row-wise median, without warnings for entirely unsupported rows."""
    good = np.isfinite(data).any(axis=1)
    result = np.full(len(data), default, dtype=float)
    if good.any():
        result[good] = np.nanmedian(data[good], axis=1)
    return result


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def flag_spikes(world, points, source, times, first, last):
    """Reject isolated depth reversals only when both flanks and 2D agree.

    A short, fast movement with a corresponding image trajectory is retained.
    Do not infer a sign from which side of the body a limb belongs to.
    """
    if last - first < 3:
        return
    for start in range(first, last, 1024):
        # One sample before and two after for a two-frame impulse.
        block = slice(max(first, start-2), min(last, start+1027))
        t = times[block]
        traces = np.array([13, 14, 15, 16, 25, 26, 27, 28])
        v = world[block][:, traces] - world[block][:, traces-2]
        valid = (source[block][:, traces] == 0) & (source[block][:, traces-2] == 0)
        xy = points[block][:, traces, :2] - points[block][:, traces-2, :2]
        for gap in (1, 2):
            k = gap + 1
            if len(t) <= k:
                continue
            z = v[:, :, 2]
            a, b = z[:-k], z[k:]
            dt = t[k:] - t[:-k]
            ok = (valid[:-k] & valid[k:] & (dt[:, None] < .16) &
                  (abs(a-b) < .085) & (a*b > 0.) & (abs(a+b) > .13))
            for j in range(1, k):
                middle = slice(j, len(t)-k+j)
                alpha = ((t[middle]-t[:-k]) / dt)[:, None, None]
                error = _norm(xy[middle] - (xy[:-k] + (xy[k:]-xy[:-k])*alpha))
                ok &= (valid[middle] & ((a+b)*z[middle] < 0) &
                       (abs(z[middle] - .5*(a+b)) > .16) &
                       (error < np.maximum(5., .14 * _norm(xy[:-k]))))
            rows, cols = np.nonzero(ok)
            for j in range(1, k):
                source[block.start+rows+j, traces[cols]] = 3


def _projection_terms(xyz, uv):
    """Eliminate per-frame translation and distance from pinhole projection."""
    def center(value):
        return value-value.mean(axis=1, keepdims=True)

    def dot(a, b):
        return np.sum(a*b, axis=(1, 2))

    image = center(uv)
    energy = np.maximum(dot(image, image), 1.)

    def perpendicular(value):
        return value - (dot(value, image)/energy)[:, None, None]*image

    # f*(X,Y) + t = D*u + Z*u. Center over joints in the same frame
    # to remove t, then project perpendicular to u to eliminate D.
    x = perpendicular(center(xyz[:, :, :2]))
    z = perpendicular(center(xyz[:, :, 2:]*uv))
    return np.column_stack((dot(x, x), dot(z, z), dot(x, z)))


def _focal_fit(terms, minimum_correlation):
    if len(terms) < 12:
        return 0.
    a, b, cross = terms.sum(axis=0)
    if cross <= 0. or a <= 1.e-8 or b <= 1. or cross < minimum_correlation*np.sqrt(a*b):
        return 0.
    # Fit inverse focal length. Both the regressors and the pixel
    # observations are noisy, so require agreement on disjoint time spans.
    return b/cross


def estimate_focal(indices, times, points, world, source, center):
    """Shot-local focal estimate. On ambiguous data return zero, not a guess."""
    n = len(indices)
    if n < 48 or times[indices[-1]]-times[indices[0]] < 1.2:
        return 0.
    # At most 512 samples in contiguous windows spread across the shot.
    windows = min(8, 1+(n-1)//64)
    parts = []
    for subset in np.array_split(indices, windows):
        first = max(0, (len(subset)-64)//2)
        frames = subset[first:first+64]
        t = times[frames]
        pixel = points[frames[:, None], _MAIN].astype(float)
        valid = (source[frames[:, None], _MAIN] == 0) & (pixel[:, :, 2] >= .6)
        xy = pixel[:, :, :2]-center
        xyz = world[frames[:, None], _MAIN].astype(float)
        # Confidence-masked local averaging at actual presentation times.
        # A sample with a missing limb is never eligible for calibration.
        sigma = np.clip(1.4*np.median(np.diff(t)), .005, .07)
        near = np.arange(len(t))[:, None] + np.arange(-4, 5)
        inside = (near >= 0) & (near < len(t))
        near = np.clip(near, 0, len(t)-1)
        weights = np.exp(-.5*((t[near]-t[:, None])/sigma)**2)*inside
        weights = weights[:, :, None]*valid[near]
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1.e-6)
        data = np.concatenate((xyz, xy), axis=2)
        smoothed = np.sum(data[near]*weights[..., None], axis=1)
        parts.append((smoothed, valid.all(axis=1)))
    data = np.concatenate([row[0] for row in parts])
    usable = np.concatenate([row[1] for row in parts])
    if usable.sum() < max(36, .60*len(data)) or any(part.mean() < .35 for part in np.array_split(usable, 2)):
        return 0.
    xyz = data[usable, :, :3]
    xy = data[usable, :, 3:]
    # Little variation in orientation can give a deceptively precise
    # estimate on a stationary or nearly planar person.
    d = xyz[:, [2, 3, 4, 5, 8, 9, 10, 11]] - xyz[:, [0, 1, 2, 3, 6, 7, 8, 9]]
    length = np.maximum(.03, _norm(d))
    fraction = d[:, :, 2]/length
    change = np.ptp(np.percentile(fraction, [10, 90], axis=0), axis=0)
    if (change > .30).sum() < 2:
        return 0.

    def residual(a):
        centered = a - a.mean(axis=0)
        return centered - centered.mean(axis=1, keepdims=True)

    # Network depth scale bias would act exactly like focal-length error.
    # Reject a substantial dependence of observed bone length on elevation,
    # after removing per-limb and per-frame scale differences.
    x = residual(fraction**2)
    y = residual(np.log(length))
    slope = np.sum(x*y)/max(1.e-6, np.sum(x*x))
    if np.mean(x*x) < .0016 or abs(slope) > .12 or np.std(y) > .08:
        return 0.
    terms = _projection_terms(xyz, xy)
    focal = _focal_fit(terms, .93)
    edge = 2*float(np.max(center))
    if not .4*edge <= focal <= 2.5*edge:
        return 0.
    for part in np.array_split(terms, 2):
        if abs(_focal_fit(part, .89)/focal - 1.) > .10:
            return 0.
    for group in (np.arange(8), np.array([0, 1, 6, 7, 8, 9, 10, 11])):
        part = _projection_terms(xyz[:, group], xy[:, group])
        if abs(_focal_fit(part, .68)/focal - 1.) > .14:
            return 0.
    return float(focal)


def _edge_depth(points, world, visible, lengths, focal, center):
    """Solve ||(D+za)*ray_a - (D+zb)*ray_b|| = L for each reliable edge.

    Rays are unnormalised and have last component 1. A direction rather than
    the regressor's absolute limb length supplies the signed relative z.
    """
    a, b = _EDGES.T
    xy = points[..., :2].astype(float)
    w = world.astype(float)
    w -= w[:, 23:25].mean(axis=1, keepdims=True)
    mid = (xy[:, a]+xy[:, b])*.5 - center
    uv = xy[:, a] - xy[:, b]
    xyz = w[:, a] - w[:, b]
    size = np.maximum(_norm(xyz), .015)
    span = np.maximum(_norm(uv), 1.)
    ratio = size / lengths
    good = (visible[:, a] & visible[:, b] & (span > 5.) &
            (ratio > .55) & (ratio < 1.55))
    scale = _median(np.where(good, ratio, np.nan), 1.)
    dz = xyz[:, :, 2] / ratio
    zmid = (w[:, a, 2]+w[:, b, 2])*.5 / scale[:, None]
    parallel = np.sum(mid*uv, axis=-1) * dz / span
    delta = focal**2*(lengths**2 - dz**2) - np.sum(mid**2, axis=-1)*dz**2 + parallel**2
    distance = (np.sqrt(np.maximum(0., delta)) - parallel)/span - zmid
    good &= ((delta > 0) & (np.abs(dz) < .88*lengths)
             & (distance > .5) & (distance < 25.))
    return np.where(good, distance, np.nan)


def _trace(t, values, confidence):
    """A short robust local line fit in actual seconds, including both ends."""
    if len(t) < 3:
        return values
    dt = np.clip(np.median(np.diff(t)), .004, .12)
    sigma = min(.085, 2.1*dt)
    # Reject a single sample outside the interval of agreeing neighbours.
    y = values.copy()
    delta = .5*(y[2:]+y[:-2]) - y[1:-1]
    impulse = ((abs(delta) > .045) & (abs(y[2:]-y[:-2]) < .035) &
               (t[2:]-t[:-2] < .24))
    y[1:-1] += delta*impulse
    sums = np.zeros((5, len(y)))
    sw, sx, sxx, sy, sxy = sums
    radius = min(7, len(t)-1)
    for j in range(-radius, radius+1):
        dst = slice(max(0, -j), len(y) - max(0, j))
        src = slice(max(0, j), len(y) + min(0, j))
        x = (t[src]-t[dst])/sigma
        weight = confidence[src] * np.exp(-.5*x*x)
        sw[dst] += weight
        sx[dst] += weight*x
        sxx[dst] += weight*x*x
        sy[dst] += weight*y[src]
        sxy[dst] += weight*x*y[src]
    det = sw*sxx - sx*sx
    curve = np.divide(sy*sxx-sx*sxy, det, out=y.copy(), where=det > 1.e-5)
    # An error at the very first frame would offset the entire shot. Fit
    # its initial tangent robustly, shortening the fit for fast arrivals.
    use = np.flatnonzero(((t[:12]-t[0]) > .34) | (abs(curve[:12]-curve[0]) > .09))
    stop = int(use[0]) if len(use) else min(12, len(t))
    if stop >= 5:
        x = (t[:stop]-t[0]) / (t[stop-1]-t[0])
        weight = confidence[:stop]
        for _ in range(2):
            u = np.average(x, weights=weight)
            v = np.average(y[:stop], weights=weight)
            den = np.sum(weight*(x-u)**2)
            slope = np.sum(weight*(x-u)*(y[:stop]-v)) / max(1.e-8, den)
            line = v + slope*(x-u)
            residual = abs(y[:stop]-line)
            scale = max(.002, np.median(residual))
            weight = confidence[:stop] * np.minimum(1., 1.6*scale/np.maximum(.0001, residual))
        curve[:stop] += (line-curve[:stop])*(1.-x)**2
    return curve


def _coherent_motion(normalized, good):
    """Can independent torso and shin traces corroborate a borderline move?

    A moving arm can raise the full-body scatter even though two independent
    vertical spans still show the same approach. Use only simultaneous
    observations and clip isolated extremes before checking correlation.
    """
    torso = _median(normalized[:, :2], np.nan)
    shin = _median(normalized[:, 6:8], np.nan)
    # Bending both legs can shorten projected trunk and shin lengths
    # together, even with planted feet. A genuine change in apparent scale
    # must also have support across the body, not only down its length.
    across = _median(normalized[:, 2:4], np.nan)
    shared = good & np.isfinite(torso) & np.isfinite(shin) & np.isfinite(across)
    if shared.sum() < max(12, len(good) // 2):
        return False
    traces = np.stack((torso[shared], shin[shared], across[shared]))
    low, high = np.percentile(traces, [5, 95], axis=1, keepdims=True)
    if np.any(high-low < .045):
        return False
    traces = np.clip(traces, low, high)
    traces -= traces.mean(axis=1, keepdims=True)
    norm = _norm(traces)
    return bool(traces[0] @ traces[1] > .60 * norm[0] * norm[1] and
                traces[0] @ traces[2] > 0.)


def _small_scale(indices, t, points, source, good, quality, center):
    """Resolve a small approach only if a near-rigid pose supports it on both axes."""
    if len(indices) < 24:
        return None
    joints = [11, 12, 23, 24, 25, 26, 27, 28]
    keep = (good & (source[indices[:, None], joints] == 0).all(1) &
            (points[indices[:, None], joints, 2] > .80).all(1))
    if keep.sum() < max(24, .70*len(indices)):
        return None
    time = t[keep]
    if (time[-1]-time[0] < 1. or np.max(np.diff(time)) > .45 or
            time[0]-t[0] > .12 or t[-1]-time[-1] > .12):
        return None

    # Compare longer baselines to the measured median pose, independently
    # of the bone-length fit used for the absolute distance scale.
    xy = points[indices[keep, None], joints, :2] - center
    template = np.median(xy, axis=0)
    shoulder = template[:2, 1].mean()
    ankle = template[-2:, 1].mean()
    height = ankle - shoulder
    sides = template[6:, 1] - template[:2, 1]
    if (height < 150 or shoulder > -.18*height or ankle < .18*height or
            sides.min() < .65*height):
        return None
    scale = (xy*template).sum(axis=(1, 2)) / (template**2).sum()
    residual = _norm(xy - scale[:, None, None]*template)
    if (np.percentile(residual, 90) > .012*height or
            np.max(residual) > .06*height or np.max(abs(scale-1.)) > .10):
        return None

    upper = xy[:, :2, 1].mean(1) / shoulder
    lower = xy[:, -2:, 1].mean(1) / ankle
    vertical = (xy[:, 6:, 1]-xy[:, :2, 1]) / sides
    weight = quality[keep]
    traces = np.stack([_trace(time, v, weight) for v in (upper, lower, *vertical.T, scale)])
    low, high = np.percentile(traces, [5, 95], axis=1, keepdims=True)
    ranges = (high-low).ravel()
    if (not .012 <= ranges[-1] <= .060 or ranges.min() < .008 or
            ranges.max() > 2.25*ranges.min() or np.max(abs(traces[-1]-1.)) > .10):
        return None
    clipped = np.clip(traces, low, high)
    centered = clipped-clipped.mean(1, keepdims=True)
    norm = _norm(centered)
    if (centered[0] @ centered[1] < .65*norm[0]*norm[1] or
            centered[2] @ centered[3] < .80*norm[2]*norm[3]):
        return None

    # A vertical stretch, crouch or breath alone is not enough. Width must
    # change in proportion with independent support in the raw observations.
    x = template[:, 0] - template[:, 0].mean()
    if x @ x < .02*height**2:
        return None
    width = (xy[:, :, 0] @ x) / (x @ x)
    width -= width.mean()
    common = centered[-1] @ width
    if (not .40*norm[-1]**2 < common < 1.70*norm[-1]**2 or
            common < .25*norm[-1]*_norm(width)):
        return None
    return keep, np.log(traces[-1])


def root_depth(names, bind, indices, times, points, world, source, focal, center, progress):
    """Return root Z (towards viewer), per-frame evidence and initial distance.

    A persistent *common* change in apparent length across multiple segments
    must exceed their disagreement. A single cropped limb, isolated jump or
    noisy near-stationary subject cannot establish root motion on its own.
    """
    n = len(indices)
    if n < 5:
        return None
    lookup = np.zeros(33, int)
    lookup[_MAIN] = [names.index(name) for name in _NAMES]
    a, b = lookup[_EDGES.T]
    lengths = np.maximum(_norm(bind[a]-bind[b]), .01)
    samples = np.empty((n, len(_EDGES)), "f")
    for i in range(0, n, 1024):
        if progress:
            progress(i, n, "正在估计镜头内的相对深度")
        k = indices[i:i+1024]
        data = points[k]
        visible = (source[k] == 0) & (data[:, :, 2] >= .5)
        block = _edge_depth(data, world[k], visible, lengths, focal, center)
        block[~visible[:, 23:25].all(axis=1)] = np.nan
        samples[i:i+len(k)] = block
    supported = np.isfinite(samples)
    count = np.sum(supported, axis=1)
    # A lower-body occluder can shorten the apparent torso and both thighs
    # at once. A knee near its edge is not independent support for motion.
    # Require one usable shin and an ankle near the shot's own normal
    # confidence. Keep weak observations for pose, not for global depth.
    ankle = np.where(supported[:, 6:8], points[indices, 27:29, 2], 0.).max(axis=1)
    reliable = ankle[ankle >= .5]
    if len(reliable) < 5:
        return None
    floor = np.clip(np.quantile(reliable, .90) * .95, .60, .94)
    coverage = ((count >= 5) & (supported[:, :4].sum(axis=1) >= 2) & (ankle >= floor))
    if coverage.sum() < 5:
        return None
    # Subtract each edge's persistent bias, then recenter after accounting
    # for temporary disappearances. Limbs have different anatomical offsets.
    values = np.log(samples)
    shift = _median(values)
    for _ in range(2):
        bias = _median((values[coverage]-shift[coverage, None]).T, np.nan)
        normalized = values - bias
        shift = _median(normalized)
    deviation = _median(np.abs(normalized-shift[:, None]), 1.)
    good = coverage & (deviation < .115)
    if good.sum() < 5:
        return None
    quality = np.minimum(1., count / 9.) / (1.+(deviation/.055)**2)
    t = times[indices]
    scatter = np.median(deviation[good])
    curve = shift[good] if scatter < 1.e-4 else _trace(t[good], shift[good], quality[good])
    low, high = np.percentile(curve, [5, 95])
    if high-low < max(.045, 3.*scatter):
        small = _small_scale(indices, t, points, source, good, quality, center)
        if small is None:
            return None
        good, ratio = small
        curve = np.median(curve) - ratio
        quality *= .65
    elif high-low < 4.*scatter and not _coherent_motion(normalized, good):
        return None
    # No depth evidence on unsupported frames. Keep gaps bounded by the
    # supported trajectory, without fitting an additional synthetic velocity.
    z = np.exp(curve)
    distance = np.interp(t, t[good], z)
    confidence = np.where(good, quality, 0.)
    return distance[0]-distance, confidence, distance[0]


def limb_reference(indices, points, world, source):
    """A weak foreshortening bound, only for nearly constant apparent spans.

    Compare to this subject's own near-planar measurements in this shot.
    Do not invent a reference for a limb never seen nearly side-on.
    """
    bounds = {}
    if len(indices) < 12:
        return bounds
    for i in (11, 12, 13, 14, 23, 24, 25, 26):
        j = i+2
        keep = ((source[indices, i] == 0) & (source[indices, j] == 0)
                & (np.minimum(points[indices, i, 2], points[indices, j, 2]) >= .6))
        rows = indices[keep]
        if len(rows) < 12:
            continue
        edge = world[rows, j] - world[rows, i]
        fraction = np.abs(edge[:, 2]) / np.maximum(_norm(edge), .02)
        planar = fraction < .45
        if planar.sum() < 6 or (fraction > .6).sum() < 3:
            continue
        span = _norm(points[rows, j, :2] - points[rows, i, :2])
        low, typical, high = np.percentile(span, [5, 50, 95])
        if low > 8 and high-low < .30*typical:
            bounds[i] = np.percentile(span[planar], 85) * 1.08
    return bounds


def limit_foreshortening(camera, points, world, bounds):
    """Dampen an unusually large depth component; never reverse its sign."""
    for i, bound in bounds.items():
        j = i+2
        edge = world[:, j] - world[:, i]
        fraction = np.abs(edge[:, 2]) / np.maximum(_norm(edge), .02)
        span = _norm(points[:, j, :2] - points[:, i, :2])
        limit = np.sqrt(1.-np.minimum(.99, span/bound)**2)
        excess = np.maximum(0., fraction-limit)
        strength = np.minimum(1., 3.*excess) * np.clip((fraction-.5)*10., 0., 1.)
        strength *= np.minimum(points[:, i, 2], points[:, j, 2]) >= .6
        amount = np.minimum(.5, strength*excess / np.maximum(fraction, .05))
        shift = (camera[:, i, 2]-camera[:, j, 2])*amount
        # Translate all descendants equally to preserve distal directions.
        camera[:, j:(23 if i < 23 else 33):2, 2] += shift[:, None]


def _plan(mask, t, fps, complete_track=None):
    """Nearest supports and interpolation fractions for missing samples."""
    known = np.flatnonzero(mask)
    if not len(known) or len(known) == len(mask):
        return None
    missing = np.flatnonzero(~mask)
    pos = np.searchsorted(known, missing)
    a = known[np.maximum(0, pos-1)]
    b = known[np.minimum(pos, len(known)-1)]
    span = t[b] - t[a]
    bounded = ((a != b) & (b-a-1 <= 8) & (span <= min(.8, .25+1/fps)))
    # A long gap has no trustworthy path. Hold the previous local pose,
    # then use only a brief transition to the first reliable reappearance.
    window = np.minimum(span, min(.18, 5/fps))
    if complete_track is not None:
        # A continuously tracked torso provides a stable moving reference
        # for a hidden limb. Give it more time to rejoin the visible pose.
        tracked = complete_track[a] == complete_track[b]
        # At 5 Hz, two missing samples span 600 ms. A 450 ms fade would
        # hold the first arm pose, then rush the motion into the last frame.
        # Use actual timestamps only when the whole body stayed tracked
        # and all intervening samples are present at a normal cadence.
        short = (b-a <= 3) & (span <= .65) & (span > .45)
        if short.any():
            holes = np.r_[0, np.cumsum(np.diff(t) > .25)]
            short &= holes[a] == holes[b]
        window = np.where(tracked, np.where(short, span, np.minimum(span, .45)), window)
    period = np.where(bounded, span, window)
    fade = np.divide(t[b]-t[missing], period, out=np.ones_like(period), where=period > 0.)
    mix = np.clip(1.-fade, 0., 1.)
    return missing, a, b, mix


def _slerp(a, b, mix):
    left = Rotation.from_rotvec(np.deg2rad(a.astype(float)))
    right = Rotation.from_rotvec(np.deg2rad(b.astype(float)))
    relative = (left.inv() * right).as_rotvec()
    return np.rad2deg((left * Rotation.from_rotvec(relative*mix[:, None])).as_rotvec())


def torso_reference(points, world, source, valid, times, fps):
    """Replace unsupported shoulder/hip observations only in the IK input.

    Correcting local rotations alone is insufficient when the missing point
    defines a parent coordinate frame. Otherwise the visible opposite arm
    could be expressed in an unrelated frame for one instant.
    """
    repaired = {}
    for j in _TORSO:
        reliable = source[:, j] == 0
        if not np.any(valid & ~reliable):
            continue
        plan = _plan(reliable, times, fps, np.cumsum(~valid))
        if plan is None:
            continue
        missing, left, right, mix = plan
        values = np.column_stack((points[:, j, :2], world[:, j]))
        values[missing] = values[left] + mix[:, None]*(values[right]-values[left])
        repaired[j] = values
    return repaired


def _bridge_hidden_legs(model, observed, degrees, times, valid, fps, complete_track):
    """Isolate occluded legs from spurious pelvic roll in a short gap.

    Restoring local leg angles alone would still transmit a hip estimate
    made without any leg evidence to both feet. Use a second, smoothly
    moving parent for these angles only. Never move the observed pelvis or
    the upper body. Keep genuine large turns, one-sided losses, cuts and
    unbounded gaps on the usual parent-relative path.
    """
    visible = observed[:, 25:29].any(axis=1)
    if visible.all():
        return
    plan = _plan(visible, times, fps, complete_track)
    if plan is None:
        return
    rows, a, b, mix = plan
    hips = observed[:, 23:25].all(axis=1)
    ok = ((a != b) & (times[b] - times[a] <= .8) & hips[a] & hips[b] &
          (complete_track[a] == complete_track[b]) & valid[a] & valid[b])
    rows, a, b, mix = (v[ok] for v in (rows, a, b, mix))
    if not len(rows):
        return
    # Fade the entire interval together. A per-frame gate can introduce a
    # new jump when a fast turn crosses the threshold mid-occlusion.
    left = Rotation.from_rotvec(np.deg2rad(degrees[a, 0].astype(float)))
    right = Rotation.from_rotvec(np.deg2rad(degrees[b, 0].astype(float)))
    delta = (left.inv() * right).as_rotvec()
    reference = left * Rotation.from_rotvec(delta * mix[:, None])
    actual = Rotation.from_rotvec(np.deg2rad(degrees[rows, 0].astype(float)))
    peak = np.zeros(len(times))
    np.maximum.at(peak, a, (actual.inv() * reference).magnitude())
    weight = np.minimum(np.clip((50.-np.rad2deg(peak[a]))/25., 0., 1.),
                        np.clip((65.-np.rad2deg(_norm(delta)))/35., 0., 1.))
    legs = [model.joint_names.index(s) for s in ("left_leg", "right_leg")]
    reference = reference.as_rotvec()
    active = np.flatnonzero(weight > 0)
    for start in range(0, len(active), 512):
        k = active[start:start+512]
        where = rows[k]
        original = np.deg2rad(degrees[where].astype(float))
        angles = model.bone_aligned_to_world_aligned_rotations(original)
        original[:, 0] = reference[k]
        smooth = model.bone_aligned_to_world_aligned_rotations(original)[:, 0]
        relative = Rotation.from_rotvec(angles[:, 0]).inv() * Rotation.from_rotvec(smooth)
        correction = Rotation.from_rotvec(relative.as_rotvec() * weight[k, None])
        for joint in legs:
            angles[:, joint] = (correction * Rotation.from_rotvec(angles[:, joint])).as_rotvec()
        fixed = np.rad2deg(model.world_aligned_to_bone_aligned_rotations(angles))
        degrees[where[:, None], legs] = fixed[:, legs]


def repair_limbs(model, bind, base, source, degrees, times, valid, fps):
    """Fill individual joints in local rotation space with their parent moving.

    Inputs are shot-local views. Raw detector pixels and probabilities are
    never changed. Whole-body holes are filled separately by the caller.
    """
    if not source.any():
        return
    names = model.joint_names
    observed = source == 0
    complete_track = np.cumsum(~valid)
    for i in range(33):
        plan = _plan(observed[:, i], times, fps, complete_track)
        if plan is not None:
            missing, _, _, mix = plan
            source[missing, i] = np.where(mix > 0., 1, 2)

    def restore(joints, needed):
        support = observed[:, needed].all(axis=1)
        if support.all():
            return
        plan = _plan(support, times, fps, complete_track)
        for name in joints:
            j = names.index(name)
            if plan is None:
                degrees[valid, j] = base.degrees[j]
                continue
            missing, a, b, alpha = plan
            active = valid[missing]
            degrees[missing[active], j] = degrees[a[active], j]
            ramp = active & (alpha > 0.)
            if ramp.any():
                degrees[missing[ramp], j] = _slerp(degrees[a[ramp], j], degrees[b[ramp], j], alpha[ramp])

    def restore_twist(proximal, distal, needed):
        # When only the wrist/ankle disappears, the observed upper segment
        # still gives a swing, but its axial twist depends on the missing
        # distal point. Interpolate that degree of freedom, then realign the
        # segment to its measured direction. This also avoids a wrist pop.
        plan = _plan(observed[:, needed].all(axis=1), times, fps, complete_track)
        if plan is None:
            return
        missing, a, b, mix = plan
        active = observed[missing, needed[0]] & observed[missing, needed[1]]
        if not active.any():
            return
        j, k = names.index(proximal), names.index(distal)
        vectors = np.zeros((64, 3))
        vectors[j] = bind[k] - bind[j]
        axis = model.world_aligned_to_bone_aligned_rotations(vectors)[j]
        axis /= max(np.linalg.norm(axis), 1.e-7)
        rows = missing[active]
        desired = _slerp(degrees[a[active], j], degrees[b[active], j], mix[active])
        target = Rotation.from_rotvec(np.deg2rad(degrees[rows, j])).apply(axis)
        rotation = Rotation.from_rotvec(np.deg2rad(desired))
        direction = rotation.apply(axis)
        cross = np.cross(direction, target)
        size = _norm(cross)
        angle = np.arctan2(size, np.sum(direction*target, axis=1))
        good = size > 1.e-7
        if good.any():
            swing = Rotation.from_rotvec(cross[good] * (angle[good]/size[good])[:, None])
            degrees[rows[good], j] = np.rad2deg((swing * rotation[good]).as_rotvec())

    restore(("hips",), [23, 24])
    restore(("spine_1", "spine_2", "spine_3"), [11, 12, 23, 24])
    restore(("neck", "head"), [0, 7, 8])
    for i, prefix in enumerate(("left_", "right_")):
        shoulder, elbow, wrist = 11+i, 13+i, 15+i
        hip, knee, ankle = 23+i, 25+i, 27+i
        restore((prefix+"shoulder", prefix+"arm"), [shoulder, elbow])
        restore((prefix+"elbow",), [shoulder, elbow, wrist])
        restore_twist(prefix+"arm", prefix+"elbow", [shoulder, elbow, wrist])
        restore((prefix+"hand",), [wrist, 17+i, 19+i])
        restore((prefix+"leg",), [hip, knee])
        restore((prefix+"knee",), [hip, knee, ankle])
        restore_twist(prefix+"leg", prefix+"knee", [hip, knee, ankle])
        restore((prefix+"foot",), [ankle, 29+i, 31+i])
    _bridge_hidden_legs(model, observed, degrees, times, valid, fps, complete_track)

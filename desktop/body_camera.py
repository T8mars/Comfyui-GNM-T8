"""Conservative background zoom compensation for monocular body motion.

All measurements are in pixel space, relative to the first usable frame of
each shot. Never infer a camera move from the subject's size alone.
"""
from __future__ import annotations

import cv2 as cv
import numpy as np


def _rotate(points, co, si):
    return np.stack((points[..., 0]*co - points[..., 1]*si,
                     points[..., 0]*si + points[..., 1]*co), axis=-1)


def _cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def _fit(a, b, size):
    """Fit a similarity transform from long baselines, then reject parallax."""
    if len(a) < 14:
        return None
    i, j = np.triu_indices(len(a), 1)
    p, q = a[j] - a[i], b[j] - b[i]
    length = np.sum(p*p, axis=1)
    far = length > (.32 * max(size))**2
    if far.sum() < 20:
        return None
    co = np.median(np.sum(p[far] * q[far], axis=1) / length[far])
    si = np.median(_cross(p[far], q[far]) / length[far])
    shift = np.median(b - _rotate(a, co, si), axis=0)
    if not .80 <= np.hypot(co, si) <= 1.25 or abs(si) > .16:
        return None
    for tolerance in (1.8, 1.1):
        residual = np.linalg.norm(b - (_rotate(a, co, si) + shift), axis=1)
        good = residual <= tolerance
        if good.sum() < max(13, .72 * len(a)):
            return None
        x, y = a[good], b[good]
        if np.any(np.ptp(x, axis=0) < size * .45):
            return None
        # Require actual background support on both sides of the subject.
        quadrants = (x[:, 0] >= 0).astype(int) + 2 * (x[:, 1] >= 0).astype(int)
        if np.count_nonzero(np.bincount(quadrants, minlength=4) >= 2) < 3:
            return None
        cx, cy = x.mean(0), y.mean(0)
        norm = np.sum((x-cx)**2)
        co = np.sum((x-cx) * (y-cy)) / norm
        si = np.sum(_cross(x-cx, y-cy)) / norm
        shift = cy - _rotate(cx, co, si)
    residual = np.linalg.norm(y - (_rotate(x, co, si) + shift), axis=1)
    scale = np.hypot(co, si)
    if (np.median(residual) > .44 or np.quantile(residual, .9) > .9 or
            np.any(np.abs(shift) > size * .16) or not .80 <= scale <= 1.25):
        return None
    return float(scale), shift, float(np.arctan2(si, co))


def _mask(shape, xy, confidence, ratio):
    """Keep a margin around all plausible person pixels in both views."""
    h, w = shape
    mask = np.full(shape, 255, "u1")
    border = max(4, round(min(w, h) * .023))
    mask[:border] = mask[-border:] = mask[:, :border] = mask[:, -border:] = 0
    if xy is None or np.count_nonzero(confidence > .18) < 6:
        mask[:, int(.16*w):int(np.ceil(.84*w))] = 0
    else:
        # In a vertical crop a raised hand can span nearly the whole width.
        # A bounding rectangle then erases the background beside the legs
        # (or beside the head when the lower half is occluded). Enclose all
        # confident joints with the same safety margin in both axes instead.
        pixels = xy[confidence > .18] * ratio
        margin = max(12., .085 * np.ptp(pixels[:, 1]))
        corners = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
        padded = (pixels[:, None, :] + corners * margin).reshape(-1, 2)
        hull = cv.convexHull(np.rint(padded).astype(np.int32))
        cv.fillConvexPoly(mask, hull, 0)
    return mask


def _pair(ref, gray, mask, features, size):
    options = dict(winSize=(19, 19), maxLevel=3, minEigThreshold=.00015,
                   criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 18, .01))
    dest, status, error = cv.calcOpticalFlowPyrLK(ref, gray, features, None, **options)
    a = features.reshape(-1, 2)
    b = dest.reshape(-1, 2)
    good = (status[:, 0] == 1) & (error[:, 0] < 22.) & np.isfinite(b).all(axis=1)
    good &= (b >= 1.).all(axis=1) & (b < size-1).all(axis=1)
    a, b = a[good], b[good]
    col, row = np.rint(b).astype(int).T
    keep = mask[row, col] > 0
    a, b = a[keep], b[keep]
    if len(a) < max(14, .43 * len(features)):
        return None
    back, status, _ = cv.calcOpticalFlowPyrLK(gray, ref, b.copy(), None, **options)
    good = (status[:, 0] == 1) & (np.linalg.norm(back - a, axis=1) < .75)
    if good.sum() < max(14, .70 * len(a)):
        return None
    center = (size - 1.) * .5
    return _fit(a[good]-center, b[good]-center, size)


class Camera:
    """Bounded memory and work, independent of the frame count and source size."""

    def __init__(self, width, height, times):
        self.size = np.rint(np.array([width, height])*min(1., 416./max(width, height))).astype(int)
        self.ratio = self.size / (width, height)
        self.times = times
        self.edge = max(width, height)
        self.anchor = self.recent = self.roll = None
        self.next_time = -np.inf
        self.pairs = {}
        self.reserve = self.gap = None
        self.bridges = {}
        self.uniform = {}

    @staticmethod
    def _features(gray, mask):
        return cv.goodFeaturesToTrack(gray, maxCorners=160, qualityLevel=.015, minDistance=7,
                                      mask=mask, blockSize=5)

    def observe(self, i, image, detection, cut):
        if cut:
            self.reserve = self.gap = None
            self.anchor = self.recent = None
            self.next_time = -np.inf
        t = self.times[i]
        if min(self.size) < 80 or (t < self.next_time and i+1 < len(self.times)):
            return
        self.next_time = t + 1/16.
        gray = cv.cvtColor(cv.resize(image, tuple(self.size), interpolation=cv.INTER_AREA), cv.COLOR_RGB2GRAY)
        mask = _mask(gray.shape, detection.points if detection else None,
                     detection.confidence if detection else None, self.ratio)
        track = np.array([1., 0., 0., 0.])
        if self.anchor is not None:
            start, ref, features, last, previous = self.anchor
            pair = _pair(ref, gray, mask, features, self.size)
            if pair is None and self.recent is not None and start != last:
                # A zoom can push most of the reference corners out of the
                # picture. Retry with the last measured frame, never with a
                # new local origin or with extrapolated foreground movement.
                alt_gray, alt_mask = self.recent
                alt = self._features(alt_gray, alt_mask)
                if alt is not None and len(alt) >= 14:
                    pair = _pair(alt_gray, gray, mask, alt, self.size)
                    if pair is not None:
                        start, ref, features = last, alt_gray, alt
                        previous = self.pairs[last]
            if pair is None and self.reserve is not None:
                # A foreground occluder can cover most reference features
                # when a new anchor is taken. Try the previous clean view
                # before abandoning the shot. Never extrapolate a transform.
                old, image0, corners0, mapping = self.reserve
                if start != old and t - self.times[old] <= 4.:
                    pair = _pair(image0, gray, mask, corners0, self.size)
                    if pair is not None:
                        start, ref, features, previous = old, image0, corners0, mapping
            if pair is None:
                if t - self.times[last] <= 1.25:
                    self.gap = last
                    return
                # A new reference without a bridge must not introduce a jump.
                self.pairs[i] = None
                self.anchor = self.recent = self.reserve = self.gap = None
                return
            scale, shift, angle = pair
            track[0] = previous[0] * scale
            track[1:3] = (_rotate(previous[1:3] * self.ratio, np.cos(angle), np.sin(angle)) *
                          scale + shift) / self.ratio
            track[3] = previous[3] + angle
            if self.gap == last and t - self.times[last] > .36:
                self.bridges[i] = last
            self.gap = None
            self.pairs[i] = track
            self.recent = gray, mask
            if (abs(scale-1.) < .043 and abs(angle) < .026 and np.max(np.abs(shift)/self.size) < .04
                    and t - self.times[start] <= 2.):
                self.anchor = start, ref, features, i, previous
                return
            self.anchor = start, ref, features, i, previous
        features = self._features(gray, mask)
        if features is None or len(features) < 14:
            if self.anchor is None:
                # Too few corners can mean an occlusion or parallax. Only
                # a genuinely uniform, well exposed border is a candidate
                # for the optional in-place assumption. Store one bit per
                # sample so a long take need not keep any extra images.
                border = gray[mask > 0]
                self.uniform[i] = (border.size >= .15 * gray.size and
                                   8. < border.mean() < 248. and border.std() < 3.)
                self.next_time = t + .5
            return
        if self.anchor is not None:
            old, image0, corners0, _, mapping = self.anchor
            self.reserve = old, image0, corners0, mapping
        else:
            self.reserve = None
        self.anchor = i, gray, features, i, track
        self.recent = self.gap = None
        self.pairs[i] = track

    def _covered(self, indices, t, profile):
        # Ordinary VFR holes are not a measured background recovery. Only
        # permit a bounded gap if the same background was reidentified and
        # the transforms continue the motion on either side of the gap.
        gaps = np.flatnonzero(np.diff(t) > .36)
        if not len(gaps):
            return True
        if len(gaps) * 6 > len(t):
            return False
        units = np.array([.025, .025*self.edge, .025*self.edge, .025])
        for a in gaps:
            b = a + 1
            span = t[b]-t[a]
            if (span > 1.25 or a < 2 or b+2 >= len(t) or
                    self.bridges.get(indices[b]) != indices[a]):
                return False
            if (np.max(np.diff(t[a-2:a+1])) > .36 or np.max(np.diff(t[b:b+3])) > .36 or
                    np.max(np.diff(self.times[indices[a]:indices[b]+1])) > .36):
                return False
            change = (profile[b]-profile[a]) / units
            if np.max(np.abs(change)) > 3.:
                return False
            left = (profile[a]-profile[a-2]) * (span/(t[a]-t[a-2])) / units
            right = (profile[b+2]-profile[b]) * (span/(t[b+2]-t[b])) / units
            if max(np.max(abs(left-change)), np.max(abs(right-change))) > 1.:
                return False
        return True

    def finish(self, shots):
        if not self.pairs:
            return None
        out = self.roll = None
        boundaries = np.r_[0, np.flatnonzero(np.diff(shots)) + 1, len(shots)]
        samples = np.fromiter(self.pairs, int)
        for first, end in zip(boundaries, boundaries[1:]):
            lo, hi = np.searchsorted(samples, [first, end])
            indices = samples[lo:hi]
            if len(indices) < 5 or any(self.pairs[k] is None for k in indices):
                continue
            t = self.times[indices]
            if t[0]-self.times[first] > .2000001 or self.times[end-1]-t[-1] > .2000001:
                continue
            profile = np.stack([self.pairs[k] for k in indices])
            if not self._covered(indices, t, profile):
                continue
            zoom = profile[:, 0]
            angle = profile[:, 3]
            shift = profile[:, 1:3] / self.edge
            if (np.max(zoom) > 4. or np.min(zoom) < .25 or
                    np.max(np.abs(shift)) > 1. or np.max(np.abs(angle)) > 1.4):
                continue
            # Accumulated subpixel flow on still backgrounds is not a camera move.
            ranges = np.ptp(np.quantile(profile, [.05, .95], axis=0), axis=0)
            # A small persistent optical zoom can otherwise resemble a
            # subtle approach, especially on long, steady shots.
            small_zoom = (ranges[0] >= .010 and len(zoom) >= 12 and
                          np.count_nonzero(np.abs(zoom-1.) >= .006) >= 5)
            if not (small_zoom or ranges[0] >= .023 and np.count_nonzero(np.abs(zoom-1.) >= .015) >= 3
                    or ranges[3] >= .028 and np.count_nonzero(np.abs(angle) >= .02) >= 3
                    or np.max(ranges[1:3]) >= .035*self.edge and
                    np.count_nonzero(np.max(np.abs(shift), axis=1) >= .025) >= 3):
                continue
            if out is None:
                out = np.zeros((len(shots), 3), "f")
                out[:, 0] = 1.
                self.roll = np.zeros(len(shots), 'f')
            self.roll[first:end] = np.interp(self.times[first:end], t, angle)
            for k in range(3):
                out[first:end, k] = np.interp(self.times[first:end], t, profile[:, k])
        return out

    def in_place(self, movement, shots, points, support, width, height):
        """Use the stationary-feet prior only when no background was tracked."""
        if len(self.uniform) < 3:
            return movement, None
        assumed = None
        samples = np.fromiter(self.uniform, int)
        measured = np.fromiter(self.pairs, int)
        bounds = np.r_[0, np.flatnonzero(np.diff(shots))+1, len(shots)]
        for first, end in zip(bounds, bounds[1:]):
            if end-first < 16:
                continue
            if np.searchsorted(measured, end) != np.searchsorted(measured, first):
                continue
            lo, hi = np.searchsorted(samples, [first, end])
            idx = samples[lo:hi]
            if (len(idx) < 3 or idx[0] != first or
                    self.times[end-1]-self.times[idx[-1]] > .60 or
                    not all(self.uniform[k] for k in idx)):
                continue
            section = slice(first, end)
            zoom = _stance_scale(points[section], support[section], self.times[section], width, height)
            if zoom is None:
                continue
            if assumed is None:
                assumed = np.zeros(len(shots), bool)
            if movement is None:
                movement = np.zeros((len(shots), 3), "f")
                movement[:, 0] = 1.
            movement[section, 0] = zoom
            assumed[section] = True
        return movement, assumed


def _stance_scale(points, support, times, width, height):
    """A conditional in-place prior for a uniform backdrop, never a measurement."""
    if len(points)<16 or times[-1]-times[0]<.75 or np.max(np.diff(times)) > .25:
        return None
    ids = [11, 12, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
    confidence = points[:, ids, 2]
    if (not support[:, ids[:8]].all() or confidence[:, :8].min()<.65 or
            np.mean(np.min(confidence[:, :8], axis=1)>.85)<.90):
        return None
    # A centre zoom must explain both legs, pelvis and shoulders together,
    # including their absolute positions, with no free rotation or shift.
    x = points[:, ids, :2] - np.array([width, height])*.5
    anchor = np.median(x, axis=0)
    size = np.linalg.norm(anchor[:2].mean(axis=0)-anchor[6:8].mean(axis=0))
    if size < .28 * max(width,height):
        return None
    scale = np.einsum('nij,ij->n',x,anchor)/np.sum(anchor*anchor)
    if scale.min()<.55 or scale.max()>1.8 or np.ptp(np.percentile(scale,[5,95]))<.07:
        return None
    drift = np.linalg.norm(x/scale[:, None, None]-anchor, axis=2)/size
    if np.percentile(drift,95)>.020 or drift.max()>.045:
        return None
    from gnmstudio.body_recovery import _trace
    smooth = np.exp(_trace(times, np.log(scale), confidence[:, :8].mean(axis=1)))
    if not np.isfinite(smooth).all() or np.any(np.abs(smooth-scale)>.035):
        return None
    zoom = smooth/smooth[0]
    if np.min(zoom) < .35 or np.max(zoom) > 3.:
        return None
    return zoom


def rectify(points, camera_motion, width, height, *, roll=None, world=None):
    """Return solver pixels. The transient 3D observations rotate with the image."""
    if camera_motion is None:
        return points
    out = points.copy()
    center = np.array([width/2., height/2.])
    for start in range(0, len(points), 1024):
        block = slice(start, start + 1024)
        coefficients = camera_motion[block]
        active = np.any(coefficients != (1., 0., 0.), axis=1)
        if roll is not None:
            active |= roll[block] != 0.
        if not active.any():
            continue
        block_points = out[block, :, :2]
        c = coefficients[active]
        normalized = (block_points[active] - center - c[:, None, 1:]) / c[:, None, :1]
        if roll is not None:
            angle = -roll[block][active, None].astype(float)
            co, si = np.cos(angle), np.sin(angle)
            normalized = _rotate(normalized, co, si)
            if world is not None:
                data = world[block, :, :2]
                data[active] = _rotate(data[active], co, si)
        block_points[active] = center + normalized
    return out

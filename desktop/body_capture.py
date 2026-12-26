"""Single-person pose capture using two locally verified OpenCV Zoo networks.

No MediaPipe SDK, GPU context, global OpenCV thread change, service or network.
Model references and original fingerprints are in desktop/body_assets/README.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

from gnmstudio import aux_assets

BUNDLED = Path(__file__).resolve().parent / "body_assets"
_library = BUNDLED.parents[1] / "models/opencv/body_assets"
if all((_library / aux_assets.WEIGHTS[k].name).is_file() for k in aux_assets.BODY):
    BUNDLED = _library
_KEYS = {aux_assets.WEIGHTS[k].name: k for k in aux_assets.BODY}
MODELS = {name: (aux_assets.WEIGHTS[k].size, aux_assets.WEIGHTS[k].sha256)
          for name, k in _KEYS.items()}


def weights(path, name):
    if path is None or isinstance(path, (tuple, list)):
        return aux_assets.locate(path or (), _KEYS[name])[1]
    # Keep explicit legacy folder arguments strict: never mask an invalid
    # path supplied for checking a particular copy with the bundled file.
    return aux_assets.checked_bytes(Path(path) / name, _KEYS[name])


def _load(path, name):
    data = weights(path, name)
    try:
        return cv.dnn.readNetFromONNX(np.frombuffer(data, np.uint8))
    except cv.error as exc:
        raise RuntimeError(f"当前 OpenCV 无法载入 {name}，请使用桌面整包的环境") from exc


def _run(net, x):
    net.setInput(np.ascontiguousarray(x, dtype="f"))
    # OpenCV commonly returns detector tensors in a different order between
    # versions. Their dimensions are fixed by the pinned checkpoints.
    return {a.size: a for a in net.forward(net.getUnconnectedOutLayersNames())}


def _anchors():
    # SSD feature maps at strides 8, 16 and 32. The final three layers
    # predict six candidates per point on the same 7x7 grid.
    grids = []
    for side, repeats in ((28, 2), (14, 2), (7, 6)):
        y, x = np.indices((side, side), dtype="f")
        cells = (np.column_stack((x.ravel(), y.ravel())) + .5) * (224 / side)
        grids.append(np.repeat(cells, repeats, axis=0))
    return np.vstack(grids)


_ANCHORS = _anchors()
_MAIN = np.array([11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28])
_TORSO = np.array([11, 12, 23, 24])
_LEGS = np.array([25, 26, 27, 28])
_UNIT = np.array([0., -1.])


@dataclass
class Region:
    center: np.ndarray
    radius: float
    up: np.ndarray


@dataclass
class Detection:
    points: np.ndarray        # 33x2, display pixels, top left origin
    world: np.ndarray         # 33x3, metric estimate in camera coordinates
    confidence: np.ndarray    # lower of visibility and presence probabilities
    score: float
    next_region: Region
    quality: float
    support: np.ndarray | None = None   # anatomical evidence; preserve raw point confidence
    heat: np.ndarray | None = None      # local peak logits, retained only while tracking


def _unit(v):
    return v / max(1e-6, np.linalg.norm(v))


def _valid_region(roi, width, height):
    return (np.isfinite(roi.center).all() and np.isfinite(roi.up).all()
            and np.linalg.norm(roi.up) > .9 and 12 < roi.radius < max(width, height) * 1.1
            and 0 <= roi.center[0] < width and 0 <= roi.center[1] < height)


def _detect(net, rgb):
    h, w = rgb.shape[:2]
    scale = 224 / max(w, h)
    offset = (224 - np.array([w, h]) * scale) / 2
    mat = np.array([[scale, 0, offset[0]], [0, scale, offset[1]]])
    square = cv.warpAffine(rgb, mat, (224, 224), borderValue=(128, 128, 128))
    outputs = _run(net, ((square.astype("f") - 127.5) / 127.5).transpose(2, 0, 1)[None])
    logits = outputs[2254].reshape(-1)
    data = outputs[2254 * 12].reshape(2254, 12)
    strong = np.flatnonzero(logits > -.4)
    if not len(strong):
        return None
    # Average neighboring SSD anchors associated with the top face, never
    # average distant people. Only single-subject footage is supported.
    centers = data[strong, :2] + _ANCHORS[strong]
    peak = np.argmax(logits[strong])
    close = np.linalg.norm(centers - centers[peak], axis=1) < max(5., data[strong[peak], 2] * .4)
    ix = strong[close]
    pts = data[ix, 4:8].reshape(-1, 2, 2) + _ANCHORS[ix, None, :]
    hips, head = (np.average(pts, axis=0, weights=np.exp(np.clip(logits[ix], -8, 8))) - offset) / scale
    roi = Region(hips, float(1.25 * np.linalg.norm(head - hips)), _unit(head - hips))
    return roi if _valid_region(roi, w, h) else None


def _landmark_support(output, xyv, conf, *, with_heat=False):
    """Cross-check weak limb predictions against the same model's other heads.

    A high person score does not imply all limbs are visible. A wrist may
    be regressed onto clothing even though its local heatmap has no peak.
    Neither a single weak peak nor merely touching a silhouette edge is a
    reason to discard a strong detection.
    """
    support = np.ones(33, dtype=bool)
    if 65536 not in output or 159744 not in output:
        return (support, None) if with_heat else support
    seg = output[65536].reshape(256, 256)
    heat = output[159744].reshape(64, 64, 39)
    # Joint coordinates are in the 256 px affine crop, not source pixels.
    x, y = np.clip(xyv[:33, :2], 0, 255).astype(int).T
    offsets = np.arange(-5, 6)
    gx = np.clip(x[:, None]+offsets, 0, 255)
    gy = np.clip(y[:, None]+offsets, 0, 255)
    silhouette = seg[gy[:, :, None], gx[:, None, :]].max(axis=(1, 2))
    offsets = np.arange(-2, 3)
    hx = np.clip(x[:, None]//4 + offsets, 0, 63)
    hy = np.clip(y[:, None]//4 + offsets, 0, 63)
    peak = heat[hy[:, :, None], hx[:, None, :], np.arange(33)[:, None, None]].max(axis=(1, 2))
    # Raw logits, not probabilities. A small background patch must also
    # have weak landmark support before rejecting a limb point.
    limbs = np.r_[13:23, 25:33]
    weak = (silhouette < -5.) & (peak < .5) & (conf < .9)
    support[limbs] = ~weak[limbs]
    for start, stop in ((13, 23), (14, 23), (25, 33), (26, 33)):
        pair = [start, start+2]
        if peak[pair].max() < .3 and conf[pair].max() < .92:
            support[start:stop:2] = False
    return (support, peak) if with_heat else support


def _check_arm_jumps(detection, previous):
    """Check abrupt elbow and wrist relocations against landmark heatmaps.

    On occlusion a regression can place both joints on the visible torso
    with high presence and visibility scores. Retain a measured fast swing
    when either joint has a strong peak, and keep raw observations intact.
    """
    if detection.heat is None or detection.support is None:
        return
    p = detection.points
    down = (p[23]+p[24]-p[11]-p[12])*.5
    size2 = float(down @ down)
    if size2 < 36.:
        return
    # Translation, scale and in-plane roll should not look like arm motion.
    axes = np.array([[down[1], down[0]], [-down[0], down[1]]]) / size2
    for side in (0, 1):
        pair = [13+side, 15+side]
        if not detection.support[pair].all() or detection.confidence[pair].min() < .5:
            continue
        local = (p[pair]-p[11+side]) @ axes
        elbow_heat, wrist_heat = detection.heat[pair]
        if previous[side] is not None and elbow_heat < .45 and wrist_heat < .85:
            elbow_jump, wrist_jump = np.linalg.norm(local - previous[side], axis=1)
            if elbow_jump > .50 and wrist_jump > .80:
                detection.support[13+side:23:2] = False
                continue
        previous[side] = local
    confidence = detection.confidence * detection.support
    detection.quality = float(detection.score * (.42 + .58 * np.mean(confidence[_MAIN])))


def _pose(net, rgb, roi, *, allow_partial=False):
    h, w = rgb.shape[:2]
    if not _valid_region(roi, w, h):
        return None
    # Orthonormal camera-to-crop frame. One affine warp also supplies black
    # borders at the image edges without allocating a full-size padded frame.
    up = roi.up
    frame = np.array([[-up[1], up[0]], -up])
    linear = frame * (128 / roi.radius)
    mat = np.column_stack([linear, 128 - linear @ roi.center])
    tile = cv.warpAffine(rgb, mat, (256, 256))
    output = _run(net, tile[None].astype("f") / 255)
    score = float(output[1].item())
    if not .5 <= score <= 1:
        return None
    xyv = output[195].reshape(39, 5)
    world = output[117].reshape(39, 3)[:33].copy()
    if not np.isfinite(xyv).all() or not np.isfinite(world).all():
        return None
    world[:, :2] = world[:, :2] @ frame
    xy = (xyv[:, :2] - 128) @ frame * (roi.radius / 128) + roi.center
    p = xy[:33]
    conf = 1 / (1 + np.exp(-np.clip(xyv[:33, 3:].min(axis=1), -70, 70)))
    inside = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
    conf[~inside] = 0
    support, heat = _landmark_support(output, xyv, conf, with_heat=True)
    supported = conf * support
    torso = np.mean(conf[_TORSO])
    waist = p[[23, 24]].mean(axis=0)
    shoulders = p[[11, 12]].mean(axis=0)
    if torso < .62 or np.min(conf[_TORSO]) < .2:
        return None
    complete = (np.mean(supported[_LEGS]) >= .3 and inside[[27, 28]].any()
                and np.count_nonzero(supported[_MAIN] > .4) >= 8)
    if not complete:
        # Start each shot strictly on a full body. In an existing track,
        # temporarily hidden legs need not erase visible upper-body motion.
        if (not allow_partial or score < .75 or torso < .85 or np.min(conf[_TORSO]) < .55
                or np.count_nonzero(supported[_MAIN] > .5) < 6
                or np.linalg.norm(waist - roi.center) > .25 * roi.radius):
            return None
    if (np.linalg.norm(shoulders - waist) < max(6, .12 * roi.radius)
            or np.max(np.abs(world)) > 3):
        return None
    # The two auxiliary landmarks estimate center, rotation and extent of
    # the next pose crop. Bound their influence on camera jumps and outliers.
    axis = xy[34] - xy[33]
    span = np.linalg.norm(axis)
    aim = xy[33] if np.linalg.norm(xy[33] - waist) < .18 * roi.radius else waist
    if not .4 <= span / roi.radius <= 1.3:
        axis, span = shoulders - waist, .8 * roi.radius
    direction = _unit(axis)
    if np.dot(direction, up) < .5:
        direction = up
    extent = np.linalg.norm(p[supported > .6] - aim, axis=1).max(initial=0)
    radius = max(span * 1.24, extent * 1.12)
    radius = np.clip(radius, .86 * roi.radius, 1.18 * roi.radius)
    follow = Region(.22 * roi.center + .78 * aim, float(.45 * roi.radius + .55 * radius),
                    _unit(.35 * up + .65 * direction))
    quality = float(score * (.42 + .58 * np.mean(supported[_MAIN])))
    return Detection(p.astype("f"), world, conf, score, follow, quality, support, heat)


class Tracker:
    """One detector per capture. Reset on cuts. No cross-file model state."""

    def __init__(self, path=None):
        self.detector, self.pose = (_load(path, name) for name in MODELS)
        self.region = None
        self.last_thumbnail = None
        self.arm_reference = [None, None]

    def __call__(self, rgb):
        if (not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3
                or rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 32):
            raise ValueError("需使用至少 32 × 32 的 RGB 视频")
        h, w = rgb.shape[:2]
        thumbnail = cv.resize(rgb, (32, 24), interpolation=cv.INTER_AREA)
        cut = False
        if self.last_thumbnail is not None:
            diff = cv.absdiff(self.last_thumbnail, thumbnail)
            cut = bool(np.mean(diff) > 50 and np.mean(diff.max(2) > 55) > .5)
        self.last_thumbnail = thumbnail
        previous = None if cut else self.region
        selected = _pose(self.pose, rgb, previous, allow_partial=True) if previous is not None else None
        if selected is None or selected.quality < .65:
            # The detector can crop a raised hand, a shoe, or only find a
            # face high in a portrait. A full-height fallback covers those.
            proposal = _detect(self.detector, rgb)
            regions = [proposal] if proposal else []
            x = w * .5 if proposal is None else float(proposal.center[0])
            regions.append(Region(np.array([x, .5 * h]), .56 * h, _UNIT))
            if abs(x - .5 * w) > .16 * h or w > h:
                regions.append(Region(np.array([w * .5, .5 * h]), .55 * max(w, h), _UNIT))
            for roi in regions:
                candidate = _pose(self.pose, rgb, roi)
                if candidate is None:
                    continue
                if previous is not None:
                    shift = np.linalg.norm(candidate.next_region.center - previous.center)
                    if shift > .95 * previous.radius:
                        continue
                if selected is None or selected.quality < candidate.quality:
                    selected = candidate
        if previous is None or selected is None:
            self.arm_reference = [None, None]
        if selected is not None:
            _check_arm_jumps(selected, self.arm_reference)
        self.region = selected.next_region if selected else None
        return selected, cut


def _brief_arm_loss(local, heat, confidence, reliable, times, adjacent):
    """Find a short collapse towards an occluder even if there is no large jump."""
    weak = reliable & (heat.max(axis=1) < .60) & (confidence.max(axis=1) < .80)
    rejected = np.zeros(len(local), bool)
    if not (weak[:-1] & weak[1:]).any():
        return rejected
    clear = reliable & (heat.min(axis=1) > .9) & (confidence.min(axis=1) >= .85)
    starts = np.flatnonzero(weak[1:] & clear[:-1]) + 1
    ends = np.flatnonzero(weak[:-1] & ~weak[1:]) + 1
    for first, pos in zip(starts, np.searchsorted(ends, starts)):
        if pos == len(ends):
            break
        last = ends[pos]
        a = first-1
        if not 2 <= last-first <= 48 or not clear[last] or not adjacent[a:last].all():
            continue
        span = times[last]-times[a]
        if span > .75 or np.linalg.norm(local[last]-local[a], axis=1).max() > .32:
            continue
        # Both the elbow and wrist must be pulled in the same direction
        # relative to a well-supported trajectory on either side.
        mix = (times[first:last]-times[a]) / span
        line = local[a] + mix[:, None, None]*(local[last]-local[a])
        shift = np.median(local[first:last]-line, axis=0)
        size = np.linalg.norm(shift, axis=1)
        if size.min() > .12 and shift[0] @ shift[1] > .5*size.prod():
            rejected[first:last] = True
    return rejected


def _motion_support(points, evidence, times, shots, support, progress=None):
    """Refine the offline visibility masks without altering any observations.

    evidence is the two elbow and wrist logits followed by the two foot
    averages (ankle, heel and toe). A missing heatmap cannot remove a point.
    """
    if len(points) < 2:
        return
    # Require two consecutive weak feet frames. A single weak foot,
    # compression artifact or a cut is not evidence of a shared occluder.
    foot = evidence[:, 4:]
    dt = np.diff(times)
    adjacent = (np.diff(shots) == 0) & (dt <= .20 + 1.e-8)
    visible = points[:, 27:33, 2].mean(axis=1)
    weak = (foot.mean(1) < .05) & (foot.max(1) < .4) & (visible < .88)
    pair = weak[:-1] & weak[1:] & adjacent
    hidden = np.r_[False, pair] | np.r_[pair, False]
    if hidden.any():
        clear = (foot.mean(1) > .35) & (visible > .80)
        trusted = np.zeros(int(shots[-1])+1, bool)
        trusted[shots[clear]] = True
        hidden &= trusted[shots]
        support[hidden, 27:33] = False
        for knee in (25, 26):
            support[hidden & (points[:, knee, 2] < .85), knee] = False

    # An occluder can put both inferred joints on the torso. Check the
    # abrupt *return* as well as the departure. A held real pose cannot
    # be discarded merely because one of its peaks is weak.
    xy = points[:, :, :2]
    down = .5 * (xy[:, 23] + xy[:, 24] - xy[:, 11] - xy[:, 12])
    size2 = (down*down).sum(1)
    dx, dy = down.T
    axes = np.stack((dy, dx, -dx, dy), axis=1).reshape(-1, 2, 2) / np.maximum(36., size2)[:, None, None]
    for side in range(2):
        pair = [13+side, 15+side]
        local = (xy[:, pair] - xy[:, 11+side:12+side]) @ axes
        speed = np.linalg.norm(np.diff(local, axis=0), axis=-1)
        heat = evidence[:, [side, 2+side]]
        reliable = (size2 >= 36.) & np.isfinite(heat).all(1)
        missing = _brief_arm_loss(local, heat, points[:, pair, 2], reliable, times, adjacent)
        support[missing, 13+side:23:2] = False
        steps = (adjacent & reliable[1:] & reliable[:-1] &
                 (speed[:, 0] > np.maximum(.28, 4.*dt)) &
                 (speed[:, 1] > np.maximum(.60, 8.*dt)))
        jumps = np.flatnonzero(steps)+1
        start_at = 0
        for j, first in enumerate(jumps):
            if progress and j % 256 == 0:
                progress(int(first), len(points), "正在复核肢体遮挡")
            if first < start_at or points[first-1, pair, 2].min() < .5:
                continue
            prior = local[first-1]
            for last in jumps[j+1:j+9]:
                if times[last]-times[first-1] > 1. or last-first > 120 or shots[last] != shots[first-1]:
                    break
                if last-first < 2 or points[last, pair, 2].min() < .5:
                    continue
                if last < len(steps) and steps[last]:
                    continue  # Another jump on the next frame is not a stable return.
                if np.linalg.norm(local[last, 1]-prior[1]) > .7*speed[first-1, 1]:
                    continue
                if not (np.all(reliable[first:last]) and np.all(adjacent[first:last])):
                    continue
                # Require weak heatmaps inside and a stronger landmark
                # outside the gap. Preserve a measured fast out-and-back.
                if heat[first:last].max() >= 1.:
                    break
                if (max(heat[first-1].max(), heat[last].max()) < .65 or
                        min(heat[first-1].max(), heat[last].max()) < .15 or
                        np.median(heat[first:last], axis=0).max() > .50):
                    continue
                # Compare with a time-based interpolation of both flanks.
                alpha = (times[first:last]-times[first-1]) / (times[last]-times[first-1])
                line = prior + alpha[:, None, None]*(local[last]-prior)
                gap = np.median(np.linalg.norm(local[first:last]-line, axis=-1), axis=0)
                if gap[0] < .25 or gap[1] < .55:
                    continue
                support[first:last, 13+side:23:2] = False
                # If an occluder extends to the shoulder, the regressor can
                # put it on the opposite side of the torso and swap the hips.
                # The arm then rotates with an incorrect parent even after
                # interpolation. Require both signed widths to collapse
                # and recover at the same time as the confirmed arm gap.
                section = xy[first-1:last+1]
                across = section[:, [11, 23]] - section[:, [12, 24]]
                widths = (across * axes[first-1:last+1, None, :, 0]).sum(2)
                ends = widths[[0, -1]]
                span = np.abs(ends).min(0)
                if (np.all(span > [.30, .15]) and (ends[0]*ends[1] > 0.).all()):
                    ratio = widths[1:-1]*np.sign(ends[0]) / span
                    contracted = np.median(ratio, axis=0)
                    inverted = np.count_nonzero(np.all(ratio < .25, axis=1)) >= 2
                    if (np.min(ratio[[0, -1], 0]) < .75 and
                            (np.all(contracted < .65) or (inverted and np.all(contracted < .80)))):
                        support[first:last, [11+side, 23+side]] = False
                start_at = last + 1
                break


def analyze(path, model, base, *, first=0, last=None, radius=2, stabilize=True, progress=None, assets=None,
            depth_mode="auto", focal_px=None):
    """Decode the inclusive zero-based selection in the same order as Studio."""
    from desktop.workflow import Media
    from desktop import body_camera
    from gnmstudio.body_motion import MAX_FRAMES
    from gnmstudio.body_ik import solve

    if progress:
        progress(0, 1, "正在检查原片")
    media = Media([Path(path)], progress=progress)
    try:
        if not media.video:
            raise ValueError("请选择单人全身视频")
        last = media.total - 1 if last is None else last
        if type(first) is not int or type(last) is not int or not 0 <= first <= last < media.total:
            raise ValueError(f"入点和出点需位于原片的第 1 至 {media.total} 帧")
        n = last - first + 1
        if n > MAX_FRAMES:
            raise ValueError(f"每次最多分析 {MAX_FRAMES} 帧，请指定选段")
        if progress:
            progress(0, n, "正在校验全身动作组件")
        media.low_memory(True)
        width, height = media.size
        times = media.timing.segment(first, last + 1)
        last_duration = media.timing.seconds(last + 1) - times[-1]
        fps = media.fps
        hint = media.video_hash
        tracker = Tracker(assets)
        camera = body_camera.Camera(width, height, times) if depth_mode == 'auto' else None
        world = np.zeros((n, 33, 3), "f")
        points = np.zeros_like(world)
        confidence = np.zeros(n, "f")
        support = np.ones((n, 33), bool)
        # Four arm heatmap peaks and one aggregate per foot. Retain no
        # images or segmentation maps in the offline verification pass.
        evidence = np.full((n, 6), np.nan, "f")
        shots = np.zeros(n, "i")
        shot = 0
        for i in range(n):
            if progress:
                progress(i, n, "正在跟踪身体")
            frame = media[i + first]
            detection, cut = tracker(frame)
            if camera is not None:
                camera.observe(i, frame, detection, cut)
            shot += int(cut)
            shots[i] = shot
            if detection is not None:
                world[i] = detection.world
                points[i, :, :2] = detection.points
                points[i, :, 2] = detection.confidence
                confidence[i] = detection.quality
                if detection.support is not None:
                    support[i] = detection.support
                if detection.heat is not None:
                    evidence[i, :4] = detection.heat[13:17]
                    evidence[i, 4:] = detection.heat[27:33].reshape(3, 2).mean(0)
        digest = getattr(media, "video_content_hash", "")
        media.verify_video_file()
        del tracker
    finally:
        media.close()
    _motion_support(points, evidence, times, shots, support, progress)
    del evidence
    movement = camera.finish(shots) if camera is not None else None
    stance_zoom = None
    if camera is not None and stabilize and focal_px is None:
        movement, stance_zoom = camera.in_place(movement, shots, points, support, width, height)
    roll = camera.roll if camera is not None else None
    rectified = body_camera.rectify(points, movement, width, height, roll=roll, world=world)
    take = solve(model, base, world, rectified, confidence, shots, times, width=width,
                 height=height, fps=fps, last_duration=last_duration, offset=first,
                 radius=radius, stabilize=stabilize, progress=progress,
                 depth_mode=depth_mode, focal_px=focal_px, support=support)
    take.points = points
    take.camera_motion = movement
    take.camera_roll = roll
    take.stance_zoom = stance_zoom
    take.source_hint = hint
    if digest:
        take.meta["source_content_sha256"] = digest
    return take.validate()


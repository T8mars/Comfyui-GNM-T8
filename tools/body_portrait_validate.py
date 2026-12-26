"""Offline 9:16 tracking regression with the bundled synthetic performer.

The same camera motion, actor and independent occluders are encoded and then
decoded by Studio. A matched unobstructed take is a *consistency* reference
for motion and limbs, not ground truth about real-world human motion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from desktop import body_capture, body_stage
from gnmstudio import body
from gnmstudio._google.shape.gnm_numpy import GNM
from tools.body_depth_validate import OBS, main_joints
from tools.body_example import _background

W, H, N, RATE = 540, 960, 72, 24
BASE = ("static", "walkin", "retreat", "zoom", "panzoom", "tiltzoom",
        "blockzoom", "plainzoom", "walkinzoom", "retreatzoom")


def clip(dest, mode):
    if mode not in BASE or dest.exists():
        raise ValueError("Choose a new portrait test clip")
    # Match the known clean background of the rendered wave to extract the
    # synthetic actor. Re-encode every test with the same software codec.
    background = _background(576, 768)[:, :, ::-1].copy()
    rng = np.random.default_rng(347)
    bg = np.full((H, W, 3), (182, 167, 152), np.uint8)
    for _ in range(370):
        x, y = rng.integers(0, [W, H]).tolist()
        v = int(rng.integers(6, 26))
        color = rng.integers(70, 205, size=3).tolist()
        cv.rectangle(bg, (x-v, y-v), (x+v, y+v), color, -1)
    if mode == "plainzoom":
        bg.fill(159)
    cap = cv.VideoCapture(str(body_stage.MOVIE))
    writer = cv.VideoWriter(str(dest), cv.VideoWriter_fourcc(*"mp4v"), RATE, (W, H))
    try:
        if not writer.isOpened():
            raise RuntimeError("Could not open the local MPEG-4 encoder")
        for i in range(N):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Incomplete synthetic motion source")
            t = i/(N-1)
            scale = 1.
            if mode.startswith("retreat"):
                scale = 1./(1.+.18*t)
            elif mode.startswith("walkin"):
                scale = 1./(1.+.15*(1-t))
            actor = cv.absdiff(frame, background).max(axis=-1) > 29
            actor = cv.morphologyEx(actor.astype("u1"), cv.MORPH_CLOSE, np.ones((5, 5), "u1"))
            actor = cv.dilate(actor, np.ones((3, 3), "u1"))
            trans = cv.getRotationMatrix2D((288, 384), 0, scale*1.05)
            trans[:, 2] += ((W-576)/2, (H-768)/2)
            mask = cv.warpAffine(actor, trans, (W, H)) == 1
            rendered = cv.warpAffine(frame, trans, (W, H))
            canvas = bg.copy()
            canvas[mask] = rendered[mask]
            mat = cv.getRotationMatrix2D((W/2, H/2), 11*t if mode == "tiltzoom" else 0.,
                                         1.+.16*t if "zoom" in mode else 1.)
            if mode == "panzoom":
                mat[0, 2] += 16*np.sin(t*2*np.pi)
            out = cv.warpAffine(canvas, mat, (W, H), borderMode=cv.BORDER_REPLICATE)
            if mode == "blockzoom" and 20 <= i < 31:
                cv.rectangle(out, (0, 620), (W, H), (170, 147, 149), -1)
            writer.write(out)
    finally:
        cap.release()
        writer.release()


def obstruct(src, dest, side, edge, first, end):
    if dest.exists() or side not in ("arm", "bottom") or not 0 <= first < end <= N:
        raise ValueError("Invalid occlusion test")
    cap = cv.VideoCapture(str(src))
    writer = cv.VideoWriter(str(dest), cv.VideoWriter_fourcc(*"mp4v"), RATE, (W, H))
    rect = ((0, edge), (W, H)) if side == "bottom" else ((edge, 20), (W, 490))
    try:
        if not writer.isOpened():
            raise RuntimeError("Could not open the test video encoder")
        for i in range(N):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Incomplete base clip")
            if first <= i < end:
                cv.rectangle(frame, *rect, (170, 147, 149), -1)
            writer.write(frame)
    finally:
        cap.release()
        writer.release()


def cases(folder):
    for name in BASE:
        path = folder / (name+".mp4")
        clip(path, name)
        yield path, name, None
    for fixture in ("zoom", "retreatzoom", "walkinzoom"):
        masks = [("bottom", k, 20, 31) for k in (565, 625, 665, 720, 795)]
        masks += [("arm", k, 40, 53) for k in (322, 375, 425)]
        if fixture == "zoom":
            masks += [("bottom", 625, a, b) for a, b in ((2, 11), (8, 26), (14, 39), (48, 70), (50, 72))]
        for side, edge, first, end in masks:
            path = folder/f"{fixture}-{side}-{edge}-{first}-{end}.mp4"
            obstruct(folder/(fixture+".mp4"), path, side, edge, first, end)
            yield path, fixture, (side, edge, first, end)


def positions(model, bind, take):
    joints = main_joints(model)
    pose = np.stack([model.joint_transforms_world(bind, np.deg2rad(a), p)[:, :3, 3]
                     for a, p in zip(take.degrees, take.translation, strict=True)])
    return (pose[:, joints]-pose[:, :1])*100.


def check_limbs(reference, m, delta, side, edge, first, end):
    ids = np.array([2, 4] if side == "arm" else [8, 9, 10, 11])
    region = OBS[ids]
    window = np.arange(first, end)
    # Count only locations clearly inside the rectangle according to
    # unoccluded source pixels. The pose network itself is not a labeler.
    x, y, confidence = reference.points[window][:, region].transpose(2, 0, 1)
    inside = ((x >= edge+6) & (y >= 26) & (y <= 484)) if side == "arm" else y >= edge+6
    target = inside & (confidence >= .5) & (reference.joint_source[window][:, region] == 0)
    direct = m.joint_source[window][:, region] == 0
    error = np.linalg.norm(delta[window][:, ids], axis=-1)
    vel = np.linalg.norm(delta[end, ids]-delta[end-1, ids], axis=-1) if end < N else None
    return dict(start=first, end_exclusive=end, side=side, edge_px=edge,
                estimated_hidden=int(target.sum()), direct_in_mask=int((target & direct).sum()),
                direct_in_window=int(direct.sum()), joint_samples=int(error.size),
                pose_p95_cm=float(np.percentile(error, 95)),
                return_step_p95_cm=float(np.percentile(vel, 95)) if vel is not None else None)


def exercise(model, folder):
    base = body.Pose.neutral(model)
    bind = model.joint_positions_bind_pose(body.identity_coefficients(model, base)).astype(float)
    rows, references = {}, {}
    for path, fixture, mask in cases(folder):
        m = body_capture.analyze(path, model, base)
        if len(m) != N:
            raise RuntimeError("Unexpected decoded frame count")
        pos = positions(model, bind, m)
        if not mask:
            references[fixture] = (m, pos)
        z = m.translation[:, 2].astype(float)*100
        control = fixture.replace("zoom", "")
        if control in ("walkin", "retreat"):
            delta = z - references[control][0].translation[:, 2].astype(float)*100
        else:
            control, delta = "stationary", z
        expected = 1.+np.linspace(0, .16, N) if "zoom" in fixture else np.ones(N)
        measured = m.camera_motion[:, 0].astype(float) if m.camera_motion is not None else np.ones(N)
        entry = dict(fixture=fixture, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     pixels_sha256=hashlib.sha256(m.points.tobytes()).hexdigest(),
                     frames=N, valid=int(m.valid.sum()), filled=int(m.filled.sum()),
                     unresolved=int((~(m.valid | m.filled)).sum()), shots=int(m.shots[-1])+1,
                     stance_zoom=bool(getattr(m, "stance_zoom", None) is not None and m.stance_zoom.any()),
                     camera=m.camera_motion is not None, scale_max_error=float(np.max(abs(expected-measured))),
                     depth_observations=int(np.count_nonzero(m.depth_confidence)),
                     reference=control, z_final_cm=float(z[-1]), z_p95_cm=float(np.percentile(abs(delta), 95)))
        if fixture == "plainzoom":
            # The featureless scene is ambiguous. Disabling stationary
            # stabilization must keep the same observations but allow travel.
            other = body_capture.analyze(path, model, base, stabilize=False)
            entry["without_stabilization"] = dict(
                same_observations=bool(np.array_equal(m.points, other.points)),
                camera=other.camera_motion is not None,
                z_final_cm=float(other.translation[-1, 2]*100),
                z_p95_cm=float(np.percentile(abs(other.translation[:, 2].astype(float))*100, 95)))
        if mask:
            ref, baseline = references[fixture]
            entry["occlusion"] = check_limbs(ref, m, pos-baseline, *mask)
        rows[path.stem] = entry
        print(path.stem, entry["valid"], entry["camera"], round(entry["z_p95_cm"], 3), flush=True)
    return dict(synthetic=True, width=W, height=H, fps=RATE, cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", type=Path, default=ROOT/"models/v4_0/shape/gnm_body.npz")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.report.exists():
        raise FileExistsError(args.report)
    cv.setNumThreads(2)
    model = GNM.from_custom_file(str(args.body))
    with TemporaryDirectory(dir=args.report.parent) as tmp:
        result = exercise(model, Path(tmp))
    with args.report.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()

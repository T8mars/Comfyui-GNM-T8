"""Exercise real video tracking under known screen-space camera movement.

Uses the bundled synthetic actor, a fixed random seed and a local MP4 encode.
This validates 2D shake/zoom compensation, not a physical dolly or a 3D
reconstruction of the background. All media stay in a new local directory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from desktop import body_camera, body_capture, body_stage
from gnmstudio import body
from gnmstudio._google.shape.gnm_numpy import GNM

CASES = ("static", "zoom", "pan_zoom", "roll_zoom", "retreat", "retreat_zoom", "pan")


def plate(w=960, h=960):
    canvas = np.full((h, w, 3), (153, 163, 173), np.uint8)
    rng = np.random.default_rng(4321)
    for _ in range(650):
        x, y = rng.integers(0, [w, h]).tolist()
        radius = int(rng.integers(4, 15))
        color = rng.integers(55, 195, size=3).tolist()
        if x < 130 or x > w-130 or y < 50 or y > h-50:
            cv.rectangle(canvas, (x-radius, y-radius), (x+radius, y+radius), color, -1)
    return canvas


def clip(dest, mode, n=72):
    w = h = 960
    bg = plate(w, h)
    capture = cv.VideoCapture(str(body_stage.MOVIE))
    expected, subject = [], []
    writer = cv.VideoWriter(str(dest), cv.VideoWriter_fourcc(*"mp4v"), 24, (w, h))
    try:
        if not capture.isOpened() or not writer.isOpened():
            raise RuntimeError("无法打开示例或创建 MP4")
        for i in range(n):
            ok, bgr = capture.read()
            if not ok:
                raise RuntimeError("示例视频不完整")
            x = i / (n-1)
            a = np.sin(x*np.pi)
            zoom, dx, dy, angle = 1., 0., 0., 0.
            if mode in ("zoom", "roll_zoom", "retreat_zoom"):
                zoom = 1. + .18*x
            if mode == "roll_zoom":
                angle = 16.*x
            if mode == "pan_zoom":
                zoom = 1. + .178*a
            if mode in ("pan", "pan_zoom"):
                dx = (26. if mode == "pan" else 13.) * np.sin(2.*np.pi*x)
                dy = -11.*a
            # The retreat and retreat_zoom subjects make the same movement.
            # In retreat_zoom the increasing focal length exactly hides it.
            relative = 1./(1.+.18*x) if mode.startswith("retreat") else 1.
            actor = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
            if relative != 1.:
                actor = cv.resize(actor, None, fx=relative, fy=relative, interpolation=cv.INTER_AREA)
            frame = bg.copy()
            j, k = (h-actor.shape[0])//2, (w-actor.shape[1])//2
            frame[j:j+actor.shape[0], k:k+actor.shape[1]] = actor
            transform = cv.getRotationMatrix2D((w/2, h/2), angle, zoom)
            transform[:, 2] += (dx, dy)
            image = cv.warpAffine(frame, transform, (w, h), borderMode=cv.BORDER_REPLICATE)
            writer.write(cv.cvtColor(image, cv.COLOR_RGB2BGR))
            expected.append((zoom, dx, dy, -np.deg2rad(angle)))
            subject.append(relative)
    finally:
        capture.release()
        writer.release()
    return np.asarray(expected), np.asarray(subject)


def measure(model, base, dest, mode, n=72):
    expected, subject = clip(dest, mode, n=n)
    # Same decoder, tracker, IK and timestamps with only camera correction disabled.
    with patch.object(body_camera.Camera, "finish", return_value=None):
        before = body_capture.analyze(dest, model, base)
    after = body_capture.analyze(dest, model, base)
    track = after.camera_motion
    estimate = np.zeros_like(expected)
    estimate[:, 0] = 1.
    if track is not None:
        estimate[:, :3] = track
        estimate[:, 3] = after.camera_roll
    diff = abs(estimate-expected)
    camera = dict(active=track is not None, scale_max=float(diff[:, 0].max()),
                  pan_max_px=float(diff[:, 1:3].max()), roll_max_deg=float(np.rad2deg(diff[:, 3]).max()))
    def stats(m):
        pos = m.translation * 100.
        return dict(z_abs_p95_cm=float(np.percentile(abs(pos[:, 2]), 95)), z_final_cm=float(pos[-1, 2]),
                    xy_range_cm=np.ptp(pos[:, :2], axis=0).tolist(), z_range_cm=float(np.ptp(pos[:, 2])),
                    valid=int(m.valid.sum()), locked=int(m.locked.sum()), shots=1+int(m.shots[-1]))
    row = dict(case=mode, frames=len(after), subject_scale_end=float(subject[-1]), camera=camera,
               preserved=bool(np.array_equal(after.points, before.points)), before=stats(before), after=stats(after))
    return row, after.translation[:, 2].copy()


def verify(rows):
    checks = {}
    for name, row in rows.items():
        camera, after = row["camera"], row["after"]
        checks[name] = (row["preserved"] and after["valid"] == row["frames"] and after["shots"] == 1 and
                        camera["active"] == (name not in ("static", "retreat")) and camera["scale_max"] < .008
                        and camera["pan_max_px"] < 2. and camera["roll_max_deg"] < .6)
        if name in ("zoom", "roll_zoom", "pan_zoom", "static", "pan"):
            checks[name] &= after["z_abs_p95_cm"] <= 4. and max(after["xy_range_cm"]) <= 6.
        if name.startswith("retreat"):
            checks[name] &= after["z_final_cm"] < -20.
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--body", type=Path, default=ROOT/"models/v4_0/shape/gnm_body.npz")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.report.parent.mkdir(exist_ok=True, parents=True)
    if args.report.exists():
        raise FileExistsError(args.report)
    model = GNM.from_custom_file(str(args.body))
    base = body.Pose.neutral(model)
    rows, movement = {}, {}
    with TemporaryDirectory(dir=args.report.parent) as tmp:
        for case in CASES:
            row, z = measure(model, base, Path(tmp)/f"{case}.mp4", case)
            rows[case], movement[case] = row, z
            print(case, row["camera"], round(row["after"]["z_final_cm"], 3), flush=True)
    reference, actual = movement["retreat"], movement["retreat_zoom"]
    delta = (reference-actual)*100
    consistency = dict(trajectory_p95_cm=float(np.percentile(abs(delta), 95)),
                       correlation=float(np.corrcoef(reference, actual)[0, 1])
                       if min(np.std(reference), np.std(actual)) > 1.e-6 else 0.)
    checks = verify(rows)
    checks["pair"] = consistency["trajectory_p95_cm"] < 12. and consistency["correlation"] > .94
    payload = dict(synthetic=True, fps=24, width=960, height=960, cases=rows, checks=checks, retreat=consistency)
    with args.report.open("x", encoding="utf8") as handle:
        json.dump(payload, handle, allow_nan=False, indent=2)
    if not all(checks.values()):
        raise RuntimeError(str(checks))
    print(consistency)


if __name__ == "__main__":
    main()

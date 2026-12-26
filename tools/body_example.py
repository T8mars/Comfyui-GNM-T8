"""Generate the bundled, fully synthetic Body motion exercise from the local GNM rig."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gnmstudio import body
from gnmstudio.body_motion import StageCache
from gnmstudio.takes import atomic


def _ease(x):
    t = np.clip(x, 0., 1.)
    return .5 - .5 * np.cos(np.pi * t)


def pose_at(model, time):
    """A four-second motion study, with both feet planted and a hand wave."""
    pose = body.Pose.neutral(model)
    angles = np.zeros((64, 3), "f")
    phase = time * np.pi / 2
    wave = _ease((time - .12) / .8) * _ease((3.85 - time) / .8)
    spread = _ease((time - 1.25) / .75) * _ease((3.15 - time) / .65)
    sweep = np.sin((time - 1.) * np.pi * 2.2)
    def orient(name, x, y, z):
        angles[model.joint_names.index(name)] = [x, y, z]
    orient("spine_1", .5 * np.sin(2 * phase), 4 * np.sin(phase), -2 * wave)
    orient("spine_2", 0, -5 * wave, -1.5 * wave)
    orient("neck", -2.5 * wave, 2 * wave, 3 * wave)
    orient("head", 1.5 * np.cos(2 * phase), 5 * np.sin(phase), 2 * wave)
    orient("right_arm", -3, 9, 30 - spread * 67)
    orient("right_elbow", -6, 12, 1 - 20 * spread)
    orient("right_hand", 0, 0, -4 - 12 * spread)
    orient("left_arm", -1., -8, -28 + wave * (69 + 4 * sweep))
    orient("left_elbow", -5 - 10 * wave, -5 + wave * 23, 1 + wave * (81 + 14 * sweep))
    orient("left_hand", -30 * wave, 28 * wave, 5 + wave * (-8 + 9 * sweep))
    orient("left_hand_thumb_1", 0., -4, 8)
    orient("left_hand_index_1", 0., -5, -5)
    orient("left_hand_pinky_1", 0., 5, 5)
    orient("right_leg", 0, -2, -3)
    orient("left_leg", 0, 2, 4)
    pose.degrees[:] = model.world_aligned_to_bone_aligned_rotations(angles)
    return pose


def _background(w, h):
    y, x = np.indices((h, w), dtype=np.float32)
    x = x / w - .5
    y = y / h
    glow = np.exp(-(x**2 + (y - .35)**2) / .22)
    tone = .70 + .25 * glow - .09 * y + .1 * np.tanh(9 * np.maximum(y - .84, 0))
    for center in (-.122, .12):
        tone -= .26 * np.exp(-((x - center)**2 * 76 + (y - .903)**2 * 6500))
    return np.rint(tone[..., None] * [208, 222, 236]).clip(0, 255).astype(np.uint8)


def generate(model, path, progress=None):
    path = Path(path)
    if path.suffix.lower() != ".mp4" or path.exists():
        raise ValueError("请选择尚不存在的 .mp4 文件")
    w, h, fps = 576, 768, 24
    tex = body.ColorAtlas.load(ROOT / "desktop/examples/Body-Atlas.png")
    stage = StageCache(model, body.Pose.neutral(model))
    background = _background(w, h)
    framing = np.array([0., .9, 0.]), (1.65, 2.14), np.zeros(3, "f")
    projections = []
    with atomic(path) as tmp, av.open(str(tmp), mode="w", format="mp4") as output:
        stream = output.add_stream("libx264", rate=fps)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = w, h, "yuv420p"
        codec.options = {"crf": "16", "preset": "medium"}
        codec.thread_count = 4
        for i in range(fps * 4):
            pose = pose_at(model, i / fps)
            image, xy = body.preview(model, pose, w, h, mode="material",
                                     texture=tex, cache=stage, framing=framing)
            projections.append(xy)
            clear = np.all(image == (13, 16, 21), axis=2)
            image[clear] = background[clear]
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = i
            for packet in stream.encode(frame):
                output.mux(packet)
            if progress:
                progress(i + 1, fps * 4)
        for packet in stream.encode():
            output.mux(packet)
    return np.asarray(projections)


if __name__ == "__main__":
    from gnmstudio._google.shape.gnm_numpy import GNM
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--body", type=Path, default=ROOT / "models/v4_0/shape/gnm_body.npz")
    parser.add_argument("--points", type=Path)
    options = parser.parse_args()
    rig = GNM.from_custom_file(str(options.body))
    projections = generate(rig, options.output, lambda i, n: print(i, "/", n, flush=True) if not i % 24 else None)
    if options.points:
        with options.points.open("xb") as f:
            np.save(f, projections, allow_pickle=False)

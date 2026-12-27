"""Offline GNM Body depth/occlusion checks using independent forward projection.

No recording, network or pose estimator is needed. The GNM skeleton defines
the synthetic person. Movement and camera are known exactly, then the solver
receives only a 33-point noisy observation sequence. Test fixtures are
numerical, never images of a real person.
"""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gnmstudio._files import file_digest
from gnmstudio import body, body_ik
from gnmstudio._google.shape.gnm_numpy import GNM


OBS = np.array([11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28])
SIDES = ("left_", "right_")


def main_joints(model):
    return np.array([model.joint_names.index(side + bone)
                     for bone in ("arm", "elbow", "hand", "leg", "knee", "foot")
                     for side in SIDES])


def forward_case(model, base, *, mode="depth", noise=True, occlusion=False, seed=541,
                 focal=1200., count=180, fps=30., vfr=False):
    """Known moving rig under a perspective camera, in metres and source pixels."""
    rng = np.random.default_rng(seed)
    times = np.arange(count) / fps
    if vfr:
        times = np.r_[0., np.cumsum(rng.uniform(.65, 1.35, count-1) / fps)]
    phase = 2*np.pi*times/times[-1]
    local = np.zeros((count, 64, 3))
    index = model.joint_names.index
    if mode not in ("stand", "zoom"):
        local[:, index("hips"), 1] = (110 if mode == "spin" else 14)*np.sin(phase)
        local[:, index("hips"), 2] = 1.2*np.sin(2*phase)
        local[:, index("spine_2"), 1] = -6*np.sin(.75*phase)
        local[:, index("spine_1"), 0] = 4*np.sin(phase)
        for i, side in enumerate(SIDES):
            sign = 1-2*i
            q = (5 if mode == "fast" else 2)*phase+i*np.pi
            local[:, index(side+"arm"), 2] = sign*(-28+22*np.sin(q))
            local[:, index(side+"arm"), 1] = sign*(-4+37*np.sin(q))
            local[:, index(side+"elbow"), 1] = sign*(-19+43*np.cos(.9*q))
            local[:, index(side+"leg"), 0] = -8+16*np.sin(q)
            local[:, index(side+"knee"), 0] = 10-8*np.cos(q)
            local[:, index(side+"foot"), 0] = -3+5*np.sin(q)

    travel = .575*np.sin(phase)+.13*np.sin(2*phase)
    root = np.zeros((count, 3))
    if mode == "depth":
        root[:, 2] = travel
    if mode not in ("stand", "zoom"):
        root[:, 0] = .16*np.sin(phase*2.)
    identity = body.identity_coefficients(model, base)
    bind = model.joint_positions_bind_pose(identity).astype(float)
    angles = np.deg2rad(model.world_aligned_to_bone_aligned_rotations(local))
    frames = np.stack([model.joint_transforms_world(bind, angle, pos)
                       for angle, pos in zip(angles, root, strict=True)])
    truth = frames[:, :, :3, 3].astype(float)
    xyz = np.zeros((count, 33, 3))
    xyz[:, OBS] = truth[:, main_joints(model)]
    head = index("head")
    turn = frames[:, head, :3, :3]
    xyz[:, 0] = truth[:, head] + turn @ [.0, .06, .118]
    for i, side in enumerate(SIDES):
        xyz[:, 7+i] = truth[:, head] + turn @ [(1-2*i)*.072, .065, .0]
        xyz[:, 9+i] = truth[:, head] + turn @ [(1-2*i)*.025, .03, .09]
        xyz[:, 1+3*i:4+3*i] = truth[:, [head+1+i]]
        for j, finger in enumerate(("pinky", "index", "thumb")):
            xyz[:, 17+2*j+i] = truth[:, index(side+"hand_"+finger+"_2")]
        ankle = index(side+"foot")
        xyz[:, 29+i] = truth[:, ankle] + frames[:, ankle, :3, :3] @ [.0, -.06, -.035]
        xyz[:, 31+i] = truth[:, index(side+"toe_base")]

    camera = xyz * [1., -1., -1.] + [0., .95, 3.45]
    world = camera - camera[:, 23:25].mean(axis=1, keepdims=True)
    fx = focal if mode != "zoom" else (focal*3.45/(3.45-travel))[:, None, None]
    pixels = fx * camera[:, :, :2] / camera[:, :, 2:] + [450., 650.]
    visibility = np.full((count, 33), .985)
    confidence = np.full(count, .995)
    lost = np.zeros((count, 33), bool)
    if noise:
        pixels += rng.normal(0., 1.8, pixels.shape)
        world += rng.normal(0., [.005, .005, .016], world.shape)
        world *= 1.+rng.normal(0., .012, (count, 1, 1))
    if occlusion == "torso":
        for a, b, joints in ((40, 46, [23]), (54, 59, [24]), (66, 72, [11, 12]),
                             (80, 85, [23, 24]), (110, 115, [11, 12, 23, 24])):
            lost[a:b, joints] = True
        weak = np.random.default_rng(seed)
        visibility[lost] = .4
        world[lost] = weak.normal(.15, .25, (lost.sum(), 3))
        pixels[lost] = weak.uniform(10., 870., (lost.sum(), 2))
    elif occlusion == "flips":
        for start, joint in ((16, 13), (37, 15), (48, 26), (83, 14), (112, 16), (147, 25)):
            for pos in range(start, min(count, start+1+int(joint % 2 == 0))):
                world[pos, joint, 2] = 2*world[pos, joint-2, 2] - world[pos, joint, 2]
                if joint in (13, 14, 25, 26):
                    world[pos, joint+2, 2] += 2*(world[pos, joint, 2]-world[pos, joint-2, 2])
    elif occlusion:
        if occlusion != "full":
            for a, b, joints in ((24, 29, [13]), (44, 50, [15]), (74, 78, [25, 27]),
                                  (100, 105, [14, 16]), (132, 139, [26])):
                lost[a:b, joints] = True
        if occlusion == "arm":
            lost[75:115, [13, 15, 17, 19, 21]] = True
            lost[:10, [13, 15]] = True
            lost[-14:, [14, 16]] = True
        else:
            for a, b in ((12, 17), (58, 60), (119, 126)):
                confidence[a:b] = 0.
                lost[a:b] = True
        if occlusion == "full":
            confidence[141:166] = 0.
            lost[141:166] = True
        visibility[lost] = .03
        world[lost] = rng.normal(0., .44, (lost.sum(), 3))
        pixels[lost] = rng.normal([450., 650.], [100., 200.], (lost.sum(), 2))
        visibility[confidence == 0.] = 0.
        world[confidence == 0.] = 0.
        pixels[confidence == 0.] = 0.
    inputs = dict(world=world.astype("f"), confidence=confidence.astype("f"),
                  points=np.concatenate((pixels, visibility[..., None]), axis=-1).astype("f"),
                  shots=np.zeros(count, "i"), times=times, width=900, height=1300,
                  fps=fps, last_duration=1./fps)
    return inputs, truth, root, lost


def stats(values):
    return dict(zip(("median", "p95", "max"), np.percentile(values, [50, 95, 100]).tolist()))


def measure(model, base, take, truth, root, lost):
    ids = main_joints(model)
    bind = model.joint_positions_bind_pose(body.identity_coefficients(model, base)).astype(float)
    rig = np.stack([model.joint_transforms_world(bind, np.deg2rad(angle), pos)[:, :3, 3]
                    for angle, pos in zip(take.degrees, take.translation, strict=True)])
    world = rig-truth
    relative = world[:, ids]-world[:, :1]
    steps = np.diff(world[:, ids], axis=0)

    x, y = ids[[2, 3, 4, 5, 8, 9, 10, 11]], ids[[0, 1, 2, 3, 6, 7, 8, 9]]
    predicted = rig[:, x, 2] - rig[:, y, 2]
    reference = truth[:, x, 2] - truth[:, y, 2]
    significant = abs(reference) > .04
    result = dict(root_z_m=stats(abs(take.translation[:, 2]-root[:, 2])),
                  root_z_span_m=float(np.ptp(take.translation[:, 2])),
                  joint_m=stats(np.linalg.norm(world[:, ids], axis=-1)),
                  relative_m=stats(np.linalg.norm(relative, axis=-1)),
                  limb_z_m=stats(abs(world[:, x, 2]-world[:, :1, 2])),
                  sign_total=int(significant.sum()),
                  sign_correct=int(((predicted*reference > 0) & significant).sum()),
                  delta_m=stats(np.linalg.norm(steps, axis=-1)))
    hidden = lost[:, OBS]
    if hidden.any():
        returning = hidden[:-1] & ~hidden[1:]
        result["missing_m"] = stats(np.linalg.norm(relative[hidden], axis=-1))
        if returning.any():
            result["recovery_delta_m"] = stats(np.linalg.norm(steps[returning], axis=-1))
    return result


def video_checks(model, base, legacy):
    """In-memory occluders on the synthetic Studio example, with the actual CPU tracker."""
    from desktop.body_capture import Tracker
    from desktop.body_stage import MOVIE
    from desktop.workflow import Media
    from tools.body_example import pose_at

    results = {}
    bind = model.joint_positions_bind_pose(body.identity_coefficients(model, base)).astype(float)
    media = Media([MOVIE])
    try:
        truth = np.stack([model.joint_transforms_world(bind, np.deg2rad(pose_at(model, i/24.).degrees),
                                                       np.zeros(3, "f"))[:, :3, 3] for i in range(96)])
        for variant in ("original", "legs", "arm", "blank"):
            n = 96 if variant == "original" else 40
            xyz = np.zeros((n, 33, 3), "f")
            points = np.zeros_like(xyz)
            visible = np.ones((n, 33), bool)
            score = np.zeros(n, "f")
            shots = np.zeros(n, "i")
            lost = np.zeros((n, 33), bool)
            tracker = Tracker()
            for i in range(n):
                frame = media[i].copy()
                h, w = frame.shape[:2]
                if 12 <= i < 22:
                    if variant == "legs":
                        frame[round(.61*h):] = frame[-1, 0]
                        lost[i, 25:29] = True
                    elif variant == "arm":
                        frame[round(.09*h):round(.52*h), round(.62*w):] = frame[0, 0]
                        lost[i, [13, 15]] = True
                    elif variant == "blank":
                        frame[:] = frame[0, 0]
                        lost[i] = True
                detection, cut = tracker(frame)
                if i:
                    shots[i] = shots[i-1]+int(cut)
                if detection:
                    xyz[i] = detection.world
                    points[i, :, :2] = detection.points
                    points[i, :, 2] = detection.confidence
                    score[i] = detection.score if legacy else detection.quality
                    if not legacy:
                        visible[i] = detection.support
            times = np.asarray(media.timing.segment(0, n))
            kwargs = {} if legacy else dict(support=visible)
            take = body_ik.solve(model, base, xyz, points, score, shots, times, width=w, height=h,
                                 fps=media.fps, last_duration=media.timing.seconds(n)-times[-1], **kwargs)
            direct = points[:, :, 2] >= .35 if legacy else take.joint_source == 0
            row = measure(model, base, take, truth[:n], np.zeros((n, 3)), lost)
            row.update(valid=int(take.valid.sum()), filled=int(take.filled.sum()),
                       locked=int(take.locked.sum()), frames=n)
            if variant != "original":
                row.update(valid_masked=int(take.valid[12:22].sum()), targeted=int(lost.sum()),
                           targeted_direct=int((direct & lost).sum()))
            results[variant] = row
    finally:
        media.close()
    practice = MOVIE.with_name("Body-Occlusion.mp4")
    if practice.is_file():
        from desktop.body_capture import analyze
        take = analyze(practice, model, base)
        if len(take) != 96:
            raise ValueError("内置遮挡练习应为 96 帧")
        direct = take.points[:, :, 2] >= .35 if legacy else take.joint_source == 0
        # Exercise the compressed two-hole clip in order. The second arm
        # blackout occurs in a different pose than the in-memory one above.
        for tag, first, last, joints in (("encoded_legs", 12, 22, [25, 26, 27, 28]),
                                         ("encoded_arm", 48, 58, [13, 15])):
            lost = np.zeros((len(take), 33), bool)
            lost[first:last, joints] = True
            row = measure(model, base, take, truth, np.zeros((len(take), 3)), lost)
            row.update(frames=len(take), valid=int(take.valid.sum()),
                       valid_masked=int(take.valid[first:last].sum()),
                       targeted=int(lost.sum()), targeted_direct=int((direct & lost).sum()),
                       mean_reported_visibility=float(take.points[:, :, 2][lost].mean()),
                       first_frame_direct=int(direct[last, joints].sum()))
            results[tag] = row
    return results


def sweep_checks(model, base, legacy):
    """Additional seeds and focal lengths are kept separate from the primary cases."""
    rows = []
    for focal in (800., 1000., 1200., 1600.):
        for seed in (19, 211, 604, 997, 1549):
            d, _, root, _ = forward_case(model, base, focal=focal, seed=seed, vfr=True)
            row = dict(focal_px=focal, seed=seed)
            for mode in (("legacy",) if legacy else ("auto", "uncalibrated", "long_edge")):
                options = dict(focal_px={"auto": focal, "long_edge": 1300.}.get(mode)) if not legacy else {}
                take = body_ik.solve(model, base, **d, stabilize=False, **options)
                row[mode] = stats(abs(take.translation[:, 2]-root[:, 2]))
                if mode == "uncalibrated":
                    row["estimated_px"] = float(take.focal_estimate[0]) if take.focal_estimate is not None else 0.
            rows.append(row)
    return rows


def run(model, *, legacy=False, example=False, sweep=False):
    if legacy == ("depth_mode" in inspect.signature(body_ik.solve).parameters):
        raise ValueError("只有在 1.3.0 源码环境中复跑基准时才应使用 --legacy")
    base = body.Pose.neutral(model)
    results = {}
    for label, kwargs in (("clean", dict(noise=False)), ("noise", {}),
                          ("vfr", dict(occlusion=True, vfr=True, seed=887)),
                          ("hidden", dict(mode="wave", occlusion=True)),
                          ("torso", dict(occlusion="torso", vfr=True, seed=302)),
                          ("long_arm", dict(mode="wave", occlusion="arm")),
                          ("long_full", dict(mode="wave", occlusion="full")),
                          ("flips", dict(mode="wave", occlusion="flips")),
                          ("fast", dict(mode="fast")), ("turn", dict(mode="spin")),
                          ("zoom_ambiguous", dict(mode="zoom"))):
        d, truth, root, lost = forward_case(model, base, **kwargs)
        for mode in (("legacy",) if legacy else ("auto", "fixed", "uncalibrated")):
            options = {} if mode in ("legacy", "uncalibrated") else dict(focal_px=1200., depth_mode=mode)
            take = body_ik.solve(model, base, **d, stabilize=False, **options)
            results[label+"_"+mode] = measure(model, base, take, truth, root, lost)
            if mode == "uncalibrated":
                f = take.focal_estimate
                results[label+"_"+mode]["estimated_px"] = float(f[0]) if f is not None else 0.
    report = dict(legacy=legacy, frames_per_case=180, seed=541, vfr_seed=887, torso_seed=302, focal_px=1200.,
                  numpy=np.__version__, numerical=results)
    if example:
        report["video"] = video_checks(model, base, legacy)
    if sweep:
        report["root_z_sweep_m"] = sweep_checks(model, base, legacy)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="离线合成全身真值，测量深度与遮挡误差。所有距离单位为米。")
    parser.add_argument("--model", type=Path, default=ROOT / "models/v4_0/shape/gnm_body.npz")
    parser.add_argument("--out", type=Path, help="可选的新 JSON 文件，不覆盖已有文件")
    parser.add_argument("--legacy", action="store_true", help="把本脚本复制进 1.3.0 源码的 tools 目录后对照旧解算")
    parser.add_argument("--example", action="store_true", help="再用内置示例和本地跟踪器做视频遮挡回归")
    parser.add_argument("--sweep", action="store_true", help="另测四种焦距和五组噪声的变帧率片段")
    args = parser.parse_args()
    report = run(GNM.from_custom_file(str(args.model)), legacy=args.legacy, example=args.example, sweep=args.sweep)
    with args.model.open("rb") as f:
        report["model_sha256"] = file_digest(f, "sha256").hexdigest()
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.out is None:
        print(payload)
    else:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(payload+"\n")

"""Independent analytical pinhole fixtures for GNM Body's optional focal fit.

This check uses only arrays, rotations and a camera. It does not call the GNM
forward rig, pose tracker, renderer or network. All clips are generated locally.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gnmstudio.body_recovery import estimate_focal


def fixture(focal, seed, variant="noise", count=219):
    """Independent articulated rods with changing yaw, step length and apparent size."""
    rng = np.random.default_rng(seed)
    center = np.array([540., 750.])
    t = np.r_[.025, .025+np.cumsum(rng.uniform(.72, 1.31, count-1)/29.)]
    phase = t/t[-1]*2*np.pi
    xyz = np.zeros((count, 33, 3))
    for i, sign in enumerate((1, -1)):
        xyz[:, 23+i] = [sign*.107, 0., 0.]
        xyz[:, 11+i] = [sign*.185, -.49, 0.]
        xyz[:, 11+i, 2] = .03*np.sin(1.33*phase) + sign*.082*np.sin(3.*phase)
        for j, (a, period, length) in enumerate(((11, 1.6, .265), (13, 2.1, .235),
                                                  (23, 1.3, .405), (25, 1.77, .39))):
            q = period*phase+.85*i+.76*j
            side = (.52 if j < 2 else .09)*sign*np.cos(q*.68)
            lift = (.93 if j < 2 else .49)*sign*np.sin(q)
            segment = Rotation.from_euler("xz", np.c_[lift, side]).apply([0., length, 0.])
            xyz[:, a+2+i] = xyz[:, a+i]+segment
    turn = Rotation.from_euler("yx", np.c_[.64*np.sin(.71*phase), .16*np.cos(.7*phase)])
    xyz = np.einsum("nij,nkj->nki", turn.as_matrix(), xyz)
    if variant == "static_pose":
        xyz[:] = xyz[0]
    if variant == "planar":
        xyz[:, :, 2] = 0.
    scale = np.full(count, float(focal))
    if variant == "zoom":
        scale *= np.linspace(.68, 1.32, count)
    if variant == "lens_cut":
        scale[count//2:] *= 1.35
    travel = np.c_[.19*np.sin(1.43*phase), .13+.12*np.sin(2.1*phase),
                   3.65-.45*np.cos(.87*phase)+.15*np.cos(2.6*phase)]
    camera = xyz+travel[:, None, :]
    pixels = scale[:, None, None]*camera[:, :, :2]/camera[:, :, 2:]+center
    noise = 0. if variant == "clean" else 1.
    pixels += rng.normal(0., 1.6*noise, pixels.shape)
    xyz += rng.normal(0., np.array([.004, .006, .014])*noise, xyz.shape)
    xyz *= 1.+rng.normal(0., .018, (count, 1, 1))
    if variant == "z_bias":
        xyz[:, :, 2] *= .68
    if variant == "axis_bias":
        xyz[:, :, 0] *= 1.23
    if variant == "z_drift":
        xyz[:, :, 2] *= np.linspace(.6, 1.35, count)[:, None]
    if variant == "principal_offset":
        pixels += [140., 120.]
    if variant == "bad_arm":
        xyz[:, [11, 13, 15]] += rng.normal(0., .065, (count, 3, 3))
    if variant == "severe_noise":
        xyz += rng.normal(0., .04, xyz.shape)
    visible = np.full((count, 33), .98)
    if variant in ("long_loss", "partial"):
        duration = .7 if variant == "long_loss" else .16
        visible[:int(duration*count), 13] = .1
    points = np.dstack((pixels, visible)).astype("f")
    source = np.where(visible >= .35, 0, 3).astype("u1")
    return np.arange(count), t, points, xyz.astype("f"), source, center


def run():
    results = {}
    for variant in ("clean", "noise", "partial", "long_loss", "static_pose", "planar", "zoom",
                    "lens_cut", "z_drift", "bad_arm", "severe_noise", "principal_offset",
                    "axis_bias", "z_bias", "short"):
        rows = []
        for seed in (742, 913, 1667, 42):
            for focal in (736., 961., 1355., 1811.):
                args = fixture(focal, seed, variant, 30 if variant == "short" else 219)
                estimate = estimate_focal(*args)
                rows.append(dict(seed=seed, focal_px=focal, estimate_px=estimate))
        errors = [abs(v["estimate_px"]/v["focal_px"]-1.) for v in rows if v["estimate_px"] > 0.]
        results[variant] = dict(clips=len(rows), accepted=len(errors), measurements=rows,
                                p95_relative_error=float(np.quantile(errors, .95)) if errors else None)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="独立解析骨架的焦距估计和回退测试")
    parser.add_argument("--out", type=Path, help="可选的新 JSON 文件，不覆盖已有文件")
    args = parser.parse_args()
    payload = json.dumps(run(), indent=2, allow_nan=False)
    if args.out is None:
        print(payload)
    else:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(payload+"\n")

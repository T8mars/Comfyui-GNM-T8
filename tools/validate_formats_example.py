"""Build the Body example pose and a procedural sports suit for the v4 atlas."""
from pathlib import Path
import argparse
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gnmstudio import body, render
from gnmstudio._google.shape.gnm_numpy import GNM


def wave(model):
    pose = body.Pose.neutral(model)
    world = np.zeros_like(pose.degrees)
    for name, degrees in {
        "spine_2": (0, -6, 0),
        "neck": (0, 3, 5),
        "head": (0, 6, 2),
        "left_arm": (0, -8, 41),
        "left_elbow": (-15, 18, 82),
        "left_hand": (-31, 31, -3),
        "left_hand_thumb_1": (0, -4, 8),
        "left_hand_index_1": (0, -5, -5),
        "left_hand_pinky_1": (0, 5, 5),
        "right_arm": (-3, 9, 30),
        "right_elbow": (-6, 12, 1),
        "right_hand": (0, 0, -4),
        "left_leg": (0, 2, 4),
        "right_leg": (0, -2, -3),
    }.items():
        world[model.joint_names.index(name)] = degrees
    pose.degrees[:] = model.world_aligned_to_bone_aligned_rotations(world).round(1)
    return pose


def suit(points):
    """Color the rest surface in object space so UV borders share the same pattern."""
    x, h, z = points.T
    a = np.abs(x)
    ink = (16, 29, 56)
    blue = (40, 73, 111)
    frost = (219, 238, 249)
    teal = (29, 202, 182)
    orange = (255, 140, 79)
    out = np.full((len(x), 3), ink, 'uint8')
    # Trousers, shin guards and high trainers.
    out[(a > .106) & (h < .88)] = blue
    out[(a > .135) & (a < .147) & (h < .875) & (h > .569)] = teal
    out[(a > .128) & (a < .154) & (h < .805) & (h > .795)] = orange
    out[(h > .388) & (h < .504) & (z > .007)] = ink
    out[(h > .441) & (h < .465) & (z > .03)] = teal
    out[(h < .367) & (z > -.019)] = blue
    out[(h < .226)] = ink
    out[h < .164] = frost
    out[(h < .153) & (h > .127)] = teal
    out[(h < .03) | ((z > .14) & (h < .16))] = blue
    out[h < .018] = orange
    # Jacket with chevrons, collar and arm bands.
    torso = (h > .977) & (h < 1.41) & (a < .171)
    out[torso] = blue
    out[torso & (h > 1.115 + .55*a)] = teal
    out[torso & (h > 1.176 + .55*a)] = frost
    out[torso & (h > 1.201 + .55*a)] = ink
    out[torso & (h > 1.27 + .55*a)] = teal
    out[torso & (a < .005)] = ink
    out[torso & (h > 1.378)] = frost
    out[torso & (h > 1.336 + .58*a)] = frost
    out[(h > 1.356 + .58*a)] = ink
    out[(h > 1.367 + .58*a)] = blue
    out[(x > .061) & (x < .091) & (h > 1.318) & (h < 1.347) & (z > 0)] = orange
    out[(x > .071) & (x < .081) & (h > 1.324) & (h < 1.341) & (z > 0)] = frost
    arm = ((a >= .171) & (h > .962)) | (a > .42)
    length = (a - h + 1.2)*.707
    out[arm & (length < .211)] = blue
    out[arm & (length < .085)] = teal
    out[arm & (length < .054)] = frost
    out[arm & (length > .285)] = teal
    out[arm & (length > .386)] = blue
    out[arm & (length > .429)] = orange
    out[arm & (length > .464)] = ink
    out[arm & (length > .519)] = frost
    out[arm & (length > .629)] = teal
    # White helmet, dark panoramic visor and a pair of lights.
    out[h > 1.482] = frost
    out[(h > 1.554) & (h < 1.654)] = ink
    out[(h > 1.56) & (h < 1.649) & (z > .024)] = blue
    out[(h > 1.56) & (h < 1.649) & (z > .025) & (a < .062)] = ink
    out[(h > 1.555) & (h < 1.651) & (a > .074)] = orange
    out[(h > 1.594) & (h < 1.612) & (a > .016) & (a < .047) & (z > .03)] = teal
    out[(h > 1.662) & (a < .009)] = teal
    return out


def atlas(model, side=1024):
    rgb = np.empty((side*2, side*4, 3), 'uint8')
    rgb[:] = (16, 29, 56)
    rgb[:side, side:] = (29, 202, 182)
    rgb[side:, :side] = (29, 202, 182)
    skin = model.triangle_udim_tiles == 1001
    uv = body.atlas_uv(model)[skin].reshape(-1, 2)
    positions = model.template_vertex_positions[model.triangles[skin].ravel()]
    points = np.column_stack((uv[:, 0]*4, (1-uv[:, 1])*2, np.ones(len(uv))/side))
    faces = np.arange(len(uv), dtype='int32').reshape(-1, 3)
    kept, boxes, basis = render._setup(points, faces, np.eye(3), side, side)
    _, owner = render._raster(boxes, basis, side, side, 'numpy')
    pixels = np.flatnonzero(owner >= 0)
    ids = owner[pixels]
    weights = render._barycentric(basis, ids, pixels % side, pixels // side)
    xyz = sum(positions[kept[ids, i]] * w[:, None] for i, w in enumerate(weights))
    patch = np.empty((side*side, 3), 'uint8')
    patch[pixels] = suit(xyz)
    # Fill every gutter from a covered texel to prevent dark fringes on seams.
    nearest = distance_transform_edt(owner.reshape(side, side) < 0, return_indices=True,
                                     return_distances=False)
    rgb[:side, :side] = patch.reshape(side, side, 3)[tuple(nearest)]
    return Image.fromarray(rgb)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / 'models/v4_0/shape/gnm_body.npz')
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    m = GNM.from_custom_file(str(args.model))
    p = wave(m)
    p.save(args.out / 'Body-Pose.json')
    tex = args.out / 'Body-Atlas.png'
    atlas(m).save(tex, optimize=True)
    rgb, _ = body.preview(m, p, 800, 1000, mode='material', texture=body.ColorAtlas.load(tex))
    Image.fromarray(rgb).save(args.out / 'preview.png')


if __name__ == "__main__":
    main()

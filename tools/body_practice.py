"""Make the two offline Body exercises from Studio's existing synthetic wave."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import av
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from desktop.body_stage import MOVIE


def background(side):
    y, x = np.mgrid[0:side, 0:side]
    r = np.hypot(x-side/2., y-side/2.)
    value = np.clip(172. - 36*(r/(side*.63))**2, 125., 182.)[..., None]
    bg = np.uint8(value + np.array([-12., -1., 11.]))
    for p in range(0, side+1, 60):
        cv.line(bg, (0, p), (side, p), (124, 136, 148), 1)
        cv.line(bg, (p, 0), (p, side), (130, 142, 154), 1)
    for x in (52, 128, 825, 899):
        cv.line(bg, (x, 0), (x, side), (78, 96, 112), 4)
        cv.line(bg, (x+3, 0), (x+3, side), (191, 202, 208), 2)
        for k, y in enumerate(range(6+(x*17)%23, side, 47)):
            d = 8 if k % 3 else 14
            cv.rectangle(bg, (x-4, y-4), (x+d, y+4), (38, 61, 77), -1)
            cv.rectangle(bg, (x-4, y-3), (x+d-2, y+2), (157, 229, 213), -1)
    for y in (62, 891):
        cv.line(bg, (15,y), (side-15,y), (97, 112, 125), 4)
        for k, x in enumerate(range(30, side-20, 52)):
            s = 7 if k%2 else 4
            cv.rectangle(bg, (x-s,y-s), (x+s,y+s), (189, 216, 220), -1)
    return bg


def encode(target, zoom):
    if target.exists():
        raise FileExistsError(target)
    w, h = (960, 960) if zoom else (576, 768)
    bg = background(960) if zoom else None
    n = 72 if zoom else 96
    with av.open(str(MOVIE)) as src, av.open(str(target), "w") as dst:
        out = dst.add_stream("libx264", rate=24)
        encoder = getattr(out, "cctx", out)
        encoder.width, encoder.height, encoder.pix_fmt = w, h, "yuv420p"
        encoder.options = {"crf": "16", "threads": "2", "preset": "medium"}
        for i, input_frame in enumerate(src.decode(video=0)):
            if i == n:
                break
            image = input_frame.to_ndarray(format="rgb24")
            if image.shape != (768, 576, 3):
                raise ValueError("Unexpected bundled sample size")
            if zoom:
                # Inverse subject and camera scales. The subject remains nearly
                # the same size in the image, while the background expands.
                scale = 1.+.18*i/(n-1.)
                transform = cv.getRotationMatrix2D((w/2., h/2.), 0., scale)
                room = cv.warpAffine(bg, transform, (w, h), borderMode=cv.BORDER_REPLICATE)
                room[96:864, 192:768] = image
                image = room
            elif 12 <= i < 22:
                image[round(.61*h):] = image[-1, 0]
            elif 48 <= i < 58:
                image[round(.09*h):round(.52*h), round(.62*w):] = image[0, 0]
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = i
            for packet in out.encode(frame):
                dst.mux(packet)
        for packet in out.encode():
            dst.mux(packet)
    with av.open(str(target)) as result:
        if sum(1 for _ in result.decode(video=0)) != n:
            raise ValueError("Incomplete example")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    options.output.mkdir(exist_ok=False, parents=True)
    encode(options.output/"Body-Zoom.mp4", True)
    encode(options.output/"Body-Occlusion.mp4", False)

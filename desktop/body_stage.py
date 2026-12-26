"""Render the two synchronized panes of the Body motion inspector off the Tk thread."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from desktop import workflow
from gnmstudio import body
from gnmstudio.body_motion import StageCache


EXAMPLES = Path(__file__).resolve().parent / "examples"
MOVIE = EXAMPLES / "Body-Motion.mp4"
_EDGES = (
    (7, 3), (3, 2), (2, 1), (1, 0), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 23), (12, 24), (23, 24), (11, 13), (13, 15), (12, 14), (14, 16),
    (15, 17), (15, 19), (15, 21), (17, 19), (16, 18), (16, 20), (16, 22), (18, 20),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31), (24, 26), (26, 28),
    (28, 30), (30, 32), (28, 32),
)


def _points(image, observations, scale, offset):
    points = np.rint(observations[:, :2] * scale + offset).astype(int)
    confidence = observations[:, 2]
    size = max(1, round(min(image.shape[:2]) / 280))
    for a, b in _EDGES:
        if min(confidence[a], confidence[b]) < .3:
            continue
        p, q = tuple(points[a]), tuple(points[b])
        color = (251, 114, 153) if a % 2 else (134, 177, 255)
        cv2.line(image, p, q, (20, 35, 45), size + 2, cv2.LINE_AA)
        cv2.line(image, p, q, color, size, cv2.LINE_AA)
    for p, weight in zip(points, confidence):
        if weight >= .3:
            cv2.circle(image, tuple(p), size + 1, (241, 248, 255) if weight >= .7 else (255, 185, 99),
                       -1, cv2.LINE_AA)


def stamp(path):
    return workflow.file_signature(Path(path))


class Stage:
    """One worker owns the decoder, bind pose and most recent 3D geometry."""

    def __init__(self, model, pose, texture, motion=None, source=None):
        self.model = model
        self.pose = pose
        self.texture = texture or body.ColorAtlas.load(EXAMPLES / "Body-Atlas.png")
        self.motion = motion
        self.source = source
        self.media = None
        self.offline = False
        self.cache = StageCache(model, motion.pose(0) if motion else pose)
        self.view = self.cache.stage(motion) if motion else None

    def close(self):
        if self.media is not None:
            self.media.close()
            self.media = None

    def _open_source(self, path, progress=None):
        from gnmstudio.repair import video_sample_hash

        m = self.motion
        if m.source_hint and video_sample_hash(path) != m.source_hint:
            raise ValueError("原片标识不同，请选择当时分析的原文件")
        media = workflow.Media([path], progress=progress)
        try:
            media.low_memory(True)
            if (not media.video or media.size != (m.width, m.height) or len(media) < m.offset + len(m)
                    or m.source_hint and media.video_hash != m.source_hint):
                raise ValueError("原片尺寸、帧数或标识不符")
            identity = getattr(m, "meta", {}).get("source_content_sha256")
            if identity and media.video_content_hash != identity:
                raise ValueError("原片完整内容与分析时不同，请选择原始视频")
            times = media.timing.segment(m.offset, m.offset + len(m))
            if not np.array_equal(times, m.times):
                raise ValueError("原片帧时间不符")
        except BaseException:
            media.close()
            raise
        self.media = media

    def relink(self, path, progress=None):
        """Only swap the displayed session after verifying the chosen local movie."""
        if not self.motion or not self.motion.source_hint:
            raise ValueError("此动作未记录原片标识，无法重新关联")
        if progress:
            progress(0, 1, "正在检查原片标识")
        signature = stamp(path)
        stage = Stage(self.model, self.pose, self.texture, self.motion, (path, signature))
        try:
            stage._open_source(path, progress)
            if stamp(path) != signature:
                raise ValueError("验证期间原片发生变化")
            if progress:
                progress(1, 1, "已关联原片")
            return stage
        except BaseException:
            stage.close()
            raise

    def original(self, index):
        if self.source is None or self.offline:
            return None
        path, signature = self.source
        try:
            if stamp(path) != signature:
                raise ValueError("原片已变化")
            if self.media is None:
                self._open_source(path)
            return self.media[self.motion.offset + index]
        except Exception:
            # Raw footage is optional after capture. Never show the wrong
            # frame or abort an otherwise usable take if the file moved.
            self.close()
            self.offline = True
            return None

    def observations(self, index, w, h, overlay):
        motion = self.motion
        rgb = self.original(index)
        img = np.empty((h, w, 3), dtype=np.uint8)
        img[:] = (13, 16, 21)
        scale = min(w / motion.width, h / motion.height)
        x, y = max(1, round(motion.width * scale)), max(1, round(motion.height * scale))
        left, top = (w - x) // 2, (h - y) // 2
        if rgb is not None:
            method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
            img[top:top + y, left:left + x] = cv2.resize(rgb, (x, y), interpolation=method)
        else:
            img[top:top + y, left:left + x] = (24, 31, 40)
        if (overlay or rgb is None) and motion.valid[index]:
            observations = motion.points[index]
            if motion.joint_source is not None:
                observations = observations.copy()
                observations[motion.joint_source[index] != 0, 2] = 0.
            _points(img, observations, scale, np.array([left, top]))
        caption = ("原片" if rgb is not None else
                   "原片不可用  ·  仅显示观测点" if self.offline else "动作文件  ·  观测点")
        return img, caption

    def render(self, index, width, height, yaw, pitch, zoom, mode, split, overlay, skeleton):
        # Keep the preview bounded on HiDPI desktops. Final GLB resolution
        # and the texture atlas are independent of the display resolution.
        ratio = min(1., 1480 / width, 1000 / height)
        w, h = max(round(width * ratio), 100), max(round(height * ratio), 100)
        left = round(.44 * w) if split and self.motion else 0
        if self.motion:
            pose = self.motion.pose(index)
            framing = (*self.view, self.motion.translation[index])
        else:
            pose, framing = self.pose, None
        image, _ = body.preview(self.model, pose, w - left, h, yaw=yaw, pitch=pitch,
                                zoom=zoom, mode=mode, selected=0 if skeleton else -1,
                                texture=self.texture, cache=self.cache, framing=framing)
        caption = ""
        if left:
            pixels, caption = self.observations(index, left, h, overlay)
            image = np.concatenate([pixels, image], axis=1)
            image[:, left - 1:left + 1] = [251, 114, 153]
        if (w, h) != (width, height):
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
        return image, round(left * width / w), caption

"""Independent GNM nodes. No opaque state is stored on a ComfyUI node."""

from __future__ import annotations

import json
import math
import threading
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from numbers import Integral, Real

from . import __version__, host
from . import cache as queue_cache


MAX_FRAMES = 200000


def _prediction_report(meta):
    """Only report actual execution. A repaired take can have multiple backends."""
    report = {key: meta[key] for key in ("prediction", "pipeline", "cuda_fused_graph", "tensor_core") if key in meta}
    repairs = meta.get("shot_repairs")
    if isinstance(repairs, list) and repairs and isinstance(repairs[-1], dict):
        report["latest_repair"] = {key: repairs[-1][key] for key in ("first", "last", "prediction", "cuda_fused_graph", "tensor_core")
                                   if key in repairs[-1]}
    return report


def integer(default=0, low=0, high=MAX_FRAMES - 1):
    return "INT", {"default": default, "min": low, "max": high}


def number(default, low, high, step=0.01):
    return "FLOAT", {"default": default, "min": low, "max": high, "step": step}


def boolean(default=False):
    return "BOOLEAN", {"default": default}


def string(default="", tooltip=None):
    return "STRING", {"default": default, **({"tooltip": tooltip} if tooltip else {})}


def combo(*values):
    return list(values), {"default": values[0]}


def _check_numbers(node, values):
    """Connected primitive values bypass the host's literal widget checks."""
    for fields in node.INPUT_TYPES().values():
        for name, spec in fields.items():
            kind = spec[0]
            if kind not in ("INT", "FLOAT") or name not in values:
                continue
            value = values[name]
            lo, hi = spec[1]["min"], spec[1]["max"]
            if (isinstance(value, bool) or not isinstance(value, Integral if kind == "INT" else Real)
                    or not lo <= value <= hi or not math.isfinite(value)):
                unit = "整数" if kind == "INT" else "有限数值"
                raise ValueError(f"{name} 需要 {lo}～{hi} 之间的{unit}，请检查控件或上游连线。")


ASSETS = ("GNM_ASSETS",)
PARAMS = ("GNM_PARAMS",)
CUT_FRAMES = string("", "仅视频。留空或 auto 自动切镜，none 将整段作为一个镜头。也可输入新镜头首帧，"
                        "例如 5,65。选段从 0 起算，首帧无需填。修正镜头时留空，沿用原始边界。")
CAMERA = {
    "yaw": number(0., -180., 180., 1.), "pitch": number(0., -180., 180., 1.),
    "roll": number(0., -180., 180., 1.), "zoom": number(1., 0.05, 10., 0.05),
}


class Node:
    CATEGORY = "GNM"
    FUNCTION = "run"
    OUTPUT_NODE = False


class Assets:
    """Bound warm GNM models even when ComfyUI keeps older node outputs for reuse."""

    _owners = weakref.WeakValueDictionary()
    _stage_locks = {key: threading.RLock() for key in (None, "track", "predict", "shape", "mapper")}

    def __init__(self, roots, scope, device, quality, threads, cache, portable_crops=False):
        if scope not in ("all", "track", "predict", "shape", "mapper"):
            raise ValueError("未知 GNM 模型组。")
        if cache not in ("reuse", "low_memory"):
            raise ValueError("未知 GNM 缓存策略。")
        self.roots, self.scope = roots, scope
        self.reuse = cache == "reuse"
        self.options = dict(device=device, quality=quality, threads=threads, low_memory=not self.reuse,
                            portable_crops=portable_crops)
        self._engine = None
        self._lock = threading.RLock()

    def _acquire(self):
        if not self.reuse:
            return host.core().Engine(self.roots, **self.options)
        with self._lock:
            if self._engine is None:
                self._engine = host.core().Engine(self.roots, **self.options)
                weakref.finalize(self, self._engine.close)
            return self._engine

    @contextmanager
    def engine(self, stage):
        if stage and self.scope not in ("all", stage):
            raise ValueError(f"此节点需要 {stage} 或 all 模型组，已选择 {self.scope}。")
        host.interrupt()
        with self._stage_locks[stage], host.core_module("assets").verify_interrupt(host.interrupt):
            if stage:
                owner = self._owners.get(stage)
                if owner is not None and owner is not self:
                    owner._engine.release(stage)
                    self._owners.pop(stage, None)
            engine = self._acquire()
            if stage and self.reuse:
                self._owners[stage] = self
            try:
                yield engine
                host.interrupt()
            except BaseException:
                if stage and self.reuse:
                    engine.release(stage)
                    self._owners.pop(stage, None)
                raise
            finally:
                if not self.reuse:
                    engine.close()


class GNMLoadAssets(Node):
    TITLE = "GNM Load Assets"
    DESCRIPTION = "读取本地权重。分组加载可隔离缓存。auto 按宿主路径优先级搜索。review 为大模型复核。"
    RETURN_TYPES = ("GNM_ASSETS", "STRING")
    RETURN_NAMES = ("assets", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "root": combo(host.AUTO, *host.roots()), "scope": combo("all", "track", "predict", "shape", "mapper"),
            "device": (["auto", "cpu", "gpu", "cuda", "tensor", "tensor_exact", "cuda_base"], {
                "default": "auto",
                "tooltip": "auto / cpu 使用 CPU。cuda 使用 CUDA FP32，gpu 使用 CPU 定位与 LiteRT WebGPU 预测。"
                           "tensor 使用带精度检查和 FP32 回退的 Tensor Core 三维预测。"
                           "cuda_base 使用原版 CUDA FP32 计算图，便于小画幅测速对照。"
                           "tensor_exact 逐帧双算，保留 FP32 结果，供核对，耗时较长。"
            }), "quality": (["fast", "quality", "review"], {
                "default": "fast",
                "tooltip": "fast 小 GLR，quality 大 GLR，review 大模型复核。复核需要两组 GLR，保留小模型的跟踪框，"
                           "用大模型复查关键点和不确定度，供预览和精修。固定框不执行 GLR。"
            }),
            "threads": integer(0, 0, 128), "cache": combo("reuse", "low_memory"),
        }, "optional": {"verify": ("BOOLEAN", {
            "default": False, "tooltip": "核对本地目录内所有已找到的模型文件，结果见 report。"
        }), "portable_crops": ("BOOLEAN", {
            "default": False, "tooltip": "跨平台裁剪。在跟踪用的模型节点上开启，对齐自动跟踪框以减少反复裁剪放大的差异。"
                                          "两端均需开启并重新跟踪。保留关键点和手动固定框。"
        })}}

    @staticmethod
    def IS_CHANGED(root="auto", scope="all", device="auto", quality="fast", threads=0, cache="reuse", verify=False,
                   portable_crops=False):
        if root is None:
            return queue_cache.fresh_key()
        roots = host.resolve_roots(root)
        groups = (scope,)
        # Connected values appear as None during host fingerprinting. When
        # the group cannot be inferred, conservatively cover every model.
        if verify is None or verify or scope is None or quality is None:
            groups = ("all",)
        elif scope == "track":
            groups = {"fast": ("small",), "quality": ("large",), "review": ("small", "large")}.get(quality)
            if not groups:
                raise ValueError("未知跟踪质量档，请选择 fast、quality 或 review。")
        elif scope == "shape":
            # A template or old take may lack landmark_indices. Rendering
            # projected points then reads this GLR group's metadata too.
            groups = ("small" if quality == "fast" else "large", "shape", "openxr")
        api = host.core()
        models = host.core_module("assets")
        with models.verify_interrupt(queue_cache.check_pending):
            content = tuple(api.fingerprint(roots, scope=group) for group in groups)
            if groups != ("all",) and queue_cache.output_requested(1):
                # The second socket describes *every* group. Keep the scoped
                # model digest, but refresh the report when a file moves,
                # appears or disappears elsewhere in the selected roots.
                content += (models.report(roots, verify=False, include_body=False),)
        if len(content) == 1:
            content = content[0]
        return host.cache_tag(__version__, tuple(map(str, roots)), scope, device, quality, threads, cache, verify,
                              portable_crops, content)

    @staticmethod
    def run(root="auto", scope="all", device="auto", quality="fast", threads=0, cache="reuse", verify=False,
            portable_crops=False):
        assets = Assets(host.resolve_roots(root), scope, device, quality, threads, cache, portable_crops)
        with assets.engine(None) as engine:
            text = host.display_report(engine.report(verify=verify, include_body=False), assets.roots)
            label = "review（大模型复核）" if quality == "review" else quality
            return assets, (f"ComfyUI_GNM {__version__} · GNM v4 · {scope} · {label} · {device} · {cache}\n"
                            "下列为全部模型组的状态，运行时只加载所需项目。\n" + text)


@dataclass(frozen=True)
class Observation:
    track: object
    signature: tuple
    mode: str


class GNMDetectTrack(Node):
    TITLE = "GNM Detect & Track"
    DESCRIPTION = "batch 独立图，multi 同一人，video 连续跟踪并检测切镜，manual 固定框并跳过 GLR。"
    RETURN_TYPES = ("GNM_TRACK", "IMAGE", "STRING")
    RETURN_NAMES = ("track", "preview", "report")

    @staticmethod
    def IS_CHANGED(**inputs):
        return queue_cache.image_origin() or host.cache_tag("image")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",), "assets": ASSETS, "mode": combo("batch", "multi", "video", "manual"),
            "fps": number(30., 0.01, 1000., 0.001),
            "box": string("", "原始像素的左、上、右、下，逗号分隔。手选框优先于遮罩。"),
            "strict_mask": boolean(True), "preview": boolean(True), "include_points": boolean(),
        }, "optional": {"mask": ("MASK",), "fixed_box": ("BOOLEAN", {
            "default": False, "tooltip": "仅使用框或遮罩外接矩形，跳过 GLR。可保留视频或同人多图模式。"
        }), "cut_frames": CUT_FRAMES}}

    @staticmethod
    def run(images, assets, mode="batch", fps=30., box="", strict_mask=True, preview=True,
            include_points=False, mask=None, fixed_box=False, cut_frames=""):
        from .tensors import box_pixels, masks_for, preview_batch, RGBFrames
        import numpy as np
        progress = host.progress()
        frames = RGBFrames(images)
        origin = queue_cache.check_image_batch(images)
        cuts = host.core().parse_cuts(cut_frames, len(frames))
        if cuts is not None and mode != "video":
            raise ValueError("只有 video 模式可以设置 cut_frames，其他模式请留空。")
        roi = box_pixels(box, frames.shape[2], frames.shape[1])
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("帧率必须是正数。")
        masks = masks_for(mask, frames.shape, strict_mask) if roi is None else None
        manual = fixed_box or mode == "manual"
        if manual and roi is None and masks is None:
            raise ValueError("固定选区需要有效遮罩或原图像素框，例如 100,80,420,500。")
        with assets.engine(None if manual else "track") as engine:
            track = engine.track(frames, fps=fps, box=roi, masks=masks, mode=mode,
                                 progress=progress, manual=manual, cuts=cuts)
        report = {
            "mode": mode, "fps": float(track.fps), "valid": np.asarray(track.valid, bool).tolist(),
            "boxes": np.nan_to_num(track.boxes).tolist(), "shots": track.shots.tolist(),
            "tracking": track.source.get("tracking"), "glr": track.source.get("glr"),
        }
        if "glr_review" in track.source:
            report["glr_review"] = track.source["glr_review"]
        if origin:
            report["source_check"] = origin
            if origin != "same_batch_and_file":
                report["source_note"] = ("本次首次接触该图像批次，不能确认宿主解码缓存是否最新。"
                                         "若曾以相同修改时间替换视频，建议换名重选或使用示例 05。")
        if "tracking_acceleration" in track.source:
            report["tracking_acceleration"] = track.source["tracking_acceleration"]
        if "cut_frames" in track.source:
            report["cut_frames"] = track.source["cut_frames"]
        if include_points:
            report["points"] = np.nan_to_num(track.points).round(4).tolist()
        overlay = preview_batch(frames, track, host.core()) if preview else images
        return Observation(track, frames.signature(), mode), overlay, json.dumps(
            report, ensure_ascii=False, separators=(",", ":"))


class GNMPredictHead(Node):
    TITLE = "GNM Predict Head"
    DESCRIPTION = "images 请接入与跟踪节点完全相同的原图，避免把预览中的标记带入回归。"
    RETURN_TYPES = ("GNM_PARAMS",)
    RETURN_NAMES = ("params",)

    @staticmethod
    def IS_CHANGED(**inputs):
        return queue_cache.image_origin() or host.cache_tag("image")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "assets": ASSETS, "track": ("GNM_TRACK",)},
                "optional": {
                    "camera": string("", "原图内参 fx,fy,cx,cy（像素）。留空用估计值。"),
                    "projection": (["intrinsics", "direct"], {
                        "default": "intrinsics", "tooltip": "intrinsics 使用内参，direct 使用无相机输入的 GMR 签名。"
                    }),
                }}

    @staticmethod
    def run(images, assets, track, camera="", projection="intrinsics"):
        from .tensors import RGBFrames
        frames = RGBFrames(images, expected=track.signature)
        queue_cache.check_image_batch(images)
        if projection not in ("direct", "intrinsics"):
            raise ValueError("请选择 intrinsics 或 direct 作为预测投影方式。")
        signature = {"direct": "inference", "intrinsics": "inference_with_camera_to_image"}[projection]
        intrinsics = host.core().parse_camera(camera)
        if intrinsics is not None and projection == "direct":
            raise ValueError("使用实测内参时请将 projection 设为 intrinsics。")
        with assets.engine("predict") as engine:
            result = engine.predict(frames, track.track, progress=host.progress(),
                                    camera=intrinsics, signature=signature)
            frames.signature()  # Include invalid frames skipped by the predictor.
            if "tensor_core" in result.meta:
                import logging
                logging.getLogger(__name__).info("GNM Predict Head · %s", json.dumps(
                    _prediction_report(result.meta), ensure_ascii=False, allow_nan=False))
            return (result,)


class GNMAnalyzeVideo(Node):
    TITLE = "GNM Analyze Video"
    DESCRIPTION = ("本地长片分析。Load Video 或 Trim Video 直接连接 video，assets 选择 all。"
                   "可选接入同一选段的未精修参数 repair_take，在指定帧重新框选并双向修正该镜头。")
    RETURN_TYPES = ("GNM_PARAMS", "FLOAT", "INT", "STRING")
    RETURN_NAMES = ("params", "fps", "frames", "report")

    @staticmethod
    def IS_CHANGED(**inputs):
        return queue_cache.video_key("video")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video": ("VIDEO",), "assets": ASSETS,
            "chunk_size": ("INT", {"default": 8, "min": 1, "max": 128,
                                   "tooltip": "每次解码的帧数。4K 可先试 1～4，1080p 可先试 4～16。"}),
            "box": string("", "选段首帧的人脸框，留空自动定位。修正镜头时须填写 anchor_frame 上的左、上、右、下像素坐标。"),
            "fixed_box": boolean(),
        }, "optional": {
            "camera": string("", "裁剪后画幅的内参 fx,fy,cx,cy（像素）。镜头修正沿用原内参，此处留空。"),
            "repair_take": ("GNM_PARAMS", {"tooltip": "同一视频选段的原始分析结果。仅重做选中镜头，需在编辑或精修前使用。"}),
            "anchor_frame": ("INT", {"default": 0, "min": 0, "max": MAX_FRAMES - 1,
                                      "tooltip": "修正时在当前选段中从 0 起算，box 指定这一帧的人脸。"}),
            "cut_frames": CUT_FRAMES,
        }}

    @staticmethod
    def run(video, assets, chunk_size=8, box="", fixed_box=False, camera="", repair_take=None, anchor_frame=0,
            cut_frames=""):
        import numpy as np
        from .tensors import box_pixels
        from .video import VideoFrames
        if repair_take is not None:
            if "refinement" in repair_take.meta:
                raise ValueError("镜头修正请先接未精修的原始参数，完成修正后再连接 Refine。")
            if (repair_take.mode != "video" or any(repair_take.meta.get(k)
                                                   for k in ("edited", "retargeted", "generated_timeline"))):
                raise ValueError("镜头修正需要未编辑、未迁移的原始视频参数。")
            if fixed_box or camera.strip():
                raise ValueError("镜头修正要重新跟踪并沿用原内参。请关闭 fixed_box，并将 camera 留空。")
            if cut_frames.strip().lower() not in ("", "auto"):
                raise ValueError("修正镜头时沿用原始轨道的镜头边界。请将 cut_frames 留空，在原始分析节点设置切镜。")
            if not box.strip():
                raise ValueError("请在 box 填写修正帧 anchor_frame 上的人脸框，顺序为左、上、右、下。")
            if (not isinstance(anchor_frame, (int, np.integer)) or isinstance(anchor_frame, bool)
                    or not 0 <= anchor_frame < len(repair_take)):
                raise ValueError(f"修正帧 anchor_frame 超出范围，请填 0～{len(repair_take)-1}。")
        elif anchor_frame:
            raise ValueError("指定 anchor_frame 时请连接 repair_take。普通分析请将 anchor_frame 设为 0。")
        if assets.scope != "all" and not (fixed_box and assets.scope == "predict"):
            raise ValueError("视频分析请在 Load Assets 中选择 all。使用固定框时也可选 predict。")
        if fixed_box and not box.strip():
            raise ValueError("固定选区需要填写 box。")
        intrinsics = host.core().parse_camera(camera)
        progress = host.progress()
        frames = VideoFrames(video, chunk_size, lambda i, n: progress(i, 3 * n))
        try:
            cuts = host.core().parse_cuts(cut_frames, len(frames))
            sample = frames.source_sample()
            # For a correction the anchor is the first frame the tracker needs.
            # Clamp only the size probe so a short source gets a timeline error.
            probe = min(int(anchor_frame), len(frames) - 1) if repair_take is not None else 0
            h, w = frames[probe].shape[:2]
            if repair_take is not None:
                frames.match_repair(repair_take, w, h, sample)
            roi = box_pixels(box, w, h)
            parallel = (assets.options["device"] in ("cuda", "gpu", "tensor", "tensor_exact", "cuda_base") and assets.reuse
                        and not fixed_box and len(frames) >= 3)
            repair = None
            if repair_take is not None:
                with assets.engine("track") as engine, assets.engine("predict"):
                    take, _ = engine.repair_shot(frames, repair_take, int(anchor_frame), roi,
                                                 progress=lambda i, n, msg: progress(n + 2 * i, 3 * n, msg))
                repair = take.meta["shot_repairs"][-1]
            elif parallel:
                # Keep both leases while tracking and GPU prediction overlap.
                # Only the caller reads the video decoder.
                with assets.engine("track") as engine, assets.engine("predict"):
                    track, take = engine.analyze(
                        frames, fps=frames.fps, mode="video", box=roi, camera=intrinsics, cuts=cuts,
                        progress=lambda i, n, msg: progress(n + 2 * i, 3 * n, msg))
            else:
                with assets.engine(None if fixed_box else "track") as engine:
                    track = engine.track(frames, fps=frames.fps, box=roi, mode="video", manual=fixed_box, cuts=cuts,
                                         progress=lambda i, n, msg: progress(n + i, 3 * n, msg))
                with assets.engine("predict") as engine:
                    take = engine.predict(frames, track, camera=intrinsics,
                                          progress=lambda i, n, msg: progress(2 * n + i, 3 * n, msg))
            frames.check_unchanged()
            if frames.source_sample() != sample:
                raise ValueError("视频内容在分析过程中发生改变。请重新加载原片。")
            timing_error = float(np.max(np.abs(frames.times - np.arange(len(frames)) / frames.fps)))
            if repair is None:
                track.times[:] = frames.times
                take.times[:] = frames.times
                take.meta.update(source_start_seconds=frames.first_time, source_first_frame=0,
                                 source_last_time_seconds=float(frames.times[-1]),
                                 source_last_duration_seconds=frames.last_duration,
                                 max_cfr_error_seconds=timing_error)
            take.meta.update(source_sample_sha256=sample, source_crop_xywh=frames.crop)
            if getattr(frames, "content", None):
                take.meta["source_content_sha256"] = frames.content
            source = repair if repair is not None else take.meta
            report = {
                "frames": len(take), "valid": int(take.valid.sum()), "width": w, "height": h,
                "source_binding": "content" if "source_content_sha256" in take.meta else "sample",
                "fps": take.fps, "start_seconds": frames.first_time,
                "max_cfr_error_seconds": timing_error, "max_batch_frames": frames.peak_frames,
                "decoder": "host_iterator" if frames.streaming else "host_components",
                "index_cached": frames.index_cached, "decode_passes": frames.decode_passes,
                "shot_starts": [0, *(np.flatnonzero(np.diff(take.shots)) + 1).tolist()],
                "tracking": source.get("tracking"), "prediction": source.get("prediction"),
                "pipeline": "shot_repair" if repair is not None else take.meta.get("pipeline", "sequential"),
            }
            if "glr_review" in source:
                report["glr_review"] = source["glr_review"]
            if "tracking_acceleration" in source:
                report["tracking_acceleration"] = source["tracking_acceleration"]
            if "cuda_fused_graph" in source:
                report["cuda_fused_graph"] = source["cuda_fused_graph"]
            if "tensor_core" in source:
                report["tensor_core"] = source["tensor_core"]
            if "cut_frames" in take.meta:
                report["cut_frames"] = take.meta["cut_frames"]
            if repair is not None:
                report["shot_repair"] = repair
            return take, take.fps, len(take), json.dumps(report, ensure_ascii=False, allow_nan=False)
        finally:
            frames.reset()


class GNMTemplate(Node):
    TITLE = "GNM Template Head"
    DESCRIPTION = "用中性模板创建角色，无需人像和预测模型。"
    RETURN_TYPES = ("GNM_PARAMS",)
    RETURN_NAMES = ("params",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"assets": ASSETS}}

    @staticmethod
    def run(assets):
        with assets.engine("shape") as engine:
            return (engine.template(),)


class GNMRefine(Node):
    TITLE = "GNM Refine"
    DESCRIPTION = "使用原始关键点精修。fast_video 可加快连续视频帧组的 JAX CPU 精修，默认关闭。"
    RETURN_TYPES = ("GNM_PARAMS", "STRING")
    RETURN_NAMES = ("params", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"assets": ASSETS, "params": PARAMS, "steps": integer(250, 1, 10000)},
                "optional": {"fast_video": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "仅连续有效视频帧组生效。单帧和图组沿用参考算法。快速解与参考解可能有细微差异。"
                })}}

    @staticmethod
    def run(assets, params, steps=250, fast_video=False):
        from time import perf_counter
        _check_numbers(GNMRefine, locals())
        start = perf_counter()
        with assets.engine("shape") as engine:
            options = {"fast_video": True} if fast_video else {}
            result = engine.refine(params, steps=steps, progress=host.progress(), **options)
        diagnostics = result.meta.get("refinement") or {}
        return result, json.dumps({
            "requested_steps": steps, "valid": int(sum(result.valid)), "frames": len(result),
            "elapsed_seconds": round(perf_counter() - start, 3),
            "fast_video_requested": bool(fast_video),
            "fast_video": bool(diagnostics.get("fast_video", False)),
            "diagnostics": diagnostics,
        }, default=str)


class GNMEditRetarget(Node):
    TITLE = "GNM Edit / Retarget"
    DESCRIPTION = ("target 输入角色，driver 输入表演。neutral 为中性帧号，-1 关闭校准。"
                   "局部表情需要将 shape 或 all 连接至 assets，并提供 OpenXR 头部模型。")
    RETURN_TYPES = ("GNM_PARAMS",)
    RETURN_NAMES = ("params",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "target": PARAMS, "strength": number(1., 0., 3.), "smooth": integer(0, 0, 120),
            "pose": boolean(True), "eyes": boolean(True), "mirror": boolean(),
            "neutral": integer(-1, -1), "gap": integer(0, 0, 120),
        }, "optional": {
            "driver": PARAMS,
            "translation": (["pose", "driver", "target"], {
                "default": "pose", "tooltip": "平移与相机默认随 pose，也可固定使用表演或角色。"
            }),
            "eye_strength": ("FLOAT", {"default": -1., "min": -1., "max": 2., "step": .05,
                                       "tooltip": "眼动倍率。负值跟随 strength，0～2 独立调整。"}),
            "gaze_x": number(0., -25., 25., 1.), "gaze_y": number(0., -25., 25., 1.),
            "head_yaw": number(0., -45., 45., 1.), "head_pitch": number(0., -45., 45., 1.),
            "head_roll": number(0., -45., 45., 1.),
            "assets": ASSETS,
            "smile": number(0., 0., 1.), "blink_left": number(0., 0., 1.),
            "blink_right": number(0., 0., 1.), "jaw": number(0., 0., 1.),
            "brows": number(0., 0., 1.), "pucker": number(0., 0., 1.),
            "cheeks": number(0., 0., 1.),
        }}

    @staticmethod
    def run(target, driver=None, strength=1., smooth=0, pose=True, eyes=True, mirror=False, neutral=-1, gap=0,
            translation="pose", eye_strength=-1., gaze_x=0., gaze_y=0.,
            head_yaw=0., head_pitch=0., head_roll=0., assets=None, smile=0.,
            blink_left=0., blink_right=0., jaw=0., brows=0., pucker=0., cheeks=0.):
        _check_numbers(GNMEditRetarget, locals())
        host.interrupt()
        source = target if driver is None else driver
        if translation not in ("pose", "driver", "target"):
            raise ValueError("请选择 pose、driver 或 target 作为平移来源。")
        if neutral >= 0 and (neutral >= len(source) or not source.valid[neutral]):
            raise ValueError("中性帧不存在或没有有效人脸。")
        result = host.core().edit(
            target, driver=driver, strength=strength, smooth=smooth, pose=pose, eyes=eyes,
            mirror=mirror, neutral=None if neutral < 0 else neutral, gap=gap,
            translation={"pose": None, "driver": True, "target": False}[translation],
            eye_strength=None if eye_strength < 0 else eye_strength, gaze_x=gaze_x, gaze_y=gaze_y,
            head_yaw=head_yaw, head_pitch=head_pitch, head_roll=head_roll,
        )
        controls = dict(smile=smile, blink_left=blink_left, blink_right=blink_right,
                        jaw=jaw, brows=brows, pucker=pucker, cheeks=cheeks)
        if any(controls.values()):
            if assets is None:
                raise ValueError("局部表情需要将 Load Assets 的 shape 或 all 连接至 assets。")
            with assets.engine("shape") as engine:
                result = engine.express(result, controls)
        host.interrupt()
        return (result,)


class GNMRenderPass(Node):
    TITLE = "GNM Render Pass"
    DESCRIPTION = "生成原生图像与选区。画幅填 0 跟随素材，深度范围用米，角度用度。"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")

    @staticmethod
    def IS_CHANGED(**inputs):
        # A loaded NPZ or template can bypass both detection and prediction.
        # A connected mode is not available when the host asks for a key.
        if "images" in inputs and inputs.get("mode") in (None, "overlay", "points"):
            return queue_cache.image_origin() or host.cache_tag("image")
        return host.cache_tag("no_background")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "assets": ASSETS, "params": PARAMS,
            "mode": combo("clay", "depth", "normal", "wire", "overlay", "points", "contour", "mask"),
            "region": combo("head", "eyes", "mouth", "left_eye", "right_eye"),
            "width": integer(0, 0, 8192), "height": integer(0, 0, 8192), **CAMERA,
            "dilate": integer(0, -128, 128), "feather": integer(0, 0, 128),
            "invert": boolean(), "flip_y": boolean(), "near": number(0., 0., 1000.),
            "far": number(0., 0., 1000.),
        }, "optional": {
            "images": ("IMAGE",), "supersample": integer(1, 1, 2),
            "opacity": number(.62, 0., 1.), "line_width": number(1., .1, 10., .1),
        }}

    @staticmethod
    def run(assets, params, mode="clay", region="head", width=0, height=0,
            yaw=0., pitch=0., roll=0., zoom=1., dilate=0, feather=0, invert=False,
            flip_y=False, near=0., far=0., images=None, supersample=1, opacity=.62, line_width=1.):
        _check_numbers(GNMRenderPass, locals())
        from .tensors import render_batch
        if images is not None and mode in ("overlay", "points"):
            queue_cache.check_image_batch(images)
        camera = dict(yaw=yaw, pitch=pitch, roll=roll, zoom=zoom)
        with assets.engine("shape") as engine:
            return render_batch(engine, params, mode, images, width, height, near, far, camera,
                                host.progress(), region=region, dilate=dilate, feather=feather,
                                invert=invert, flip_y=flip_y, supersample=supersample,
                                opacity=opacity, line_width=line_width)


class GNMRenderVideo(Node):
    TITLE = "GNM Render Video"
    DESCRIPTION = ("逐帧渲染并编码 H.264，直接输出宿主 VIDEO。可选的 source 连接原始选段以保留声音。"
                   "正式保存请连接 Save Video。")
    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("video", "report")

    @staticmethod
    def IS_CHANGED(**inputs):
        key = queue_cache.video_key("source") if "source" in inputs else None
        return host.cache_tag(key, queue_cache.output_key("video"))

    @classmethod
    def INPUT_TYPES(cls):
        fields = GNMRenderPass.INPUT_TYPES()
        fields["optional"].pop("images")
        fields["optional"].update({
            "source": ("VIDEO",), "keep_audio": boolean(True),
            "chunk_size": integer(8, 1, 128),
            "crf": ("INT", {"default": 18, "min": 0, "max": 51,
                            "tooltip": "H.264 压缩强度。数值越小画质越高，文件越大。"}),
        })
        return fields

    @staticmethod
    def run(assets, params, **options):
        _check_numbers(GNMRenderVideo, options)
        from .video import render_video, video_file_type
        video_file = video_file_type()
        with host.temporary_video() as (staging, target):
            with assets.engine("shape") as engine:
                report = render_video(staging, engine, params, host.progress(), **options)
        return video_file(str(target)), json.dumps(report, allow_nan=False)


class GNMToMesh(Node):
    TITLE = "GNM To Mesh"
    DESCRIPTION = "原生单帧 MESH，单位米，Y 向上。-1 选择首个有效帧。"
    RETURN_TYPES = ("MESH",)
    RETURN_NAMES = ("mesh",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"assets": ASSETS, "params": PARAMS, "frame": integer(-1, -1), **CAMERA}}

    @staticmethod
    def run(assets, params, frame=-1, yaw=0., pitch=0., roll=0., zoom=1.):
        _check_numbers(GNMToMesh, locals())
        from .tensors import mesh_batch
        with assets.engine("shape") as engine:
            return (mesh_batch(engine, params, frame, yaw, pitch, roll, zoom),)


class _CurveSet(dict):
    """Keep provenance on the in-memory socket without changing OpenXR JSON."""
    __slots__ = ("source_expression",)


def _expression_key(params):
    import hashlib
    import numpy as np
    if not hasattr(params, "expression"):
        return None
    digest = hashlib.sha256()
    for offset in range(0, len(params), 1024):
        host.interrupt()
        digest.update(np.ascontiguousarray(params.expression[offset:offset + 1024]))
    return digest.digest()


class GNMExpressionCurves(Node):
    TITLE = "GNM Expression Curves"
    DESCRIPTION = "按 OpenXR 名称或从 0 开始的通道号取值。无效帧数值返回 0，完整曲线保留有效标记。"
    RETURN_TYPES = ("GNM_CURVES", "STRING", "FLOAT")
    RETURN_NAMES = ("curves", "json", "value")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "assets": ASSETS, "params": PARAMS, "channel": string("0"),
            "frame": integer(), "smooth": integer(0, 0, 120),
        }}

    @staticmethod
    def run(assets, params, channel="0", frame=0, smooth=0):
        _check_numbers(GNMExpressionCurves, locals())
        import numpy as np
        if not 0 <= frame < len(params):
            raise ValueError(f"请在 0～{len(params) - 1} 之间选择帧号。")
        with assets.engine("mapper") as engine:
            curves = _CurveSet(engine.curves(params, progress=host.progress()))
        curves.source_expression = _expression_key(params)
        names = [name.casefold() for name in curves["names"]]
        identifier = channel.strip().casefold()
        if identifier.isdecimal() and int(identifier) < len(names):
            column = int(identifier)
        elif identifier in names:
            column = names.index(identifier)
        else:
            raise ValueError("通道名无效，可选 " + ", ".join(curves["names"]))
        valid = np.asarray(curves["valid"], bool)
        values = np.array(curves["values"], dtype=float)
        if values.shape != (len(valid), len(names)) or not np.isfinite(values[valid]).all():
            raise ValueError("表情数据维度或有效帧数值有误。")
        values[~valid] = 0.
        if params.mode != "video":
            smooth = 0
        if smooth:
            # Never blend across a cut, a missing face or unrelated inputs.
            shots = np.asarray(params.shots)
            cuts = np.flatnonzero((shots[1:] != shots[:-1]) | (valid[1:] != valid[:-1])) + 1
            bounds = np.r_[0, cuts, len(valid)]
            for start, end in zip(bounds[:-1], bounds[1:]):
                if not valid[start]:
                    continue
                host.interrupt()
                partial = np.vstack([np.zeros(len(names)), values[start:end].cumsum(0)])
                idx = np.arange(end - start)
                lo, hi = np.maximum(0, idx - smooth), np.minimum(end - start, idx + smooth + 1)
                values[start:end] = (partial[hi] - partial[lo]) / (hi - lo)[:, None]
        curves["values"] = values.tolist()
        curves["smooth_radius"] = smooth
        content = json.dumps(curves, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        return curves, content, float(values[frame, column])


class GNMLoadTake(Node):
    TITLE = "GNM Load Take"
    DESCRIPTION = "从 input 或 output/GNM 载入本地 NPZ。@latest 为最后保存的参数，@role 为角色，@animation 为示例 07 表演。stop 不含末帧，0 表示读到底。"
    RETURN_TYPES = ("GNM_PARAMS", "STRING")
    RETURN_NAMES = ("params", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "source": combo("output/GNM", "input"), "file": string(host.LATEST),
            "start": integer(), "stop": integer(0, 0, MAX_FRAMES),
        }}

    @staticmethod
    def IS_CHANGED(source="output/GNM", file=host.LATEST, start=0, stop=0):
        if file is None:
            file = queue_cache.text_input("file")
        if source is None or file is None:
            return queue_cache.fresh_key()
        path = host.take_file(source, file)
        return host.cache_tag(str(path), queue_cache.take_check(path, source, fingerprint=True), start, stop)

    @staticmethod
    def run(source="output/GNM", file=host.LATEST, start=0, stop=0):
        host.interrupt()
        if any(type(x) is not int or x < 0 for x in (start, stop)):
            raise ValueError("起始帧和结束帧应为非负整数。")
        path = host.take_file(source, file)
        models = host.core_module("assets")
        with models.verify_interrupt(host.interrupt):
            stamp = models.signature(path)
            _, manifest = queue_cache.take_check(path, source)
            params = host.core().load_take(path)
            host.interrupt()
            if models.signature(path) != stamp:
                raise ValueError("参数文件在读取时已改变，请重新载入。")
        stop = stop or len(params)
        if not 0 <= start < stop <= len(params):
            raise ValueError(f"所选区间无效。共 {len(params)} 帧，stop 是区间末尾的下一帧。")
        if start or stop < len(params):
            params = params.slice(start, stop)
        return params, json.dumps({
            "file": path.name, "version": params.meta.get("version"),
            "start": start, "stop": stop, "valid": int(sum(params.valid)), "fps": float(params.fps),
            "width": int(params.width), "height": int(params.height),
            "manifest_checked": manifest is not None,
            "source_binding": ("content" if "source_content_sha256" in params.meta else
                               "sample" if "source_sample_sha256" in params.meta else "unverified"),
            **_prediction_report(params.meta),
            "first_frame": params.first_frame,
            "first_timestamp_seconds": float(params.times[0]),
        }, default=str)


class GNMSaveTake(Node):
    TITLE = "GNM Save Take"
    DESCRIPTION = "接参数保存 NPZ 与清单，接曲线保存 JSON 或 CSV。可同时保存。"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("folder",)
    OUTPUT_NODE = True

    @staticmethod
    def IS_CHANGED(**inputs):
        return queue_cache.output_key("take")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"prefix": string("take"), "curve_format": combo("both", "json", "csv")},
                "optional": {"params": PARAMS, "curves": ("GNM_CURVES",)}}

    @staticmethod
    def run(prefix="take", curve_format="both", params=None, curves=None):
        if params is None and curves is None:
            raise ValueError("至少连接 params 或 curves。")
        if curve_format not in ("both", "json", "csv"):
            raise ValueError("无效曲线格式。")
        if params is not None and curves is not None:
            import numpy as np
            if len(params) != len(curves["valid"]) or not math.isclose(params.fps, curves["fps"], rel_tol=1e-6):
                raise ValueError("参数与曲线的帧数或帧率不一致，请分开保存。")
            if "times" in curves:
                times = np.asarray(curves["times"])
                if times.shape != params.times.shape or not np.allclose(times, params.times, atol=1.e-6, rtol=0):
                    raise ValueError("参数与曲线的时间戳不一致，请核对选段或分开保存。")
            if "frames" in curves and not np.array_equal(
                    curves["frames"], np.arange(len(params)) + params.first_frame):
                raise ValueError("参数与曲线的原始帧号不一致，请核对选段或分开保存。")
            if any(k in curves and not np.array_equal(curves[k], getattr(params, k))
                   for k in ("valid", "interpolated", "shots")):
                raise ValueError("参数与曲线的有效帧、补帧或镜头不一致，请从同一组参数生成曲线，或分开保存。")
            if "source_last_duration_seconds" in curves:
                expected = host.core_module("takes").recorded_last_duration(params, strict=True)
                if expected is None:
                    expected = 1. / params.fps
                tail = curves["source_last_duration_seconds"]
                if (type(tail) not in (int, float) or not math.isfinite(tail) or tail <= 0
                        or not math.isclose(tail, expected, abs_tol=1.e-7, rel_tol=0)):
                    raise ValueError("参数与曲线的末帧时长不一致，请核对原始选段。")
            if any(k in curves and not np.array_equal(curves[k], getattr(params, k))
                   for k in ("rotations", "translation")):
                raise ValueError("参数与曲线的旋转或平移不一致，请从同一组参数生成曲线，或分开保存。")
            origin = getattr(curves, "source_expression", None)
            if origin is not None and origin != _expression_key(params):
                raise ValueError("参数与曲线的表情不一致，请将编辑后的同一组参数连接到两个节点。")
        api = host.core()
        host.interrupt()
        with host.new_output(prefix) as (folder, name):
            if params is not None:
                path = folder / "take.npz"
                api.save_take(path, params)
                manifest = {
                    "format": "GNM Studio", "manifest_version": 1, "file": path.name,
                    "sha256": host.digest(path), "fps": float(params.fps),
                    "frames": len(params), "valid": [bool(v) for v in params.valid],
                    "width": int(params.width), "height": int(params.height),
                    "axis": "OpenCV", "translation_unit": "m", "rotation_unit": "rad",
                    **_prediction_report(params.meta),
                }
                (folder / "manifest.json").write_text(
                    json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            if curves is not None:
                for ext in (("json", "csv") if curve_format == "both" else (curve_format,)):
                    host.interrupt()
                    api.save_curves(folder / ("curves." + ext), curves)
        return (name,)


class GNMTakeRange(Node):
    TITLE = "GNM Take Range"
    DESCRIPTION = ("按选段、镜头或连续有效区间提取参数，保留原始时间。"
                   "若需同步原片，source 接未截取的 Load Video。未接时只输出参数和报告。")
    RETURN_TYPES = ("GNM_PARAMS", "VIDEO", "INT", "FLOAT", "STRING")
    RETURN_NAMES = ("params", "video", "frames", "fps", "report")

    @staticmethod
    def IS_CHANGED(**inputs):
        return queue_cache.video_key("source") if "source" in inputs else host.cache_tag("params")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "params": PARAMS, "mode": combo("frames", "shot", "valid_run"),
            "index": ("INT", {"default": 0, "min": 0, "max": MAX_FRAMES - 1,
                              "tooltip": "从 0 开始的镜头或有效区间编号。frames 模式保持 0。"}),
            "start": integer(), "stop": ("INT", {"default": 0, "min": 0, "max": MAX_FRAMES,
                            "tooltip": "相对于所选区间，start 从 0 开始，stop 不含末帧，0 到结尾。"}),
        }, "optional": {"source": ("VIDEO", {"tooltip": "请连接完整原片，勿预先裁剪或截取。将核对素材并恢复原选段。"})}}

    @staticmethod
    def run(params, mode="frames", index=0, start=0, stop=0, source=None):
        from .motion import take_range
        return take_range(params, mode, index, start, stop, source)


class GNMSaveAnimatedGLB(Node):
    TITLE = "GNM Save Animated GLB"
    DESCRIPTION = ("导出带表情和头姿的变形目标动画，单位米，Y 向上。长片按 part_frames 分段，"
                   "清单记录每帧时间。error 拒绝缺帧，split 保留缺口并只导出有效片段。")
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("folder", "report")
    OUTPUT_NODE = True

    @staticmethod
    def IS_CHANGED(**inputs):
        return queue_cache.output_key("glb")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "assets": ASSETS, "params": PARAMS, "prefix": string("animation"),
            "part_frames": integer(450, 2, 4096), "split_shots": boolean(True),
            "gaps": combo("error", "split"), "weights": combo("auto", "dense", "sparse")}}

    @staticmethod
    def run(assets, params, prefix="animation", part_frames=450, split_shots=True, gaps="error", weights="auto"):
        from .motion import save_glb
        return save_glb(assets, params, prefix, part_frames, split_shots, gaps, weights)


class GNMSaveLive2D(Node):
    TITLE = "GNM Save Live2D"
    DESCRIPTION = ("连接 Expression Curves 导出 motion3.json 和播放时钟。mapping 使用 JSON，"
                   "留空按标准参数映射。请先修补缺帧或选择连续有效区间。")
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("folder", "report")
    OUTPUT_NODE = True

    @staticmethod
    def IS_CHANGED(**inputs):
        return queue_cache.output_key("live2d")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "curves": ("GNM_CURVES",), "prefix": string("live2d"), "split_long": boolean(True),
            "mapping": ("STRING", {"default": "", "multiline": True,
                        "tooltip": '例 {"ParamMouthOpenY":{"id":"ParamMouthOpenY","gain":0.8}}'})}}

    @staticmethod
    def run(curves, prefix="live2d", split_long=True, mapping=""):
        from .motion import save_live2d
        return save_live2d(curves, prefix, split_long, mapping)


NODES = (GNMLoadAssets, GNMDetectTrack, GNMPredictHead, GNMTemplate, GNMRefine,
         GNMEditRetarget, GNMRenderPass, GNMToMesh, GNMExpressionCurves,
         GNMLoadTake, GNMSaveTake, GNMAnalyzeVideo, GNMRenderVideo,
         GNMTakeRange, GNMSaveAnimatedGLB, GNMSaveLive2D)

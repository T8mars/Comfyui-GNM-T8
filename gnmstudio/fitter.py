"""Adapt an offline GNM Studio Take to Google's JAX FirstOrderFitter.

Importing this module never imports JAX. Refinement consumes stored observations,
not source images, so it does not require the GLR or GMR interpreters.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import closing
from copy import copy, deepcopy
from dataclasses import replace
from functools import partial
from numbers import Integral
from time import perf_counter

import numpy as np

from .takes import Take


class FitSession:
    """Keep a bounded set of compiled steps local to one head and engine.

    Observations are dynamic JAX arguments. Reusing the same shape must never
    reuse another clip's coordinates, sigmas, camera or initial parameters.
    """
    def __init__(self):
        self.model = None
        self.compact = None
        self.steps = OrderedDict()
        self.hits = 0

    def close(self):
        for compiled in self.steps.values():
            compiled.clear_cache()
        self.steps.clear()
        self.model = None
        self.compact = None

    def adapter(self, key):
        import jax
        def adapt(stage, step_fn):
            token = (*key, stage)
            if token in self.steps:
                compiled = self.steps[token]
                self.steps.move_to_end(token)
                self.hits += 1
            else:
                # Do not capture the current collection or the progress callback.
                template = replace(step_fn, collection=None, jit_compile=False)
                @jax.jit
                def compiled(params, state, i, selection, observations):
                    step = replace(template, collection=observations)
                    return step(params, state, i, selection)
                self.steps[token] = compiled
                if len(self.steps) > 4:
                    self.steps.popitem(last=False)[1].clear_cache()
            return partial(compiled, observations=step_fn.collection)
        return adapt


def _segments(take):
    """Drop missing observations from optimization but retain their timeline slots."""
    points = take.points
    ok = (np.isfinite(points).all(-1) & np.isfinite(take.sigmas[..., 0])
          & (take.sigmas[..., 0] > 0)
          & (points[..., 0] >= 0) & (points[..., 0] < take.width)
          & (points[..., 1] >= 0) & (points[..., 1] < take.height))
    good = take.valid & ~take.interpolated & (ok.sum(-1) >= 6)
    for i in np.flatnonzero(good):
        if (np.ptp(points[i, ok[i]], axis=0) < 1e-3).any():
            good[i] = False
    ids = np.flatnonzero(good)
    if not len(ids):
        raise ValueError("精修需要有效的 GLR 关键点及不确定度。请先运行关键点跟踪和头部预测。")
    if take.mode == "video":
        cuts = np.flatnonzero((np.diff(ids) != 1) | (np.diff(take.shots[ids]) != 0)) + 1
        return np.split(ids, cuts)
    if take.mode == "multi":
        return [ids]
    # Independent pictures must never share a shape or temporal losses.
    return [ids[i:i + 16] for i in range(0, len(ids), 16)]


def _schedule(mode, count, steps):
    """Keep the stock stages, adjusting the learning rate and chunk horizons together."""
    from ._google.prediction.fitter.scenarios import presets, scenario
    from ._google.prediction.fitter.sampling import ChunkSampler

    choices = scenario.Scenario
    if count == 1:
        kind = choices.SINGLE_PERSON_IMAGE
    elif mode == "video":
        kind = choices.SINGLE_PERSON_VIDEO
    elif mode == "multi":
        kind = choices.SINGLE_PERSON_IMAGES
    else:
        kind = choices.INDEPENDENT_IMAGES
    stages = []
    rigid = min(steps - 1, max(1, round(steps / 10)))
    for stage in presets.presets_for_scenario(kind):
        budget = steps
        if kind is choices.INDEPENDENT_IMAGES:
            budget = rigid if stage.name == "rigid_alignment" else steps - rigid
            if budget == 0:
                continue
        sampler = stage.sampler
        if isinstance(sampler, ChunkSampler):
            # For short clips avoid filling a 65-frame window with copies of the last frame.
            sampler = replace(sampler, steps_per_chunk=budget, chunk_size=min(sampler.chunk_size, count))
        rate = (presets.warmup_cosine_schedule(budget)
                if callable(stage.learning_rate) else stage.learning_rate)
        stages.append(replace(stage, num_steps=budget, sampler=sampler, learning_rate=rate))
    return kind, tuple(stages)


def _observations(head, take, ids, indices, kind):
    from ._google.prediction.fitter import camera, collection, correspondences, parameters
    from ._google.prediction.fitter.processors import landmark_weights, pnp_initializer
    from ._google.prediction.fitter.scenarios.scenario import Scenario

    independent = kind is Scenario.INDEPENDENT_IMAGES
    points = take.points[ids]
    sigmas = take.sigmas[ids, :, 0]
    active = (np.isfinite(points).all(-1) & np.isfinite(sigmas) & (sigmas > 0))
    # DenseLandmarksProcessor uses half the inverse variance in source-pixel space.
    weights = np.where(active, 0.5 / np.maximum(sigmas, 1e-3)**2, 0.0)
    builder = (collection.Collection.from_multi_person_images if independent
               else collection.Collection.from_same_person_images)
    obs = builder(
        points=np.where(active[..., None], points, 0),
        weights=weights, landmark_mask=active,
        correspondences=correspondences.LandmarkCorrespondences.create(indices=indices),
    )
    shape = obs.batch_shape
    identity = take.identity[ids]
    # Match GMRProcessor's RMS cap before reducing a shared identity.
    rms = np.sqrt(np.mean(identity**2, axis=-1, keepdims=True))
    identity = identity * np.minimum(1.0, 1.5 / np.maximum(rms, 1e-8))
    if not independent:
        identity = identity.mean(axis=0, keepdims=True)
    gnm = parameters.GNMParameters.create(
        identity=identity,
        expression=take.expression[ids].reshape(*shape, -1),
        rotations=take.rotations[ids].reshape(*shape, 4, 3),
        translation=take.translation[ids].reshape(*shape, 3),
    )
    K = take.K[ids].reshape(*shape, 3, 3)
    if kind is Scenario.SINGLE_PERSON_VIDEO:
        K = K[:, :1]
    size = np.broadcast_to(np.float32([take.width, take.height]), (*K.shape[:-2], 2))
    cam = camera.Camera.create(
        image_size=size, focal_length=K[..., (0, 1), (0, 1)],
        principal_point=K[..., :2, 2], skew=K[..., 0, 1],
        rotation=np.zeros((1, 1, 1, 3), np.float32),
        position=np.zeros((1, 1, 1, 3), np.float32),
        optimize_focal_length=not take.meta.get("camera_calibrated", False),
        sharing=kind.camera_sharing.extrinsics,
        intrinsics_sharing=kind.camera_sharing.intrinsics,
    )
    params = parameters.FittingParameters.create(gnm=gnm, camera=cam)
    obs, params = landmark_weights.OutOfFrameWeightsProcessor().process(obs, params)
    return pnp_initializer.GNMPnPInitializer(gnm_np=head).process(obs, params)


def _median_residual(head, take, ids, values):
    """Measure in-frame GLR reprojection per frame. Head has only the observed vertices."""
    residuals = np.empty(len(ids), dtype=np.float64)
    keys = ("identity", "expression", "rotations", "translation")
    for start in range(0, len(ids), 32):
        chunk = slice(start, start+32)
        rows = ids[chunk]
        p = take.points[rows]
        active = ((take.sigmas[rows, :, 0] > 0)
                  & (p[..., 0] >= 0) & (p[..., 0] < take.width)
                  & (p[..., 1] >= 0) & (p[..., 1] < take.height))
        v = head(*(values[k][chunk] for k in keys))
        q = v @ values["K"][chunk].swapaxes(1, 2)
        with np.errstate(invalid="ignore", divide="ignore"):
            delta = np.linalg.norm(q[..., :2] / q[..., 2:3] - p, axis=-1)
        delta[(q[..., 2] <= 0) | ~np.isfinite(delta)] = np.inf
        residuals[chunk] = np.nanmedian(np.where(active, delta, np.nan), axis=1)
    return residuals


def _accept(mode, before, after):
    # Keep coherent shared identities: reject a divergent shared fit as a group.
    # A small increase is possible when temporal priors remove single-frame jitter.
    if mode == "batch":
        return np.isfinite(after) & (after <= before * 1.10 + .5)
    ok = (np.isfinite(after).all() and np.median(after) <= np.median(before)*1.10 + .5
          and not np.any(after > before*2.0 + 3.0))
    return np.full(len(after), ok, bool)


def refine(head, take: Take, steps=250, progress=None, *, session=None, fast_video=False) -> Take:
    """Refine a copy. Steps are per calibration or temporal window for videos.

    A progress callback can cancel by raising an exception. No partially updated
    Take escapes the call, and the caller retains the original coarse prediction.
    """
    # Keep observations dynamic even for a single call. JAX 0.6 can otherwise
    # fold their values into the compiled graph, changing FP32 rounding over
    # hundreds of optimization steps compared with the session path.
    if session is None:
        with closing(FitSession()) as standalone:
            return _refine(head, take, steps, progress, standalone, fast_video)
    return _refine(head, take, steps, progress, session, fast_video)


def _refine(head, take, steps, progress, session, fast_video):
    started = perf_counter()
    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 1:
        raise ValueError("精修步数必须是正整数")
    steps = int(steps)
    groups = _segments(take)
    indices = np.asarray(take.meta.get("landmark_indices", ()))
    if (indices.shape != (729,) or indices.dtype.kind not in "iu" or indices.min() < 0
            or indices.max() >= head.num_vertices):
        raise ValueError("工程缺少匹配的 729 点顶点索引，请重新跟踪并预测头部。")
    if progress:
        progress(0, 1, "正在载入 JAX 精修组件")
    try:
        import jax
        from ._google.prediction import gnm_loader
        from ._google.prediction.fitter import first_order_fitter, forward, loggers
        from ._google.prediction.fitter.losses import face_losses
        from ._google.shape import gnm_jax
    except ImportError as exc:
        raise RuntimeError(f"精修组件缺失，请检查 JAX 和 Optax 依赖。{exc}") from exc

    work = []
    total = 0
    for ids in groups:
        kind, stages = _schedule(take.mode, len(ids), steps)
        count = sum(stage.sampler.setup(len(ids)).resolve_num_steps(stage.num_steps)
                    for stage in stages)
        work.append((ids, kind, stages, count))
        total += count
    if progress:
        progress(0, total, f"JAX {jax.default_backend()} · 准备拟合顶点组")
    if not set(gnm_loader.FITTER_HEAD_VERTEX_GROUP_NAMES) <= set(head.vertex_group_names):
        gnm_loader.register_fitter_vertex_groups(head)
    landmark_head = copy(head)
    landmark_head.prune_vertices(indices)
    if any(x is not None and x[0] is not head for x in (session.model, session.compact)):
        session.close()
    def use_compact(ids):
        return bool(fast_video and take.mode=="video" and len(ids)>1)
    compact = any(use_compact(ids) for ids in groups)
    if compact:
        from .fit_video import prepare
        layout = indices.astype('<i4').tobytes()
        if session.compact is not None and session.compact[1]==layout:
            _, _, reduced = session.compact
        else:
            if progress:
                progress(0, total, "视频精修加速 · 准备约束顶点与完整表情基底")
            reduced = prepare(head, indices)
            session.compact = (head, layout, reduced)
    if not all(use_compact(ids) for ids in groups):
        if session.model is not None:
            _, jax_head, full_losses = session.model
        else:
            jax_head = gnm_jax.GNM.from_gnm(head)
            full_losses = face_losses.build_face_loss(gnm_np=head)
            session.model = (head, jax_head, full_losses)
        full_predict = partial(forward.landmark_fitting_forward, gnm_jnp=jax_head)
    out = deepcopy(take)
    report = {"backend": jax.default_backend(), "steps": steps, "segments": [],
              "fast_video": compact, "fast_video_requested": bool(fast_video),
              "unchanged_frames": [], "executed_steps": 0}
    refined = np.zeros(len(take), dtype=bool)
    done = 0
    labels = {"calibration": "标定头型", "temporal_fitting": "时序精修",
              "rigid_alignment": "姿态对齐", "independent_fitting": "独立精修",
              "full_fine_tuning": "单图精修", "full": "同人多图精修"}

    class ProgressLogger(loggers.Logger):
        def on_stage_start(self, stage_index, stage_config, params, num_steps=None):
            self.title = labels.get(stage_config.name, stage_config.name)
            self.budget = num_steps

        def on_step_start(self, stage_index, step_index, params):
            if progress:
                progress(done, total, f"{prefix} · {self.title} {step_index+1}/{self.budget}")

        def on_step_end(self, stage_index, step_index, params, loss, loss_dict, metrics=None):
            nonlocal done
            done += 1

    for index, (ids, kind, stages, budget) in enumerate(work):
        prefix = f"第 {index+1}/{len(work)} 组"
        accelerated = use_compact(ids)
        if accelerated:
            predict, losses, vertex_count = reduced
            prefix += " · 视频精修加速"
        else:
            predict, losses, vertex_count = full_predict, full_losses, head.num_vertices
        if progress:
            progress(done, total, f"{prefix} · PnP 对齐 ({len(ids)} 帧)")
        obs, params = _observations(head, take, ids, indices, kind)
        key = (kind.value, steps, len(ids), bool(take.meta.get("camera_calibrated")),
               layout if accelerated else None)
        adapter = session.adapter(key)
        fitter = first_order_fitter.FirstOrderFitter(
            stages=stages, forward_fn=predict, losses=losses, logger=ProgressLogger(), step_adapter=adapter,
        )
        result = fitter.fit(collection=obs, parameters=params)
        updated = result.parameters.gnm.as_dict()
        updated["K"] = result.parameters.camera.broadcast_to(obs.batch_shape).intrinsic_matrix
        values = {name: np.asarray(arr).reshape(getattr(take, name)[ids].shape)
                  for name, arr in updated.items()}
        good = np.ones(len(ids), dtype=bool)
        for arr in values.values():
            good &= np.isfinite(arr).reshape(len(ids), -1).all(1)
        good &= (values["K"][:, (0, 1), (0, 1)] > 0).all(1)
        loss = float(result.final_losses["total"])
        if not np.isfinite(loss) or result.num_steps_executed != budget:
            good[:] = False
        quality = {}
        if good.all():
            if progress:
                progress(done, total, f"{prefix} · 核对可见关键点重投影")
            before = _median_residual(landmark_head, take, ids, {k: getattr(take, k)[ids] for k in values})
            after = _median_residual(landmark_head, take, ids, values)
            good &= _accept(take.mode, before, after)
            quality = {"median_before_px": float(np.median(before)) if np.isfinite(before).all() else None,
                       "median_after_px": float(np.median(after)) if np.isfinite(after).all() else None,
                       "rejected": int((~good).sum())}
        elif take.mode != "batch":
            good[:] = False
        for name, arr in values.items():
            getattr(out, name)[ids[good]] = arr[good]
        refined[ids[good]] = True
        report["executed_steps"] += int(result.num_steps_executed)
        report["segments"].append({
            "first": int(ids[0]), "last": int(ids[-1]), "scenario": kind.value,
            "solver": "compact_video" if accelerated else "full", "spatial_vertices": vertex_count,
            "optimized": int(good.sum()), "executed_steps": int(result.num_steps_executed),
            "total_loss": loss if np.isfinite(loss) else None,
            **quality,
        })
    if not refined.any():
        raise RuntimeError("精修未收敛或可见关键点误差增大，已保留原参数。请增加步数或检查跟踪目标及相机内参。")
    report["unchanged_frames"] = np.flatnonzero(~refined).tolist()
    report["elapsed_seconds"] = perf_counter() - started
    out.meta["refinement"] = report
    if progress:
        progress(total, total, f"精修完成 · 已更新 {refined.sum()}/{len(take)} 帧")
    return out

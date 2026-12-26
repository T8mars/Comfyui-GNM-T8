"""Offline-only GPU acceptance fixtures. Copied solely to the private test host.

The weights are synthetic. The CPU model is transferred by ModelPatcher only
when a real ComfyUI KSampler needs it. No CUDA code is used to fake a sample.
"""

import json
import math

import torch

import comfy.model_management as mm
import comfy.model_patcher
import comfy.supported_models
import comfy.supported_models_base


class TinyConfig(comfy.supported_models_base.BASE):
    unet_extra_config = {"num_heads": 1, "num_head_channels": -1}


def cuda_device():
    device = mm.get_torch_device()
    if device.type != "cuda" or not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("GPU acceptance requires the host's native NVIDIA CUDA device")
    return device


def memory(model):
    device = cuda_device()
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    cuda_bytes = sum(param.numel() * param.element_size() for param in model.model.diffusion_model.parameters()
                     if param.device.type == "cuda")
    return dict(allocated=torch.cuda.memory_allocated(device), reserved=torch.cuda.memory_reserved(device),
                peak_allocated=torch.cuda.max_memory_allocated(device), free=free, total=total,
                model_cuda_bytes=cuda_bytes, model_loaded_bytes=int(model.loaded_size()),
                managed=any(other.model is model.model for other in mm.loaded_models()))


def record_forward(module, inputs, output):
    state = module._gnm_trial
    state["forwards"] += 1
    if state["forwards"] == 1:
        state.update(input_device=str(inputs[0].device), output_device=str(output.device),
                     weight_device=str(next(module.parameters()).device), output_dtype=str(output.dtype),
                     first_shape=list(output.shape))
    if inputs[0].device.type != "cuda" or output.device.type != "cuda":
        raise RuntimeError("The real denoiser did not use CUDA")


class GNMProbeUNet:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"profile": (["tiny", "sd15"],)}}

    CATEGORY = "GNM tests only"
    RETURN_TYPES = ("MODEL", "CONDITIONING")
    FUNCTION = "run"

    @staticmethod
    def run(profile):
        device = cuda_device()
        cpu = torch.device("cpu")
        full = profile == "sd15"
        width = 768 if full else 32
        config_type = comfy.supported_models.SD15 if full else TinyConfig
        config = config_type(dict(
            image_size=32, in_channels=4, out_channels=4, model_channels=320 if full else 32,
            num_res_blocks=[2] * 4 if full else [1, 1],
            channel_mult=[1, 2, 4, 4] if full else [1, 2], use_spatial_transformer=True,
            use_linear_in_transformer=False, transformer_depth=[1] * 6 + [0] * 2 if full else [0, 0],
            transformer_depth_output=[1] * 9 + [0] * 3 if full else [0] * 4,
            transformer_depth_middle=1, context_dim=width, dtype=torch.float16 if full else torch.float32,
        ))
        model = config.get_model({}, device=cpu)
        generator = torch.Generator(device=cpu).manual_seed(18)
        net = model.diffusion_model
        with torch.no_grad():
            # ComfyUI's Windows DynamicVRAM leaves Linear parameters absent until
            # a checkpoint is read. Exercise the same load path for our synthetic
            # tensors, preserving the host's default memory manager.
            for layer in net.modules():
                if isinstance(layer, torch.nn.Linear) and layer.weight is None:
                    dtype = torch.float16 if full else torch.float32
                    state = {"weight": torch.empty(layer.out_features, layer.in_features,
                                                   device=cpu, dtype=dtype)}
                    if getattr(layer, "comfy_need_lazy_init_bias", False):
                        state["bias"] = torch.empty(layer.out_features, device=cpu, dtype=dtype)
                    layer.load_state_dict(state, assign=True)
                    del state
            for name, param in net.named_parameters():
                if param.ndim > 1:
                    scale = .5 / math.sqrt(math.prod(param.shape[1:]))
                    param.uniform_(-scale, scale, generator=generator)
                elif name.endswith("weight"):
                    param.fill_(1.)
                else:
                    param.zero_()
        net._gnm_profile = profile
        net.register_forward_hook(record_forward)
        patch = comfy.model_patcher.ModelPatcher(model, load_device=device, offload_device=cpu)
        return patch, [[torch.zeros((1, 77 if full else 1, width), device=cpu), {}]]


_last_trial = None  # Only small scalar diagnostics, no tensors or model references.


class GNMProbeBegin:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "trial": ("STRING",)},
                "optional": {"mask": ("MASK",)}}

    CATEGORY = "GNM tests only"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "run"

    @staticmethod
    def run(model, trial, mask=None):
        global _last_trial
        device = cuda_device()
        net = model.model.diffusion_model
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        report = dict(trial=trial, profile=net._gnm_profile, random_weights=True, forwards=0, finished=False,
                      device=torch.cuda.get_device_name(device), torch=torch.__version__, cuda=torch.version.cuda,
                      parameters=sum(p.numel() for p in net.parameters()),
                      parameter_bytes=sum(p.numel() * p.element_size() for p in net.parameters()),
                      before=memory(model), mask=list(mask.shape) if mask is not None else None)
        if _last_trial is not None and not _last_trial["finished"]:
            report["previous_interruption"] = {k: _last_trial[k] for k in ("trial", "forwards")}
        _last_trial = net._gnm_trial = report
        return (model,)


class GNMProbeEnd:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "samples": ("LATENT",), "release": ("BOOLEAN",)}}

    CATEGORY = "GNM tests only"
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "run"
    OUTPUT_NODE = True

    @staticmethod
    def run(model, samples, release):
        device = cuda_device()
        state = model.model.diffusion_model._gnm_trial
        value = samples["samples"]
        if not state["forwards"] or not torch.isfinite(value).all().item():
            raise RuntimeError("Missing native forward pass or nonfinite latent")
        state.update(after_sampling=memory(model), latent_shape=list(value.shape), release=release)
        if release:
            mm.unload_model_and_clones(model)
            mm.soft_empty_cache(force=True)
            state["offloaded"] = memory(model)
            probe = torch.empty(64 * 2**20, device=device, dtype=torch.uint8)
            probe.fill_(37)
            if probe[-1].item() != 37:
                raise RuntimeError("CUDA allocation check failed")
            state["reallocated_bytes"] = probe.numel()
            state["during_reallocation"] = memory(model)
            del probe
            mm.soft_empty_cache(force=True)
            state["post_release"] = memory(model)
        state["finished"] = True
        return {"ui": {"text": [json.dumps(state, allow_nan=False)]}, "result": (samples,)}


NODE_CLASS_MAPPINGS = {node.__name__: node for node in (GNMProbeUNet, GNMProbeBegin, GNMProbeEnd)}

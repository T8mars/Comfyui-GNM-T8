"""Small CPU-only smoke-test model, only copied to an isolated --mixed queue.

This deliberately uses random weights. Its sole purpose is checking a real
ComfyUI sampler, GNM mask and model-manager interactions without a checkpoint.
"""

import torch

import comfy.model_patcher
import comfy.supported_models_base


class SmokeConfig(comfy.supported_models_base.BASE):
    unet_extra_config = {"num_heads": 1, "num_head_channels": -1}


class GNMSmokeUNet:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    CATEGORY = "Testing only"
    RETURN_TYPES = ("MODEL", "CONDITIONING")
    FUNCTION = "run"

    @staticmethod
    def run():
        cpu = torch.device("cpu")
        config = SmokeConfig(dict(
            image_size=16, in_channels=4, out_channels=4, model_channels=32,
            num_res_blocks=[1, 1], channel_mult=[1, 2], use_spatial_transformer=True,
            transformer_depth=[0, 0], transformer_depth_output=[0] * 4,
            transformer_depth_middle=1, context_dim=32, dtype=torch.float32,
        ))
        model = config.get_model({}, device=cpu)
        generator = torch.Generator(device=cpu).manual_seed(18)
        with torch.no_grad():
            for name, param in model.diffusion_model.named_parameters():
                if param.ndim > 1:
                    param.normal_(0, .01, generator=generator)
                elif name.endswith("weight"):
                    param.fill_(1)
                else:
                    param.zero_()
        patch = comfy.model_patcher.ModelPatcher(model, load_device=cpu, offload_device=cpu)
        return patch, [[torch.zeros(1, 1, 32, device=cpu), {}]]


NODE_CLASS_MAPPINGS = {"GNMSmokeUNet": GNMSmokeUNet}

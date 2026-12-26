"""Tiny seeded CPU VAE, installed only in the disposable compatibility host."""
import torch
import comfy.sd


class SmokeVAE:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{}}

    CATEGORY='Testing only'
    FUNCTION='make'
    RETURN_TYPES=('VAE',)

    @staticmethod
    def make():
        cpu=torch.device('cpu')
        params=dict(embed_dim=4, ddconfig=dict(double_z=True,z_channels=4,
            resolution=128,in_channels=3,out_ch=3,ch=32,ch_mult=[1,1,2,2],
            num_res_blocks=1,attn_resolutions=[],dropout=0.))
        reference=comfy.sd.AutoencoderKL(**params)
        gen=torch.Generator(device=cpu).manual_seed(731)
        with torch.no_grad():
            state=reference.state_dict()
            for key,value in state.items():
                if value.ndim>=2:
                    value.normal_(0.,.025,generator=gen)
                elif key.endswith('weight'):
                    value.fill_(1.)
                else:
                    value.zero_()
        model=comfy.sd.VAE(sd=state,device=cpu,dtype=torch.float32,config={'params':params})
        return (model,)


NODE_CLASS_MAPPINGS={'AcceptanceSmokeVAE':SmokeVAE}

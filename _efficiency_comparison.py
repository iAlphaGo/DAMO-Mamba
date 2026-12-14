import argparse
import json
import os
import sys
import traceback

import torch
import torch.nn as nn

ROOT = '/root/autodl-tmp'
DEVICE = torch.device('cuda:0')


def activate(repo):
    path = os.path.join(ROOT, repo)
    os.chdir(path)
    sys.path.insert(0, path)


def build(name):
    x = torch.randn(1, 3, 256, 256, device=DEVICE)
    if name == 'DAGMamba':
        activate('DAGMamba')
        from model import DAGMamba
        model = DAGMamba(base_dim=24, mamba_layers=4, scan_strategy_name='adaptive', num_orientations=4)
        return model, (x,), lambda: model(x), 1
    if name == 'DWNet':
        activate('Deep-WaveNet-Underwater-Image-Restoration')
        from uie_uieb.models import CC_Module
        model = CC_Module()
        ckpt = torch.load('uie_uieb/ckpts/netG_295.pt', map_location='cpu')
        model.load_state_dict(ckpt['model_state_dict'])
        return model, (x,), lambda: model(x), 1
    if name == 'U-Shape':
        activate('U-shape_Transformer_for_Underwater_Image_Enhancement')
        from net.Ushape_Trans import Generator
        model = Generator()
        return model, (x,), lambda: model(x), 1
    if name == 'DM-Water':
        activate('DM_underwater')
        import model as Model
        from core.logger import dict_to_nonedict
        with open('config/underwater.json') as f:
            opt = json.loads(''.join(line.split('//')[0] + '\n' for line in f))
        opt['phase'] = 'val'
        opt['gpu_ids'] = [0]
        opt['path']['resume_state'] = os.path.abspath('experiments_supervised/I950000_E3369')
        opt = dict_to_nonedict(opt)
        diffusion = Model.create_model(opt)
        diffusion.set_new_noise_schedule(opt['model']['beta_schedule']['val'], schedule_phase='val')
        net = diffusion.netG
        denoiser = net.denoise_fn
        t = torch.full((1,), 1000, device=DEVICE, dtype=torch.long)
        xd = torch.randn(1, 6, 256, 256, device=DEVICE)
        data = {'SR': x, 'style': x, 'HR': x}
        def sample():
            diffusion.feed_data(data)
            return net.super_resolution(diffusion.data, continous=False)
        return denoiser, (xd, t), sample, 10
    if name == 'Spectroformer':
        activate('Spectroformer')
        model = torch.load('checkpoints/best.pth', map_location='cpu')
        return model, (x,), lambda: model(x), 1
    if name == 'CE-VAE':
        activate('ce-vae-underwater-image-enhancement')
        import types
        lightning = types.ModuleType('lightning')
        lightning_pytorch = types.ModuleType('lightning.pytorch')
        lightning_utilities = types.ModuleType('lightning.pytorch.utilities')
        rank_zero = types.ModuleType('lightning.pytorch.utilities.rank_zero')
        rank_zero.rank_zero_only = lambda fn: fn
        sys.modules['lightning'] = lightning
        sys.modules['lightning.pytorch'] = lightning_pytorch
        sys.modules['lightning.pytorch.utilities'] = lightning_utilities
        sys.modules['lightning.pytorch.utilities.rank_zero'] = rank_zero
        from src.modules.autoencoder import Encoder, Decoder
        from src.modules.capsules import PrimaryCaps, DigitCaps
        ddconfig = {
            'double_z': False, 'z_channels': 256, 'resolution': 256,
            'in_channels': 3, 'out_ch': 3, 'ch': 128,
            'ch_mult': [1, 1, 2, 2, 4], 'num_res_blocks': 2,
            'attn_resolutions': [16], 'dropout': 0.0,
        }
        embed_dim = 256
        class CEVAEInference(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = Encoder(**ddconfig)
                self.primary = PrimaryCaps()
                self.digitcaps = DigitCaps(ddconfig['z_channels'])
                self.decoder = Decoder(**ddconfig)
                self.quant_conv = nn.Conv2d(ddconfig['z_channels'], embed_dim, 1)
                self.post_quant_conv = nn.Conv2d(embed_dim, ddconfig['z_channels'], 1)
            def forward(self, x):
                enc = self.encoder(x)
                primary = self.primary(enc)
                _, quant = self.digitcaps(primary)
                quant = self.quant_conv(quant)
                return self.decoder(enc, self.post_quant_conv(quant))
        model = CEVAEInference()
        return model, (x,), lambda: model(x), 1
    if name == 'Phaseformer':
        activate('Phaseformer')
        model = torch.load('checkpoints/UIEB/best.pth', map_location='cpu')
        return model, (x,), lambda: model(x), 1
    if name == 'SS-UIE':
        activate('SS-UIE')
        from net.model import SS_UIE_model
        model = SS_UIE_model(in_channels=3, channels=16, num_resblock=4, num_memblock=4)
        return model, (x,), lambda: model(x), 1
    if name == 'MGARIF-Net':
        activate('MGARIF-Net')
        from BE_net import FDCE_Full_Net
        model = FDCE_Full_Net(base=32, T=4)
        return model, (x,), lambda: model(x), 1
    if name == 'MRU-Mamba':
        activate('MRUMamba')
        import importlib.util
        spec = importlib.util.spec_from_file_location('mrumamba_standalone', os.path.abspath('model/MRUMamba/MRUMamba.py'))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = module.MRUMamba()
        mask = torch.ones(1, 1, 256, 256, device=DEVICE)
        return model, (x, mask), lambda: model(x, mask), 1
    if name == 'PMGMamba':
        activate('PMGMamba')
        from models.pmgmamba import PMGMamba
        model = PMGMamba()
        depth = torch.randn(1, 1, 256, 256, device=DEVICE)
        gradient = torch.randn(1, 1, 256, 256, device=DEVICE)
        return model, (x, depth, gradient), lambda: model(x, depth, gradient), 1
    raise ValueError(name)


def manual_macs(model, args):
    total = [0]
    hooks = []
    def conv2d(m, inp, out):
        total[0] += (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1] * m.out_channels * out.shape[0] * out.shape[2] * out.shape[3]
    def convt2d(m, inp, out):
        x = inp[0]
        total[0] += (m.out_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1] * m.in_channels * x.shape[0] * x.shape[2] * x.shape[3]
    def conv1d(m, inp, out):
        total[0] += (m.in_channels // m.groups) * m.kernel_size[0] * m.out_channels * out.shape[0] * out.shape[2]
    def linear(m, inp, out):
        total[0] += m.in_features * m.out_features * (inp[0].numel() // m.in_features)
    for module in model.modules():
        if isinstance(module, nn.ConvTranspose2d):
            hooks.append(module.register_forward_hook(convt2d))
        elif isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(conv2d))
        elif isinstance(module, nn.Conv1d):
            hooks.append(module.register_forward_hook(conv1d))
        elif isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(linear))
    try:
        with torch.no_grad():
            model(*args)
    finally:
        for hook in hooks:
            hook.remove()
    return total[0]


def cuda_time(fn, warmup, runs):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    with torch.no_grad():
        for _ in range(runs):
            fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 1000.0 / runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--runs', type=int, default=100)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = True
    model, profile_args, infer_fn, sampling_steps = build(args.model)
    model = model.to(DEVICE).eval()
    params = sum(p.numel() for p in model.parameters())
    manual = manual_macs(model, profile_args)
    seconds = cuda_time(infer_fn, args.warmup, args.runs)
    result = {
        'model': args.model,
        'gpu': torch.cuda.get_device_name(0),
        'input': '1x3x256x256',
        'dtype': 'FP32',
        'params': params,
        'params_m': params / 1e6,
        'macs_g': manual / 1e9,
        'sampling_steps': sampling_steps,
        'full_inference_macs_g': manual * sampling_steps / 1e9,
        'time_s': seconds,
        'warmup': args.warmup,
        'runs': args.runs,
    }
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)

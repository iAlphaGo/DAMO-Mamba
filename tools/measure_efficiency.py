import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMPARISON_ROOT = Path(
    os.environ.get('DAMO_COMPARISON_ROOT', str(PROJECT_ROOT.parent))
)
DEVICE = torch.device('cuda:0')
METHODS = [
    'DAMO-Mamba', 'DWNet', 'U-Shape', 'DM-Water', 'Spectroformer',
    'CE-VAE', 'Phaseformer', 'SS-UIE', 'MGARIF-Net', 'MRU-Mamba', 'PMGMamba',
]


def activate(repo):
    path = PROJECT_ROOT if repo == 'DAMO-Mamba' else COMPARISON_ROOT / repo
    os.chdir(path)
    sys.path.insert(0, str(path))


def build(name):
    x = torch.randn(1, 3, 256, 256, device=DEVICE)
    if name == 'DAMO-Mamba':
        activate('DAMO-Mamba')
        from damo_mamba import DAMOMamba
        model = DAMOMamba(base_dim=24, mamba_layers=4, num_orientations=4)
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
        with open('config/underwater.json') as file:
            opt = json.loads(''.join(line.split('//')[0] + '\n' for line in file))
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
        from src.modules.autoencoder import Decoder, Encoder
        from src.modules.capsules import DigitCaps, PrimaryCaps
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
        spec = importlib.util.spec_from_file_location(
            'mrumamba_standalone', os.path.abspath('model/MRUMamba/MRUMamba.py')
        )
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

    def conv2d(module, inp, out):
        total[0] += ((module.in_channels // module.groups)
                     * module.kernel_size[0] * module.kernel_size[1]
                     * module.out_channels * out.shape[0] * out.shape[2] * out.shape[3])

    def convt2d(module, inp, out):
        x = inp[0]
        total[0] += ((module.out_channels // module.groups)
                     * module.kernel_size[0] * module.kernel_size[1]
                     * module.in_channels * x.shape[0] * x.shape[2] * x.shape[3])

    def conv1d(module, inp, out):
        total[0] += ((module.in_channels // module.groups) * module.kernel_size[0]
                     * module.out_channels * out.shape[0] * out.shape[2])

    def linear(module, inp, out):
        total[0] += module.in_features * module.out_features * (inp[0].numel() // module.in_features)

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


def measure(model_name, warmup, runs):
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = True
    model, profile_args, infer_fn, sampling_steps = build(model_name)
    model = model.to(DEVICE).eval()
    params = sum(parameter.numel() for parameter in model.parameters())
    manual = manual_macs(model, profile_args)
    seconds = cuda_time(infer_fn, warmup, runs)
    return {
        'model': model_name,
        'gpu': torch.cuda.get_device_name(0),
        'input': '1x3x256x256',
        'dtype': 'FP32',
        'params': params,
        'params_m': params / 1e6,
        'macs_g': manual / 1e9,
        'sampling_steps': sampling_steps,
        'full_inference_macs_g': manual * sampling_steps / 1e9,
        'time_s': seconds,
        'warmup': warmup,
        'runs': runs,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=['DAMO-Mamba'])
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--runs', type=int, default=100)
    parser.add_argument('--out_dir', default=str(PROJECT_ROOT / 'outputs' / 'efficiency'))
    parser.add_argument('--model', choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument('--out', help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.model:
        result = measure(args.model, args.warmup, args.runs)
        text = json.dumps(result, indent=2)
        if args.out:
            output = Path(args.out)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(text)
        print(text)
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for method in args.methods:
        output = out_dir / f'efficiency_{method}.json'
        subprocess.run(
            [
                sys.executable, str(Path(__file__).resolve()),
                '--model', method, '--out', str(output),
                '--warmup', str(args.warmup), '--runs', str(args.runs),
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)

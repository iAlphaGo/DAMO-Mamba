import os
import sys
import json
import time
from datetime import datetime

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT = '/root/autodl-tmp/DAGMamba'
sys.path.insert(0, PROJECT)
os.chdir(PROJECT)

from model import DAGMamba
from uiqm_uciqe_metrics import compute_uiqm, compute_uism, compute_uciqe

SRC = os.path.join(PROJECT, '动机图原图.png')
OUT_ROOT = os.path.join(PROJECT, 'outputs', 'motivation_results')
STAMP = datetime.now().strftime('%Y%m%d_%H%M%S')
OUT_DIR = os.path.join(OUT_ROOT, STAMP)

WEIGHTS = {
    'UIEB': os.path.join(PROJECT, 'outputs/checkpoints/20261016_160537/netG_160.pt'),
    'LSUI': os.path.join(PROJECT, 'outputs/checkpoints/20261119_230814/netG_100.pt'),
}

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def read_rgb(path):
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw.ndim == 3 and raw.shape[2] == 4:
        alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
        rgb = raw[:, :, :3].astype(np.float32)
        rgb = rgb * alpha + 255.0 * (1.0 - alpha)
        raw = np.clip(rgb, 0, 255).astype(np.uint8)
    return cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)


def pad_to_multiple(arr, m=4):
    h, w = arr.shape[:2]
    ph = (m - h % m) % m
    pw = (m - w % m) % m
    if ph or pw:
        arr = cv2.copyMakeBorder(arr, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
    return arr, (h, w)


def run_model(model, img):
    img_p, (h, w) = pad_to_multiple(img, 4)
    x = torch.from_numpy(np.ascontiguousarray(img_p.transpose(2, 0, 1))[None]).float().to(device)
    with torch.no_grad():
        model(x)
    torch.cuda.synchronize()
    start = time.time()
    with torch.no_grad():
        out, _ = model(x)
    torch.cuda.synchronize()
    elapsed = time.time() - start
    out = out.clamp(0, 1)[0].cpu().numpy().transpose(1, 2, 0)
    out = (out[:h, :w] * 255.0).round().astype(np.uint8)
    return out, elapsed


def metrics(img_uint8):
    f = img_uint8.astype(np.float32) / 255.0
    return {
        'UIQM': round(float(compute_uiqm(img_uint8)), 4),
        'UISM': round(float(compute_uism(img_uint8)), 4),
        'UCIQE': round(float(compute_uciqe(torch.from_numpy(f.transpose(2, 0, 1))[None].float())), 4),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    base = read_rgb(SRC)
    h, w = base.shape[:2]
    base_f = base.astype(np.float32) / 255.0

    results = {}
    enhanced = {}
    for name, ckpt_path in WEIGHTS.items():
        model = DAGMamba(base_dim=24, mamba_layers=4,
                         scan_strategy_name='adaptive', num_orientations=4)
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        state = ckpt.get('model_state_dict', ckpt)
        missing, unexpected = model.load_state_dict(state, strict=False)
        model.eval().to(device)
        out, elapsed = run_model(model, base_f)
        enhanced[name] = out
        cv2.imwrite(os.path.join(OUT_DIR, f'{name}_enhanced.png'),
                    cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
        results[name] = {
            'checkpoint': ckpt_path,
            'epoch': ckpt.get('epoch', None),
            'input_size': [h, w],
            'inference_seconds': round(elapsed, 4),
            'load_missing_keys': len(missing),
            'load_unexpected_keys': len(unexpected),
            **metrics(out),
        }
        del model
        torch.cuda.empty_cache()

    cv2.imwrite(os.path.join(OUT_DIR, 'input.png'), cv2.cvtColor(base, cv2.COLOR_RGB2BGR))

    cols = [('Input', base), ('UIEB', enhanced['UIEB']), ('LSUI', enhanced['LSUI'])]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), dpi=200)
    for ax, (title, im) in zip(axes, cols):
        ax.imshow(im)
        ax.set_title(title, fontsize=13)
        ax.axis('off')
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'comparison.png'), bbox_inches='tight')
    plt.close(fig)

    results['input_image'] = SRC
    results['input_metrics'] = metrics(base)
    with open(os.path.join(OUT_DIR, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(json.dumps(results, ensure_ascii=False, indent=2))
    print('SAVED_TO', OUT_DIR)


if __name__ == '__main__':
    main()

"""评估 checkpoint，并输出增强图、对比图和六项/三项指标。"""

import argparse
import csv
import json
import os
from glob import glob
from os.path import basename, join
from pathlib import Path

import lpips as _lpips
import numpy as np
import torch
from PIL import Image

from damo_mamba import DAMOMamba
from damo_mamba.metrics import (
    calculate_psnr,
    calculate_ssim,
    compute_uciqe,
    compute_uiqm_uism,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATASETS_ROOT = os.environ.get('DAMO_DATASETS_ROOT', str(PROJECT_ROOT / 'datasets'))
IM_RES = (256, 256)


def load_img(path, device):
    img = Image.open(path).convert('RGB').resize(IM_RES)
    return torch.from_numpy(np.array(img) / 255.0).permute(2, 0, 1).unsqueeze(0).float().to(device)


def save_triplet(inp_t, pred_t, gt_t, path):
    def to_pil(tensor):
        return Image.fromarray(
            (tensor[0].detach().cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        )

    w, h = IM_RES
    panel = Image.new('RGB', (w * 3 + 8, h), color=(255, 255, 255))
    panel.paste(to_pil(inp_t), (0, 0))
    panel.paste(to_pil(pred_t), (w + 4, 0))
    panel.paste(to_pil(gt_t), (2 * w + 8, 0))
    panel.save(path)


def main(model_builder=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', required=True, help='checkpoint 路径')
    parser.add_argument('--out_dir', required=True, help='结果输出目录')
    parser.add_argument('--dataset', default='LSUI', choices=['LSUI', 'UIEB'])
    parser.add_argument('--test_inp', default=None, help='覆盖测试输入目录')
    parser.add_argument('--test_gt', default=None, help='覆盖测试参考目录')
    parser.add_argument('--nr', action='store_true', help='无参考模式：只算 UIQM/UISM/UCIQE')
    args = parser.parse_args()
    if not args.nr:
        ds_test = join(DATASETS_ROOT, args.dataset, 'test')
        args.test_inp = args.test_inp or join(ds_test, 'raw')
        args.test_gt = args.test_gt or join(ds_test, 'gt')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(join(args.out_dir, 'enhanced'), exist_ok=True)
    if not args.nr:
        os.makedirs(join(args.out_dir, 'compare'), exist_ok=True)

    if model_builder is None:
        model_builder = lambda: DAMOMamba(
            base_dim=24, mamba_layers=4, num_orientations=4
        )
    net = model_builder().to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    net.load_state_dict(ckpt['model_state_dict'])
    net.eval()
    print(f'[LOAD] {args.ckpt} (epoch {ckpt.get("epoch", "?")})')
    print(f'[DATA] inp={args.test_inp}' + ('' if args.nr else f' gt={args.test_gt}'))

    lpips_fn = None
    if not args.nr:
        lpips_fn = _lpips.LPIPS(net='vgg', verbose=False).to(device).eval()

    inp_paths = sorted(glob(join(args.test_inp, '*.*')))
    gt_paths = {}
    if not args.nr:
        gt_paths = {
            basename(path).split('.')[0]: path
            for path in sorted(glob(join(args.test_gt, '*.*')))
        }

    rows = []
    with torch.no_grad():
        for inp_p in inp_paths:
            name = basename(inp_p).split('.')[0]
            if not args.nr and name not in gt_paths:
                continue

            inp_t = load_img(inp_p, device)
            gt_t = load_img(gt_paths[name], device) if not args.nr else None
            pred_t, _ = net(inp_t)
            pred_t = torch.clamp(pred_t, 0.0, 1.0)

            row = {'name': name}
            if not args.nr:
                pred_u8 = (pred_t[0].cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                gt_u8 = (gt_t[0].cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                row['psnr'] = calculate_psnr(pred_u8, gt_u8)
                row['ssim'] = calculate_ssim(pred_u8, gt_u8)
                row['lpips'] = float(lpips_fn(pred_t * 2 - 1, gt_t * 2 - 1).item())

            row['uiqm'], row['uism'] = compute_uiqm_uism(pred_t[0].float())
            row['uciqe'] = compute_uciqe(pred_t[0].float())
            Image.fromarray(
                (pred_t[0].cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            ).save(join(args.out_dir, 'enhanced', f'{name}.png'))
            if not args.nr:
                save_triplet(inp_t, pred_t, gt_t, join(args.out_dir, 'compare', f'{name}.png'))

            rows.append(row)
            if args.nr:
                print(f'[{name}] UIQM={row["uiqm"]:.4f} UISM={row["uism"]:.4f} UCIQE={row["uciqe"]:.4f}')
            else:
                print(f'[{name}] PSNR={row["psnr"]:.3f} SSIM={row["ssim"]:.4f} LPIPS={row["lpips"]:.4f} '
                      f'UIQM={row["uiqm"]:.4f} UISM={row["uism"]:.4f} UCIQE={row["uciqe"]:.4f}')

    fields = ['name'] + ([] if args.nr else ['psnr', 'ssim', 'lpips']) + ['uiqm', 'uism', 'uciqe']
    with open(join(args.out_dir, 'metrics.csv'), 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    mean = {key: float(np.mean([row[key] for row in rows])) for key in fields if key != 'name'}
    summary = {
        'checkpoint': args.ckpt,
        'epoch': int(ckpt.get('epoch', -1)),
        'dataset': args.test_inp,
        'num_images': len(rows),
        'image_size': list(IM_RES),
        'mean_metrics': mean,
    }
    with open(join(args.out_dir, 'summary.json'), 'w') as file:
        json.dump(summary, file, indent=2)

    print('\n===== 测试集均值 =====')
    if args.nr:
        print(f'N={len(rows)}  UIQM={mean["uiqm"]:.4f}  UISM={mean["uism"]:.4f}  UCIQE={mean["uciqe"]:.4f}')
    else:
        print(f'N={len(rows)}  PSNR={mean["psnr"]:.3f}  SSIM={mean["ssim"]:.4f}  '
              f'LPIPS={mean["lpips"]:.4f}  UIQM={mean["uiqm"]:.4f}  UISM={mean["uism"]:.4f}  UCIQE={mean["uciqe"]:.4f}')
    print(f'结果目录：{args.out_dir}')
    return summary


if __name__ == '__main__':
    main()

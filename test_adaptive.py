"""在测试集上评估指定 checkpoint，输出增强图、对比图与指标。

用法：
    python test_adaptive.py --ckpt <权重路径> --out_dir <输出目录>
    python test_adaptive.py --ckpt <权重路径> --out_dir <输出目录> --nr \
        --test_inp /root/autodl-tmp/DAGMamba/datasets/C60/raw      # 无参考数据集

输出目录结构：
    enhanced/     增强后的图像
    compare/      输入 | 增强 | 参考 三联对比图（仅参考数据集）
    metrics.csv   逐图指标
    summary.json  均值指标 + 配置
"""

import argparse
import csv
import json
import os
from glob import glob
from os.path import basename, join

import numpy as np
import torch
from PIL import Image

import lpips as _lpips
from model import DAGMamba
from uiqm_uciqe_metrics import compute_uciqe, compute_uiqm_uism
from utilities import calculate_psnr, calculate_ssim

IM_RES = (256, 256)


def load_img(path, device):
    """读取一张图，缩放到 256x256，返回 [1,3,H,W] 的 float 张量。"""
    img = Image.open(path).convert('RGB').resize(IM_RES)
    return torch.from_numpy(np.array(img) / 255.0).permute(2, 0, 1).unsqueeze(0).float().to(device)


def save_triplet(inp_t, pred_t, gt_t, path):
    """保存 输入 | 增强 | 参考 三联对比图。"""
    def to_pil(t):
        return Image.fromarray((t[0].detach().cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8))

    w, h = IM_RES
    panel = Image.new('RGB', (w * 3 + 8, h), color=(255, 255, 255))
    panel.paste(to_pil(inp_t), (0, 0))
    panel.paste(to_pil(pred_t), (w + 4, 0))
    panel.paste(to_pil(gt_t), (2 * w + 8, 0))
    panel.save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', required=True, help='checkpoint 路径')
    parser.add_argument('--out_dir', required=True, help='结果输出目录')
    parser.add_argument('--dataset', default='LSUI', choices=['LSUI', 'UIEB'], help='默认评估 datasets/<dataset>/test')
    parser.add_argument('--test_inp', default=None, help='覆盖测试输入目录')
    parser.add_argument('--test_gt', default=None, help='覆盖测试参考目录')
    parser.add_argument('--nr', action='store_true', help='无参考模式：只算 UIQM/UISM/UCIQE')
    args = parser.parse_args()
    if not args.nr:
        ds_test = f'/root/autodl-tmp/DAGMamba/datasets/{args.dataset}/test'
        args.test_inp = args.test_inp or join(ds_test, 'raw')
        args.test_gt = args.test_gt or join(ds_test, 'gt')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(join(args.out_dir, 'enhanced'), exist_ok=True)
    if not args.nr:
        os.makedirs(join(args.out_dir, 'compare'), exist_ok=True)

    # 模型结构需与训练时完全一致
    net = DAGMamba(base_dim=24, mamba_layers=4, scan_strategy_name='adaptive', num_orientations=4).to(device)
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
        gt_paths = {basename(p).split('.')[0]: p for p in sorted(glob(join(args.test_gt, '*.*')))}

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
    with open(join(args.out_dir, 'metrics.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    mean = {k: float(np.mean([r[k] for r in rows])) for k in fields if k != 'name'}
    summary = {
        'checkpoint': args.ckpt,
        'epoch': int(ckpt.get('epoch', -1)),
        'dataset': args.test_inp,
        'num_images': len(rows),
        'image_size': list(IM_RES),
        'mean_metrics': mean,
    }
    with open(join(args.out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print('\n===== 测试集均值 =====')
    if args.nr:
        print(f'N={len(rows)}  UIQM={mean["uiqm"]:.4f}  UISM={mean["uism"]:.4f}  UCIQE={mean["uciqe"]:.4f}')
    else:
        print(f'N={len(rows)}  PSNR={mean["psnr"]:.3f}  SSIM={mean["ssim"]:.4f}  '
              f'LPIPS={mean["lpips"]:.4f}  UIQM={mean["uiqm"]:.4f}  UISM={mean["uism"]:.4f}  UCIQE={mean["uciqe"]:.4f}')
    print(f'结果目录：{args.out_dir}')


if __name__ == '__main__':
    main()

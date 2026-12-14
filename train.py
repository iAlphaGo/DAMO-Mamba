from __future__ import absolute_import, division, print_function

import argparse
import os
import sys
import time
import re
import math

import numpy as np
import cv2
from PIL import Image
from glob import glob
from os.path import join, basename

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader
from torch.autograd import Variable

from options import opt, device
import dataset as dataset
from misc import *
from vgg import *
from model import DAGMamba
from ssim import *
from SWD import *
from tensorboardX import SummaryWriter
from utilities import calculate_psnr as cpu_psnr, calculate_ssim as cpu_ssim
from uiqm_uciqe_metrics import compute_uiqm_uism, compute_uciqe
import lpips as _lpips

# ------------------------------
# Helpers
# ------------------------------
def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']

def safe_check_tensor(x, name, ckpt_dir):
    """Check tensor for NaN/Inf and dump if invalid."""
    if torch.isnan(x).any() or torch.isinf(x).any():
        print(f"[ERROR] Tensor {name} contains NaN/Inf. Dumping to {ckpt_dir}")
        # torch.save({name: x.detach().cpu()}, os.path.join(ckpt_dir, f"debug_bad_{name}.pt"))
        raise RuntimeError(f"Tensor {name} has NaN/Inf")


def evaluate(netG, val_inp_dir, val_gt_dir, device, writer, epoch, lpips_fn,
             im_res=(256, 256), use_amp=True):
    """Run 6-metric validation + TensorBoard logging: PSNR/SSIM/LPIPS/UIQM/UISM/UCIQE."""
    inp_paths = sorted(glob(join(val_inp_dir, "*.*")))
    gt_paths  = sorted(glob(join(val_gt_dir,  "*.*")))
    if len(inp_paths) == 0 or len(gt_paths) == 0:
        print(f"[VAL] NO images: inp={val_inp_dir} gt={val_gt_dir}"); return

    netG.eval()
    psnrs, ssims, lpips_vals, uiqms, uisms, uciqes = [], [], [], [], [], []

    with torch.no_grad():
        for inp_p, gt_p in zip(inp_paths, gt_paths):
            if basename(inp_p).split('.')[0] != basename(gt_p).split('.')[0]:
                continue
            inp_img = Image.open(inp_p).convert('RGB').resize(im_res)
            gt_img  = Image.open(gt_p).convert('RGB').resize(im_res)
            inp_t = torch.from_numpy(np.array(inp_img)/255.0).permute(2,0,1).unsqueeze(0).float().to(device)
            gt_t  = torch.from_numpy(np.array(gt_img)/255.0).permute(2,0,1).unsqueeze(0).float().to(device)
            if use_amp:
                with torch.cuda.amp.autocast():
                    pred_t, _ = netG(inp_t)
            else:
                pred_t, _ = netG(inp_t)
            pred_t = torch.clamp(pred_t, 0.0, 1.0)

            lpips_vals.append(float(lpips_fn(pred_t*2-1, gt_t*2-1).detach().cpu()))
            uiqm_v, uism_v = compute_uiqm_uism(pred_t.float().squeeze(0))
            uiqms.append(uiqm_v)
            uisms.append(uism_v)
            uciqes.append(compute_uciqe(pred_t.float().squeeze(0)))

            pred_np = (pred_t[0].detach().cpu().permute(1,2,0).numpy()*255).astype(np.uint8)
            gt_np   = (gt_t[0].detach().cpu().permute(1,2,0).numpy()*255).astype(np.uint8)
            psnrs.append(cpu_psnr(pred_np, gt_np))
            ssims.append(cpu_ssim(pred_np, gt_np))

    m_psnr = float(np.mean(psnrs))
    m_ssim = float(np.mean(ssims))
    m_lp   = float(np.mean(lpips_vals))
    m_uiq  = float(np.mean(uiqms))
    m_uism = float(np.mean(uisms))
    m_uci  = float(np.mean(uciqes))

    print(f"[VAL ep {epoch:3d}] N={len(psnrs):2d} | PSNR={m_psnr:7.3f} "
          f"SSIM={m_ssim:.4f} LPIPS={m_lp:.4f} UIQM={m_uiq:.4f} UISM={m_uism:.4f} UCIQE={m_uci:.4f}")

    for tag, v in [('val/psnr', m_psnr), ('val/ssim', m_ssim), ('val/lpips', m_lp),
                   ('val/uiqm', m_uiq), ('val/uism', m_uism), ('val/uciqe', m_uci)]:
        writer.add_scalar(tag, v, epoch)
    writer.flush()
    netG.train()
    return m_psnr, m_ssim, m_lp, m_uiq, m_uism, m_uci


# ------------------------------
# Main
# ------------------------------
if __name__ == '__main__':
    print("Underwater Image Enhancement")

    # Model
    netG = DAGMamba(base_dim=24, mamba_layers=4, scan_strategy_name='adaptive', num_orientations=4).to(device)

    # Losses
    mse_loss = nn.MSELoss()
    vgg = Vgg16(requires_grad=False).to(device)
    ssim_loss = SSIMLoss(11)
    swd_loss_fn = SpectralWassersteinLoss(n_projections=64, use_lab=True)
    heuristic_loss_fn = nn.L1Loss()

    # Optimizer
    # optim_g = optim.AdamW(netG.parameters(), lr=5e-4, weight_decay=1e-4)
    LR = 1e-4
    optim_g = optim.AdamW(netG.parameters(), lr=LR, weight_decay=1e-4)


    # Dataset + Loader
    dataset_obj = dataset.Dataset_Load(
        data_path=opt.data_path,
        dataset_name=opt.dataset_name,
        transform=dataset.ToTensor()
    )
    batches = int(dataset_obj.len / opt.batch_size)
    dataloader = DataLoader(dataset_obj, batch_size=opt.batch_size, shuffle=True)

    # Checkpoint directory
    if not os.path.exists(opt.checkpoints_dir):
        os.makedirs(opt.checkpoints_dir)

    # Load checkpoint if available
    models_loaded = getLatestCheckpointName()
    latest_checkpoint_G = models_loaded

    if latest_checkpoint_G is None:
        start_epoch = 1
        print('No checkpoints found! Training from scratch.')
    else:
        checkpoint_g = torch.load(os.path.join(opt.checkpoints_dir, latest_checkpoint_G), weights_only=False)
        start_epoch = checkpoint_g['epoch'] + 1
        netG.load_state_dict(checkpoint_g['model_state_dict'])
        optim_g.load_state_dict(checkpoint_g['optimizer_state_dict'])
        for param_group in optim_g.param_groups:
            param_group['lr'] = LR
        print(f'Restoring model from checkpoint epoch {start_epoch}')

    # AMP support
    use_amp = False
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    # Enable anomaly detection (optional for debugging)
    enable_detect_anomaly = False
    if enable_detect_anomaly:
        torch.autograd.set_detect_anomaly(True)

    # TensorBoard writer (realtime monitoring)
    tb_dir = os.path.join(opt.log_dir, 'tensorboard')
    os.makedirs(tb_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_dir)
    global_step = (start_epoch - 1) * batches
    print(f'[TensorBoard] logdir = {tb_dir}')


    # Validation: pre-built LPIPS model + val paths
    print('[VAL] Building LPIPS (vgg) ...')
    lpips_fn = _lpips.LPIPS(net='vgg', verbose=False).to(device).eval()
    # Validation set
    val_inp_dir = opt.val_inp_dir
    val_gt_dir  = opt.val_gt_dir
    val_interval = 10
    print(f'[VAL] inp={val_inp_dir} gt={val_gt_dir} every {val_interval} epochs')

    # Training
    netG.train()

    for epoch in range(start_epoch, opt.end_epoch + 1):
        opt.total_mse_loss = 0.0
        opt.total_ssim_loss = 0.0
        opt.total_vgg_loss = 0.0
        opt.total_swd_loss = 0.0
        opt.total_G_loss = 0.0
        # opt.total_hu_loss = 0.0

        for i_batch, sample_batched in enumerate(dataloader):
            hazy_batch = sample_batched['hazy'].to(device)
            clean_batch = sample_batched['clean'].to(device)

            # Data sanity check
            safe_check_tensor(hazy_batch, "hazy_batch", opt.checkpoints_dir)
            safe_check_tensor(clean_batch, "clean_batch", opt.checkpoints_dir)
            

            optim_g.zero_grad()

            # Forward
            if use_amp:
                with torch.cuda.amp.autocast():
                    pred_batch, _ = netG(hazy_batch)
            else:
                pred_batch, _ = netG(hazy_batch)

            # Clamp outputs (assuming input range [0,1])
            pred_batch = torch.clamp(pred_batch, 0.0, 1.0)

            # Losses
            batch_mse_loss = opt.lambda_mse * mse_loss(pred_batch, clean_batch)

            safe_pred = torch.clamp(pred_batch, 0.0, 1.0)
            safe_clean = torch.clamp(clean_batch, 0.0, 1.0)

            batch_ssim_loss = opt.lambda_ssim * ssim_loss(safe_pred, safe_clean)
            batch_swd_loss = opt.lambda_swd * swd_loss_fn(safe_pred)

            clean_vgg_feats = vgg(normalize_batch(safe_clean))
            pred_vgg_feats = vgg(normalize_batch(safe_pred))
            batch_vgg_loss = opt.lambda_vgg * mse_loss(
                pred_vgg_feats.relu2_2,
                clean_vgg_feats.relu2_2 + 1e-8
            )
            # batch_hu_loss = heuristic_loss_fn(h_preds, h_targets)


            # Non-fatal: skip transient bad batches instead of crashing
            total_loss = batch_mse_loss + batch_ssim_loss + batch_swd_loss + batch_vgg_loss

            if not torch.isfinite(total_loss):
                print(f"[WARN] non-finite total_loss at ep {epoch} batch {i_batch}; skipping step")
                optim_g.zero_grad()
                continue

            # Backward
            if use_amp:
                scaler.scale(total_loss).backward()
                scaler.unscale_(optim_g)
                gn = nn.utils.clip_grad_norm_(netG.parameters(), 1.0, norm_type=2)
                if not torch.isfinite(gn):
                    print(f"[WARN] non-finite grad norm at ep {epoch} batch {i_batch}; skipping step")
                    optim_g.zero_grad()
                    scaler.update()
                    continue
                scaler.step(optim_g)
                scaler.update()
            else:
                total_loss.backward()
                gn = nn.utils.clip_grad_norm_(netG.parameters(), 1.0, norm_type=2)
                if not torch.isfinite(gn):
                    print(f"[WARN] non-finite grad norm at ep {epoch} batch {i_batch}; skipping step")
                    optim_g.zero_grad()
                    continue
                optim_g.step()

            # Logging values
            opt.batch_mse_loss = float(batch_mse_loss.detach().cpu().item())
            opt.batch_vgg_loss = float(batch_vgg_loss.detach().cpu().item())
            opt.batch_ssim_loss = float(batch_ssim_loss.detach().cpu().item())
            opt.batch_swd_loss = float(batch_swd_loss.detach().cpu().item())

            opt.total_mse_loss += opt.batch_mse_loss
            opt.total_vgg_loss += opt.batch_vgg_loss
            opt.total_ssim_loss += opt.batch_ssim_loss
            opt.total_swd_loss += opt.batch_swd_loss

            opt.batch_G_loss = opt.batch_mse_loss + opt.batch_ssim_loss + opt.batch_vgg_loss + opt.batch_swd_loss
            opt.total_G_loss += opt.batch_G_loss

            # TensorBoard: per-step scalars
            writer.add_scalar('step/mse', opt.batch_mse_loss, global_step)
            writer.add_scalar('step/ssim_loss', opt.batch_ssim_loss, global_step)
            writer.add_scalar('step/vgg', opt.batch_vgg_loss, global_step)
            writer.add_scalar('step/swd', opt.batch_swd_loss, global_step)
            writer.add_scalar('step/total', opt.batch_G_loss, global_step)
            writer.add_scalar('step/lr', get_lr(optim_g), global_step)
            global_step += 1

            print(
                f"\r Epoch : {epoch} | ({i_batch+1}/{batches}) | "
                f"mse: {opt.batch_mse_loss:.6f} | "
                f"ssim: {opt.batch_ssim_loss:.6f} | "
                f"vgg: {opt.batch_vgg_loss:.6f} | "
                f"swd: {opt.batch_swd_loss:.6f}",
                end='', flush=True
            )

        # Epoch summary
        print(
            f"\nFinished ep. {epoch}, lr = {get_lr(optim_g):.6f}, "
            f"total_mse = {opt.total_mse_loss:.6f}, "
            f"total_ssim = {opt.total_ssim_loss:.6f}, "
            f"total_vgg = {opt.total_vgg_loss:.6f}, "
            f"total_swd = {opt.total_swd_loss:.6f}"
        )

        # TensorBoard: per-epoch scalars + quality proxies
        n_batches = max(batches, 1)
        epoch_mse = opt.total_mse_loss / n_batches
        epoch_ssim_loss = opt.total_ssim_loss / n_batches
        psnr_proxy = 10.0 * math.log10(1.0 / (epoch_mse / max(opt.lambda_mse, 1e-8) + 1e-12))
        ssim_proxy = 1.0 - 2.0 * (epoch_ssim_loss / max(opt.lambda_ssim, 1e-8))

        writer.add_scalar('epoch/total_mse', opt.total_mse_loss, epoch)
        writer.add_scalar('epoch/total_ssim_loss', opt.total_ssim_loss, epoch)
        writer.add_scalar('epoch/total_vgg', opt.total_vgg_loss, epoch)
        writer.add_scalar('epoch/total_swd', opt.total_swd_loss, epoch)
        writer.add_scalar('epoch/total_G_loss', opt.total_G_loss, epoch)
        writer.add_scalar('epoch/psnr', psnr_proxy, epoch)
        writer.add_scalar('epoch/ssim', ssim_proxy, epoch)
        writer.flush()

        # Validation (every val_interval epochs)
        if epoch % val_interval == 0:
            evaluate(netG, val_inp_dir, val_gt_dir, device, writer, epoch, lpips_fn, use_amp=use_amp)

        # Save checkpoint
        torch.save({
            'epoch': epoch,
            'model_state_dict': netG.state_dict(),
            'optimizer_state_dict': optim_g.state_dict(),
            'MSE_loss': opt.total_mse_loss,
            'SSIM_loss': opt.total_ssim_loss,
            'VGG_loss': opt.total_vgg_loss,
            'SWD_loss': opt.total_swd_loss,
            'opt': opt,
            'total_loss': opt.total_G_loss
        }, os.path.join(opt.checkpoints_dir, f'netG_{epoch}.pt'))

    writer.close()

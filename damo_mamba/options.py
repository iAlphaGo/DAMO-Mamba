import argparse
import os
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_ROOT = os.environ.get('DAMO_DATASETS_ROOT', str(PROJECT_ROOT / 'datasets'))

parser = argparse.ArgumentParser()
parser.add_argument('--data_path', default=None, help='训练集目录，默认由 --dataset_name 推导')
parser.add_argument('--dataset_name', default='LSUI', choices=['UIEB', 'LSUI'])
parser.add_argument('--checkpoints_dir', default='./ckpt/')
parser.add_argument('--log_dir', default='./outputs/logs/')
parser.add_argument('--batch_size', type=int, default=5)
parser.add_argument('--learning_rate_g', type=float, default=1e-4)
parser.add_argument('--weight_decay', type=float, default=1e-4)
parser.add_argument('--end_epoch', type=int, default=201)

parser.add_argument('--batch_mse_loss', type=float, default=0.0)
parser.add_argument('--total_mse_loss', type=float, default=0.0)
parser.add_argument('--batch_vgg_loss', type=float, default=0.0)
parser.add_argument('--total_vgg_loss', type=float, default=0.0)
parser.add_argument('--batch_ssim_loss', type=float, default=0.0)
parser.add_argument('--total_ssim_loss', type=float, default=0.0)
parser.add_argument('--batch_swd_loss', type=float, default=0.0)
parser.add_argument('--total_swd_loss', type=float, default=0.0)
parser.add_argument('--batch_G_loss', type=float, default=0.0)
parser.add_argument('--total_G_loss', type=float, default=0.0)

parser.add_argument('--lambda_mse', type=float, default=1.0)
parser.add_argument('--lambda_vgg', type=float, default=0.02)
parser.add_argument('--lambda_ssim', type=float, default=0.5)
parser.add_argument('--lambda_swd', type=float, default=0.1)
parser.add_argument('--val_inp_dir', default=None)
parser.add_argument('--val_gt_dir', default=None)

opt = parser.parse_args()
dataset_root = os.path.join(DATASETS_ROOT, opt.dataset_name)
opt.data_path = opt.data_path or os.path.join(dataset_root, 'train')
opt.val_inp_dir = opt.val_inp_dir or os.path.join(dataset_root, 'val', 'raw')
opt.val_gt_dir = opt.val_gt_dir or os.path.join(dataset_root, 'val', 'gt')

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

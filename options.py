import argparse
import torch
import os

parser = argparse.ArgumentParser()

# 数据集根目录：统一布局 <root>/<Dataset>/{train,val,test}/{raw,gt}（UIEB、LSUI）
DATASETS_ROOT = '/root/autodl-tmp/DAGMamba/datasets'

parser.add_argument('--data_path', default=None, help='训练集目录，默认由 --dataset_name 推导')
parser.add_argument('--dataset_name', default='LSUI')

parser.add_argument('--checkpoints_dir', default='./ckpt/')
parser.add_argument('--log_dir', default='./outputs/logs/')
parser.add_argument('--batch_size', type=int, default=5)
parser.add_argument('--num_images', type=int, default=800)

parser.add_argument('--learning_rate_g', type=float, default=2e-04)

parser.add_argument('--end_epoch', type=int, default=201)
parser.add_argument('--img_extension', default='.png')
parser.add_argument('--image_size', type=int ,default=128)

parser.add_argument('--beta1', type=float ,default=0.5)
parser.add_argument('--beta2', type=float ,default=0.999)
parser.add_argument('--wd_g', type=float ,default=0.00005)
parser.add_argument('--wd_d', type=float ,default=0.00000)

parser.add_argument('--batch_mse_loss', type=float, default=0.0)
parser.add_argument('--total_mse_loss', type=float, default=0.0)

parser.add_argument('--batch_vgg_loss', type=float, default=0.0)
parser.add_argument('--total_vgg_loss', type=float, default=0.0)

parser.add_argument('--batch_ssim_loss', type=float, default=0.0)
parser.add_argument('--total_ssim_loss', type=float, default=0.0)

parser.add_argument('--batch_swd_loss', type=float, default=0.0)
parser.add_argument('--total_swd_loss', type=float, default=0.0)

parser.add_argument('--batch_hu_loss', type=float, default=0.0)
parser.add_argument('--total_hu_loss', type=float, default=0.0)

parser.add_argument('--batch_G_loss', type=float, default=0.0)
parser.add_argument('--total_G_loss', type=float, default=0.0)

parser.add_argument('--lambda_mse', type=float, default=1.0)
parser.add_argument('--lambda_vgg', type=float, default=0.02)
parser.add_argument('--lambda_ssim', type=float, default=0.5)
parser.add_argument('--lambda_swd', type=float, default=0.1)


parser.add_argument('--testing_epoch', type=int, default=1)
parser.add_argument('--testing_mode', default="Nat")

# 测试/验证目录：默认由 --dataset_name 推导（见文件末尾），也可用命令行显式覆盖
parser.add_argument('--testing_dir_inp', default=None)
parser.add_argument('--testing_dir_gt', default=None)
parser.add_argument('--val_inp_dir', default=None)
parser.add_argument('--val_gt_dir', default=None)

# UFO-120
# parser.add_argument('--testing_dir_inp', default="../../Dataset/UFO120/TEST/lrd/")
# parser.add_argument('--testing_dir_gt', default="../../Dataset/UFO120/TEST/hr/")

# U45
# parser.add_argument('--testing_dir_inp', default="../../Dataset/U45/")

# UCCS
# parser.add_argument('--testing_dir_inp', default="../../Dataset/UCCS/")
# C60
# parser.add_argument('--testing_dir_inp', default="../../Dataset/challenging_60/")
# SQUID
# parser.add_argument('--testing_dir_inp', default="../../Dataset/SQUID/Left/")
opt = parser.parse_args()

# 按 dataset_name 推导 train/val/test 路径（UIEB 与 LSUI 均为 raw/gt 结构）
if opt.dataset_name in ('UIEB', 'LSUI'):
    _ds = os.path.join(DATASETS_ROOT, opt.dataset_name)
    opt.data_path = opt.data_path or os.path.join(_ds, 'train')
    opt.val_inp_dir = opt.val_inp_dir or os.path.join(_ds, 'val', 'raw')
    opt.val_gt_dir = opt.val_gt_dir or os.path.join(_ds, 'val', 'gt')
    opt.testing_dir_inp = opt.testing_dir_inp or os.path.join(_ds, 'test', 'raw')
    opt.testing_dir_gt = opt.testing_dir_gt or os.path.join(_ds, 'test', 'gt')
# print(opt)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# print(device)

if not os.path.exists(opt.checkpoints_dir):
    os.makedirs(opt.checkpoints_dir)

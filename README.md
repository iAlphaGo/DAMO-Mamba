# DAMO-Mamba

水下图像增强项目，包含 DAMOMamba 主模型、四组消融实验和效率测量工具。

数据集默认位于项目根目录的 `datasets/`，采用 `UIEB` 或 `LSUI` 的 `train/val/test` 与 `raw/gt` 目录布局；可通过 `DAMO_DATASETS_ROOT` 环境变量覆盖。

```bash
# 训练（默认 base_dim=24、mamba_layers=4、num_orientations=4）
python train.py --dataset_name LSUI --checkpoints_dir outputs/checkpoints --log_dir outputs/logs

# 有参考测试：PSNR、SSIM、LPIPS、UIQM、UISM、UCIQE
python test.py --ckpt outputs/checkpoints/netG_201.pt --out_dir outputs/test_results --dataset LSUI

# 无参考测试：UIQM、UISM、UCIQE
python test.py --ckpt outputs/checkpoints/netG_201.pt --out_dir outputs/nr_results --nr --test_inp /path/to/raw

# 顺序训练并评估四个消融变体；PYTHON 可覆盖，支持断点续训
PYTHON=python bash ablations/run_all.sh

# 仅测量 DAMO-Mamba 的 MACs、推理时间和参数量
python tools/measure_efficiency.py --methods DAMO-Mamba --out_dir outputs/efficiency
```

比较方法代码默认从项目父目录读取，也可用 `DAMO_COMPARISON_ROOT` 指定。

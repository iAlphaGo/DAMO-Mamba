# DAMO-Mamba

DAMO-Mamba 是一个面向水下图像增强的轻量级模型。核心思想是在编码特征上引入**退化感知的多方向 Mamba 扫描**：由退化先验为每个像素自适应分配水平/垂直、正向/反向四个扫描方向的权重，再经结构保持融合与门控解码器重建图像。

## 目录结构

```text
DAMO-Mamba/
├── train.py                     # 训练与验证入口
├── test.py                      # 测试入口（有参考 / 无参考）
├── damo_mamba/
│   ├── model.py                 # DAMOMamba 及全部网络模块
│   ├── data.py                  # 数据集与预处理
│   ├── options.py               # 训练参数与路径配置
│   ├── checkpoint.py            # checkpoint 查找
│   ├── losses/                  # MSE 之外的结构、感知与颜色损失
│   └── metrics/                 # PSNR/SSIM 与 UIQM/UISM/UCIQE
├── ablations/
│   ├── variants.py              # 四个消融变体定义
│   ├── train.py                 # 按变体训练
│   ├── evaluate.py              # 选择最优验证权重并测试
│   └── run_all.sh               # 顺序执行全部消融实验
└── tools/
    └── measure_efficiency.py    # FLOPs、推理时间与参数量测量
```

## 环境依赖

- Python ≥ 3.9
- PyTorch ≥ 2.0（建议使用 CUDA 版本）
- 其他依赖：

```bash
pip install numpy opencv-python pillow scipy lpips tensorboardX
```

## 数据准备

数据集默认放在项目根目录的 `datasets/` 下，按数据集名称与 `raw/gt` 组织：

```text
datasets/
├── UIEB/
│   ├── train/{raw,gt}
│   ├── val/{raw,gt}
│   └── test/{raw,gt}
└── LSUI/
    ├── train/{raw,gt}
    ├── val/{raw,gt}
    └── test/{raw,gt}
```

如数据位于其他位置，可设置环境变量：

```bash
export DAMO_DATASETS_ROOT=/path/to/datasets
```

训练和测试均将图像缩放到 **256×256**。

## 训练

```bash
python train.py \
    --dataset_name UIEB \
    --checkpoints_dir outputs/checkpoints \
    --log_dir outputs/logs
```

主要默认配置：

| 参数 | 默认值 |
|---|---|
| `base_dim` / `mamba_layers` / `num_orientations` | 24 / 4 / 4 |
| `batch_size` | 5 |
| 优化器 | AdamW，lr=1e-4，weight_decay=1e-4 |
| 训练轮数 | 201 |
| 验证 | 每 10 个 epoch，计算六项指标 |
| checkpoint | 每个 epoch 保存为 `netG_<epoch>.pt` |

训练会自动从 `checkpoints_dir` 中最新的 `netG_*.pt` 续训。日志与 TensorBoard 事件写入 `--log_dir`。

## 测试

有参考数据集（UIEB / LSUI），输出 PSNR、SSIM、LPIPS、UIQM、UISM、UCIQE：

```bash
python test.py \
    --ckpt outputs/checkpoints/netG_201.pt \
    --out_dir outputs/test_results \
    --dataset UIEB
```

无参考数据集（如 C60、U45、UCCS），仅输出 UIQM、UISM、UCIQE：

```bash
python test.py \
    --ckpt outputs/checkpoints/netG_201.pt \
    --out_dir outputs/nr_results \
    --nr \
    --test_inp /path/to/raw
```

测试结果包含：

```text
<out_dir>/
├── enhanced/       # 增强图
├── compare/        # 输入 | 增强 | 参考 三联图（仅无参考模式不生成）
├── metrics.csv     # 逐图指标
└── summary.json    # 平均值与 checkpoint 信息
```

## 效率分析

仅测量本模型：

```bash
python tools/measure_efficiency.py \
    --methods DAMO-Mamba \
    --out_dir outputs/efficiency
```

统计口径：

- 输入 `1×3×256×256`，batch=1，FP32，仅前向推理。
- FLOPs 按卷积与线性层 MACs 统计，不额外乘 2。
- 推理时间使用 CUDA Event，预热 20 次、测量 100 次。
- 参数量为 `sum(p.numel())`。

若需同时测量对比方法，请将各方法仓库放在本项目同级目录，或设置：

```bash
export DAMO_COMPARISON_ROOT=/path/to/comparison/repos
```

## 消融实验

四个变体（仅 UIEB）：

| 变体 | 说明 |
|---|---|
| `A2_wo_mamba` | 移除全部 Mamba 块，保留编码器、路由、融合与解码器 |
| `A4_fixed_4dir` | 将学习的逐像素方向权重替换为固定等权 1/4 |
| `A5_wo_prior` | 将梯度能量与局部方差先验置零，保留学习路由 |
| `A6_wo_structure_fusion` | 将结构保持融合替换为直接相加 |

顺序执行全部变体：

```bash
PYTHON=python bash ablations/run_all.sh
```

脚本支持断点续训、CUDA 不可用时重试，以及按 `finish.done` 跳过已完成实验。每个变体的输出位于：

```text
ablations/outputs/<variant>/
├── checkpoints/
├── logs/
├── test_results/best_ep<epoch>/
├── selection.json     # 验证集最优 PSNR 对应的 epoch
└── finish.done
```

评估阶段按验证集最优 PSNR 选择权重，而不是固定使用最后一轮。

## 预训练权重

仓库不包含训练权重。checkpoint 为包含 `epoch` 与 `model_state_dict` 的 `.pt` 文件，使用 `--ckpt` 指定即可。加载默认模型：

```python
import torch
from damo_mamba import DAMOMamba

model = DAMOMamba(base_dim=24, mamba_layers=4, num_orientations=4)
state = torch.load('netG_201.pt', map_location='cpu')['model_state_dict']
model.load_state_dict(state, strict=True)
model.eval()
```

## 说明

- 模型前向返回 `(增强图像, path_len)`，`path_len` 为扫描序列长度，可用于日志记录。
- 训练包含 NaN/Inf 跳过与梯度裁剪，避免长序列扫描偶发的数值不稳定中断训练。
- 验证集指标同时写入 TensorBoard，便于比较不同训练轮次。
- 所有指标均使用项目内统一实现，便于与其他方法在同一口径下对比。

## 联系

如有问题或建议，欢迎在 GitHub Issues 中交流。

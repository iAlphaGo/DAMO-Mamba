import sys, torch
sys.path.insert(0, '/root/autodl-tmp/DAGMamba')
import torch.nn as nn
from model import DAGMamba

torch.manual_seed(0)
device = 'cuda'
net = DAGMamba(base_dim=24, mamba_layers=4, scan_strategy_name='adaptive',
               num_orientations=4).to(device).eval()

total = sum(p.numel() for p in net.parameters())
trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
print(f'PARAMS_TOTAL_M={total/1e6:.4f}  TRAINABLE_M={trainable/1e6:.4f}')

x = torch.randn(1, 3, 256, 256, device=device)

# ---- MACs: Conv/ConvT/Linear 手写统计（与 thop 同口径） ----
mac = {'v': 0.0}
def h_conv2d(m, i, o):
    k = m.kernel_size[0] * m.kernel_size[1]
    mac['v'] += (m.in_channels // m.groups) * k * m.out_channels * o.shape[0] * o.shape[2] * o.shape[3]
def h_convT2d(m, i, o):
    # 转置卷积：每个输入位置贡献 in_ch*(out_ch/groups)*k^2 次乘加
    k = m.kernel_size[0] * m.kernel_size[1]
    x = i[0]
    mac['v'] += (m.out_channels // m.groups) * k * m.in_channels * x.shape[0] * x.shape[2] * x.shape[3]
def h_conv1d(m, i, o):
    mac['v'] += (m.in_channels // m.groups) * m.kernel_size[0] * m.out_channels * o.shape[0] * o.shape[2]
def h_linear(m, i, o):
    mac['v'] += m.in_features * m.out_features * (i[0].numel() // m.in_features)

hs = []
for mod in net.modules():
    if isinstance(mod, nn.ConvTranspose2d): hs.append(mod.register_forward_hook(h_convT2d))
    elif isinstance(mod, nn.Conv2d): hs.append(mod.register_forward_hook(h_conv2d))
    elif isinstance(mod, nn.Conv1d): hs.append(mod.register_forward_hook(h_conv1d))
    elif isinstance(mod, nn.Linear): hs.append(mod.register_forward_hook(h_linear))

# ---- 先做一次带 hook 的前向，得到 MACs（避免与 fvcore 自带前向重复计数） ----
with torch.no_grad():
    net(x)
print(f'HOOK_MACS_G={mac["v"]/1e9:.3f}  (2x GFLOPs)={2*mac["v"]/1e9:.3f}')
for h in hs: h.remove()

# ---- fvcore 交叉验证 ----
try:
    from fvcore.nn import FlopCountAnalysis
    fca = FlopCountAnalysis(net, (x,))
    fca.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
    fv = fca.total() / 1e9
    print(f'FVCORE_G={fv:.3f}')
except Exception as e:
    print('FVCORE_FAIL', repr(e)[:150])

# ---- Time: CUDA Events, warmup 50, runs 100, batch=1 ----
WARM, RUNS = 50, 100
with torch.no_grad():
    for _ in range(WARM): net(x)
torch.cuda.synchronize()
s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
s.record()
with torch.no_grad():
    for _ in range(RUNS): net(x)
e.record(); torch.cuda.synchronize()
avg = s.elapsed_time(e) / RUNS
print(f'TIME_MS={avg:.2f}  FPS={1000/avg:.1f}')
print('GPU:', torch.cuda.get_device_name(0))

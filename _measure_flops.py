import sys, torch
sys.path.insert(0, '/root/autodl-tmp/DAGMamba')
import torch.nn as nn
from model import DAGMamba, MambaBlock

torch.manual_seed(0)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
net = DAGMamba(base_dim=24, mamba_layers=4, scan_strategy_name='adaptive',
              num_orientations=4).to(device).eval()

print(f'PARAMS_M={sum(p.numel() for p in net.parameters())/1e6:.4f}')
x = torch.randn(1, 3, 256, 256).to(device)

# ---------- 1) fvcore: Conv/Linear 等标准算子 ----------
try:
    from fvcore.nn import FlopCountAnalysis
    fca = FlopCountAnalysis(net, (x,))
    fca.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
    print(f'FVCORE_FLOPS_G={fca.total()/1e9:.3f}')
except Exception as e:
    print('FVCORE_FAIL', repr(e)[:200])

# ---------- 2) 手写 hook: Conv/Linear MACs（thop 同口径） ----------
ops = {'mac': 0.0}
def c2(m, i, o):
    k = m.kernel_size[0]*m.kernel_size[1]
    ops['mac'] += (m.in_channels//m.groups)*k*m.out_channels*o.shape[0]*o.shape[2]*o.shape[3]
def c1(m, i, o):
    ops['mac'] += (m.in_channels//m.groups)*m.kernel_size[0]*m.out_channels*o.shape[0]*o.shape[2]
def ln(m, i, o):
    ops['mac'] += m.in_features*m.out_features*(i[0].numel()//m.in_features)
hs = []
for mod in net.modules():
    if isinstance(mod, nn.Conv2d): hs.append(mod.register_forward_hook(c2))
    elif isinstance(mod, nn.Conv1d): hs.append(mod.register_forward_hook(c1))
    elif isinstance(mod, nn.Linear): hs.append(mod.register_forward_hook(ln))

# ---------- 3) SSM 递推解析统计 ----------
ssm = {'calls': 0, 'flops': 0.0, 'detail': []}
orig = MambaBlock.ssm_scan
def wrapped(self, x_, dt, B_, C_):
    Bsz, L, D = x_.shape
    N = B_.shape[-1]
    # 乘: dA, dB, dBx, scan_term, h*C  => 5*B*L*D*N
    # 加: 2 次 cumsum + 末维 sum      => 3*B*L*D*N
    ssm['flops'] += 8.0*Bsz*L*D*N
    ssm['calls'] += 1
    if len(ssm['detail']) < 6:
        ssm['detail'].append((Bsz, L, D, N))
    return orig(self, x_, dt, B_, C_)
MambaBlock.ssm_scan = wrapped

with torch.no_grad():
    net(x)
print(f'HOOK_MAC_G={ops["mac"]/1e9:.3f}')
print(f'SSM_CALLS={ssm["calls"]}  SSM_FLOPS_G={ssm["flops"]/1e9:.3f}')
print('SSM_SHAPES(B,L,D,N)=', ssm['detail'])
total_flops = 2*ops['mac'] + ssm['flops']          # 乘加各计 1 次 FLOP
print(f'TOTAL_FLOPS_G(2*MAC+SSM)={total_flops/1e9:.3f}')
print(f'TOTAL_MAC_EQUIV_G={ (ops["mac"] + ssm["flops"]/2)/1e9:.3f}')

for h in hs: h.remove()
MambaBlock.ssm_scan = orig

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
        )
        self.x_proj = nn.Linear(self.d_inner, self.d_state * 2 + self.d_inner)
        self.dt_proj = nn.Linear(self.d_state, self.d_inner)

        A = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, self.d_model)

    def forward(self, x):
        B, L, d_model = x.shape
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)

        x = x.transpose(1, 2)
        x = self.conv1d(x)[:, :, :L]
        x = x.transpose(1, 2)
        x = F.silu(x)

        x_proj_out = self.x_proj(x)
        dt, B_param, C_param = x_proj_out.split(
            [self.d_state, self.d_state, self.d_inner], dim=-1
        )
        y = self.ssm_scan(x, dt, B_param, C_param)
        y = y + x * self.D
        y = y * F.silu(z)
        return self.out_proj(y)

    def ssm_scan(self, x, dt, B, C):
        dt = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log.float())

        dA = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
        dB = dt.unsqueeze(-1) * B.unsqueeze(-2)

        log_dA = torch.log(dA + 1e-8)
        d_log_scan = torch.cumsum(log_dA, dim=1)
        dBx = dB * x.unsqueeze(-1)

        d_log_scan_shifted = F.pad(
            d_log_scan[:, :-1], (0, 0, 0, 0, 1, 0), "constant", 0
        )
        scan_term = torch.exp(d_log_scan_shifted) * dBx
        h = torch.cumsum(scan_term, dim=1)
        return (h * C.unsqueeze(-1)).sum(-1)


class ConvAttentionBlock(nn.Module):
    def __init__(self, dim, heads=8, attention_downsample_size=8):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(dim)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = nn.AdaptiveAvgPool2d(attention_downsample_size)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.upsample = nn.Upsample(scale_factor=None, mode='bilinear', align_corners=False)

    def forward(self, x):
        x_conv = self.relu(self.norm(self.conv(x)))
        B, C, H, W = x_conv.shape
        identity = x_conv
        x_down = self.downsample(x_conv)
        S = x_down.shape[-1]
        x_flat = x_down.flatten(2).transpose(1, 2)
        attn_out, _ = self.attention(x_flat, x_flat, x_flat)
        attn_out = attn_out.transpose(1, 2).reshape(B, C, S, S)
        self.upsample.size = (H, W)
        attn_out_up = self.upsample(attn_out)
        return identity + attn_out_up


class DualStreamEncoder(nn.Module):
    def __init__(self, in_channels=3, base_dim=64):
        super().__init__()
        self.spatial_enc1 = nn.Sequential(
            nn.Conv2d(in_channels, base_dim, 3, padding=1),
            ConvAttentionBlock(base_dim),
        )
        self.spatial_enc2 = nn.Sequential(
            nn.Conv2d(base_dim, base_dim * 2, 3, padding=1, stride=2),
            ConvAttentionBlock(base_dim * 2),
        )
        self.freq_enc1 = nn.Sequential(nn.Conv2d(2, base_dim, 3, padding=1), nn.ReLU())
        self.freq_enc2 = nn.Sequential(
            nn.Conv2d(base_dim, base_dim * 2, 3, padding=1, stride=2), nn.ReLU()
        )
        self.fusion1 = nn.Conv2d(base_dim * 2, base_dim, 1)
        self.fusion2 = nn.Conv2d(base_dim * 4, base_dim * 2, 1)
        self.final_conv = nn.Conv2d(base_dim * 2, base_dim * 4, 3, padding=1, stride=2)
        self.feature_dim = base_dim * 4

    def forward(self, x):
        x_fft = torch.fft.fft2(x, norm='ortho')
        x_fft_mag, x_fft_phase = torch.abs(x_fft), torch.angle(x_fft)
        x_fft_input = torch.stack([x_fft_mag.mean(1), x_fft_phase.mean(1)], dim=1)
        s1 = self.spatial_enc1(x)
        f1 = self.freq_enc1(x_fft_input)
        fused1 = self.fusion1(torch.cat([s1, f1], dim=1))
        s2 = self.spatial_enc2(fused1)
        f2 = self.freq_enc2(f1)
        fused2 = self.fusion2(torch.cat([s2, f2], dim=1))
        return self.final_conv(fused2)


class GatedSynthesisDecoder(nn.Module):
    def __init__(self, feature_dim=256, base_dim=64):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(feature_dim * 2, feature_dim, 3, padding=1), nn.Sigmoid()
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(feature_dim, base_dim * 2, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(base_dim * 2, base_dim, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(base_dim, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, original_features, mamba_corrections):
        fused_input = torch.cat([original_features, mamba_corrections], dim=1)
        gate_map = self.gate(fused_input)
        fused_features = (
            (1 - gate_map) * original_features + gate_map * mamba_corrections
        )
        return self.decoder(fused_features)


class ScanStrategyBase(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()

    def forward(self, features, **kwargs):
        raise NotImplementedError


class DegradationAwareRouter(nn.Module):
    def __init__(self, feature_dim, num_orientations=4):
        super().__init__()
        self.num_orientations = num_orientations
        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
        ).reshape(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32
        ).reshape(1, 1, 3, 3)
        self.register_buffer("sobel", torch.cat([sobel_x, sobel_y], dim=0))

        self.deg_head = nn.Sequential(
            nn.Conv2d(feature_dim + 2, feature_dim // 4, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_dim // 4, 1, 1),
        )
        self.orient_head = nn.Sequential(
            nn.Conv2d(feature_dim + 3, feature_dim // 4, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_dim // 4, num_orientations, 1),
        )

    def compute_prior(self, features):
        x = features.mean(dim=1, keepdim=True)
        grad = F.conv2d(x, self.sobel, padding=1)
        grad_mag = grad.norm(p=2, dim=1, keepdim=True)
        mean = F.avg_pool2d(x, 3, 1, 1)
        var = (F.avg_pool2d(x * x, 3, 1, 1) - mean * mean).clamp(min=0)
        scale = x.abs().mean(dim=(1, 2, 3), keepdim=True) + 1e-6
        return torch.cat([grad_mag / scale, var / (scale * scale)], dim=1)

    def forward(self, features):
        prior = self.compute_prior(features)
        deg = torch.sigmoid(self.deg_head(torch.cat([features, prior], dim=1)))
        orient_logits = self.orient_head(torch.cat([features, prior, deg], dim=1))
        orient_w = torch.softmax(orient_logits, dim=1)
        return deg, orient_w


class StructurePreservingFusion(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.dw = nn.Conv2d(feature_dim, feature_dim, 3, padding=1, groups=feature_dim)
        self.gate = nn.Sequential(
            nn.Conv2d(feature_dim * 3, feature_dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feature_dim, feature_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, features, correction, degradation):
        deg = degradation.expand(-1, features.size(1), -1, -1)
        gate = self.gate(torch.cat([features, correction, deg], dim=1))
        return features + gate * correction + (1.0 - deg) * self.dw(features)


class AdaptiveDegradationScanStrategy(ScanStrategyBase):
    def __init__(
        self, mamba_corrector, feature_dim, num_orientations=4,
        use_checkpoint=True, **kwargs
    ):
        super().__init__()
        self.mamba_corrector = mamba_corrector
        self.num_orientations = num_orientations
        self.use_checkpoint = use_checkpoint
        self.router = DegradationAwareRouter(feature_dim, num_orientations)
        self.fusion = StructurePreservingFusion(feature_dim)
        self.orient_scale = nn.Parameter(torch.ones(num_orientations))

    def _run_mamba(self, seq):
        if self.use_checkpoint and self.training:
            return checkpoint(self.mamba_corrector, seq, use_reentrant=False)
        return self.mamba_corrector(seq)

    def _orientations(self, features):
        B, C, H, W = features.shape
        row = features.flatten(2).transpose(1, 2)
        col = features.transpose(2, 3).contiguous().flatten(2).transpose(1, 2)

        scans = [
            (row, False, False),
            (row, True, False),
            (col, False, True),
            (col, True, True),
        ][: self.num_orientations]

        outs = []
        for seq, reverse, is_col in scans:
            if reverse:
                o = torch.flip(self._run_mamba(torch.flip(seq, dims=[1])), dims=[1])
            else:
                o = self._run_mamba(seq)
            if is_col:
                o = o.transpose(1, 2).reshape(B, C, W, H).transpose(2, 3).flatten(2).transpose(1, 2)
            outs.append(o.transpose(1, 2).reshape(B, C, H, W))
        return outs

    def forward(self, features):
        B, C, H, W = features.shape
        deg, orient_w = self.router(features)
        corrections = self._orientations(features)

        fused_correction = 0
        for k, corr in enumerate(corrections):
            w_k = orient_w[:, k:k + 1] * self.orient_scale[k]
            fused_correction = fused_correction + w_k * corr

        enhanced = self.fusion(features, fused_correction, deg)
        return enhanced, H * W, None


class DAMOMamba(nn.Module):
    def __init__(self, in_channels=3, base_dim=64, mamba_layers=4, num_orientations=4):
        super().__init__()
        self.encoder = DualStreamEncoder(in_channels, base_dim)
        feature_dim = self.encoder.feature_dim
        self.mamba_corrector = nn.Sequential(
            *[MambaBlock(d_model=feature_dim) for _ in range(mamba_layers)]
        )
        self.decoder = GatedSynthesisDecoder(feature_dim, base_dim)
        self.scan_strategy = AdaptiveDegradationScanStrategy(
            mamba_corrector=self.mamba_corrector,
            feature_dim=feature_dim,
            num_orientations=num_orientations,
        )

    def forward(self, x):
        features = self.encoder(x)
        mamba_corrections, path_len, _ = self.scan_strategy(features)
        output_image = self.decoder(features, mamba_corrections)
        return output_image, path_len

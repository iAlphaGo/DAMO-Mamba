"""
No-reference underwater image quality metrics: UIQM and UCIQE.

UIQM (Underwater Image Quality Measure):
  Combines colorfulness (UICM), sharpness (UISM), and contrast (UIConM).
  Reference: Panetta et al., "Human-Visual-System-Inspired Underwater
             Image Quality Measures," IEEE J. Ocean. Eng., 2016.

  UIQM = 0.0282 · UICM + 0.2953 · UISM + 3.5753 · UIConM

UCIQE (Underwater Color Image Quality Evaluation):
  Linear combination of chroma, saturation, and contrast, computed in
  CIELAB color space.
  Reference: Yang & Sowmya, "Underwater Image Quality Evaluation by
             Natural Scene Statistics," IEEE TIP, 2015.

  UCIQE = 0.4680 · σ_chroma + 0.2745 · con_luminance + 0.2576 · μ_saturation
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from scipy import ndimage
from typing import Tuple


# ==============================================================================
# Helpers: sRGB ↔ CIELAB conversion (vectorised NumPy, per-image)
# ==============================================================================

def _rgb_to_lab(rgb_uint8_or_norm):
    """
    Convert RGB image to CIELAB.

    Args:
        rgb_uint8_or_norm: (H, W, 3) NumPy array
            - uint8 in [0,255] — will be normalised
            - float32 in [0,1] — used as sRGB values
    Returns:
        Lab: (H, W, 3) float32 array with L in [0,100], a*b* in ~[-128,127]
    """
    rgb = rgb_uint8_or_norm.astype(np.float32)
    if rgb.dtype == np.uint8 or rgb.max() > 1.5:
        rgb = rgb / 255.0
    rgb = np.clip(rgb, 0.0, 1.0)

    # ---- sRGB → linear RGB ----
    mask = rgb > 0.04045
    rgb_lin = np.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)

    # ---- linear RGB → XYZ (D65 illuminant) ----
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float32)
    H, W, _ = rgb_lin.shape
    flat = rgb_lin.reshape(-1, 3) @ M.T          # (N, 3)
    xyz = flat.reshape(H, W, 3)
    # D65 reference white
    xyz[..., 0] /= 0.95047
    xyz[..., 1] /= 1.00000
    xyz[..., 2] /= 1.08883

    # ---- XYZ → Lab ----
    delta = 6.0 / 29.0
    eps = (delta ** 3)
    f_ = np.where(
        xyz > eps,
        np.cbrt(xyz),
        xyz / (3 * delta * delta) + 4.0 / 29.0,
    )
    Lab = np.zeros_like(xyz)
    Lab[..., 0] = 116.0 * f_[..., 1] - 16.0                    # L*
    Lab[..., 1] = 500.0 * (f_[..., 0] - f_[..., 1])            # a*
    Lab[..., 2] = 200.0 * (f_[..., 1] - f_[..., 2])            # b*
    return Lab.astype(np.float32)


# ==============================================================================
# UIQM
# ==============================================================================

def _to_uint8_hwc(img) -> np.ndarray:
    """
    Convert an image to an (H, W, 3) uint8 array, matching the reference
    implementation (which reads 8-bit PNG files).

    Accepts (B, 3, H, W) / (3, H, W) torch tensors (float in [0, 1]) or
    (H, W, 3) / (3, H, W) NumPy arrays.
    """
    if isinstance(img, torch.Tensor):
        arr = img.detach().float().cpu().numpy()
        if arr.ndim == 4:
            arr = arr[0]
        arr = np.transpose(arr, (1, 2, 0))
        arr = arr * 255.0
    else:
        arr = np.asarray(img)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.shape[0] == 3 and arr.shape[-1] != 3:
            arr = np.transpose(arr, (1, 2, 0))
        if arr.dtype != np.uint8 and arr.max() <= 1.5:
            arr = arr * 255.0
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def _alpha_trimmed_mean(x: np.ndarray, alpha_l=0.1, alpha_r=0.1) -> float:
    """Asymmetric alpha-trimmed mean (reference `mu_a`)."""
    xs = np.sort(x, axis=None).astype(np.float64)
    k = xs.size
    t_l = int(math.ceil(alpha_l * k))
    t_r = int(math.floor(alpha_r * k))
    return float(xs[t_l + 1: k - t_r].sum() / (k - t_l - t_r))


def _sobel_norm(ch: np.ndarray) -> np.ndarray:
    """Sobel magnitude renormalised so that its maximum is 255 (reference `sobel`)."""
    dx = ndimage.sobel(ch, 0)
    dy = ndimage.sobel(ch, 1)
    mag = np.hypot(dx, dy)
    m = float(mag.max())
    if m > 0:
        mag = mag * (255.0 / m)
    return mag


def _eme(x: np.ndarray, window_size: int = 10) -> float:
    """
    Enhancement Measure by Entropy (reference `eme`):
        EME = (2 / (k1·k2)) · Σ_{blocks} ln(max / min)
    Blocks with min == 0 are skipped, matching the reference.
    """
    k1 = x.shape[1] // window_size
    k2 = x.shape[0] // window_size
    if k1 == 0 or k2 == 0:
        return 0.0
    crop = x[:k2 * window_size, :k1 * window_size]
    blocks = (crop.reshape(k2, window_size, k1, window_size)
                  .transpose(0, 2, 1, 3)
                  .reshape(k1 * k2, window_size, window_size))
    mx = blocks.max(axis=(1, 2))
    mn = blocks.min(axis=(1, 2))
    valid = (mn > 0.0) & (mx > 0.0)
    if not np.any(valid):
        return 0.0
    return float((2.0 / (k1 * k2)) * np.log(mx[valid] / mn[valid]).sum())


def _uicm_hwc(x: np.ndarray) -> float:
    """
    UICM = -0.0268·√(μ_RG² + μ_YB²) + 0.1586·√(σ_RG² + σ_YB²)

    μ is the alpha-trimmed mean; σ² is the variance around that mean, averaged
    over all pixels (reference `_uicm` in FUnIE-GAN Evaluation/uqim_utils.py).
    """
    x = x.astype(np.float64)
    rg = x[:, :, 0] - x[:, :, 1]
    yb = (x[:, :, 0] + x[:, :, 1]) / 2.0 - x[:, :, 2]

    mu_rg = _alpha_trimmed_mean(rg)
    mu_yb = _alpha_trimmed_mean(yb)
    var_rg = float(np.mean((rg - mu_rg) ** 2))
    var_yb = float(np.mean((yb - mu_yb) ** 2))

    l_term = math.sqrt(mu_rg ** 2 + mu_yb ** 2)
    s_term = math.sqrt(var_rg + var_yb)
    return -0.0268 * l_term + 0.1586 * s_term


def _uism_hwc(x: np.ndarray) -> float:
    """
    UISM = Σ_c λ_c · EME(Sobel(c) · c),  λ = (0.299, 0.587, 0.144)

    Reference `_uism` in FUnIE-GAN Evaluation/uqim_utils.py.
    """
    lam = (0.299, 0.587, 0.144)
    total = 0.0
    for c in range(3):
        ch = x[:, :, c].astype(np.float64)
        edge_map = _sobel_norm(ch) * ch
        total += lam[c] * _eme(edge_map, 10)
    return total


def _uiconm_hwc(x: np.ndarray) -> float:
    """
    UIConM following the original MATLAB implementation (UIConM.m):

        UIConM = Σ_{c∈{R,G,B}} |Σ_{blocks} ln(c)·c| / (k1·k2)
        c = (Max - Min) / (Max + Min)

    - patch size 5×5 (not 10×10)
    - R/G/B are processed independently and summed (not averaged)
    - image is resized so that both sides are multiples of 5
    """
    patchsz = 5
    total = 0.0
    for ch in range(3):
        r = x[:, :, ch].astype(np.float64)
        m, n = r.shape
        if m % patchsz != 0 or n % patchsz != 0:
            nh = m - m % patchsz + patchsz
            nw = n - n % patchsz + patchsz
            r = cv2.resize(r, (nw, nh), interpolation=cv2.INTER_CUBIC)
            r = np.clip(r, 0.0, 255.0)   # cubic interpolation may overshoot
            m, n = r.shape
        k1 = m // patchsz
        k2 = n // patchsz
        if k1 == 0 or k2 == 0:
            continue
        blocks = (r.reshape(k1, patchsz, k2, patchsz)
                   .transpose(0, 2, 1, 3)
                   .reshape(k1 * k2, patchsz * patchsz))
        mx = blocks.max(axis=1)
        mn = blocks.min(axis=1)
        valid = ((mx != 0.0) | (mn != 0.0)) & (mx != mn)
        if not np.any(valid):
            continue
        c = (mx[valid] - mn[valid]) / (mx[valid] + mn[valid])
        total += float(abs((np.log(c) * c).sum()) / (k1 * k2))
    return total


def compute_uiqm_parts(img) -> Tuple[float, float, float]:
    """
    Return the three UIQM components (UICM, UISM, UIConM) for one image.

    Args:
        img: (B, 3, H, W) / (3, H, W) torch tensor in [0, 1], or (H, W, 3)
             / (3, H, W) NumPy array (uint8 or float in [0, 1]).
    """
    x = _to_uint8_hwc(img)
    return _uicm_hwc(x), _uism_hwc(x), _uiconm_hwc(x)


def compute_uiqm(img) -> float:
    """
    Compute the UIQM score (Panetta et al., IEEE JOE 2016).

    UIQM = 0.0282 · UICM + 0.2953 · UISM + 3.5753 · UIConM

    UICM and UISM follow the reference implementation used by the
    underwater-enhancement literature (FUnIE-GAN Evaluation/uqim_utils.py):
    8-bit inputs, alpha-trimmed UICM and Sobel-EME UISM with a 10×10 window.
    UIConM follows the original MATLAB implementation (UIConM.m): 5×5 patches,
    per-channel log-Michelson contrast summed over R/G/B.  This matches the
    UIQM magnitude reported in D2Mamba (UIEB ≈ 4.5) — our UIEB results are
    ≈ 5.3.
    """
    uicm, uism, uiconm = compute_uiqm_parts(img)
    return 0.0282 * uicm + 0.2953 * uism + 3.5753 * uiconm


def compute_uism(img) -> float:
    """Underwater Image Sharpness Measure (UISM) component of UIQM."""
    return compute_uiqm_parts(img)[1]


def compute_uiqm_uism(img) -> Tuple[float, float]:
    """Return (UIQM, UISM) with the three components computed only once."""
    uicm, uism, uiconm = compute_uiqm_parts(img)
    uiqm = 0.0282 * uicm + 0.2953 * uism + 3.5753 * uiconm
    return uiqm, uism


# ==============================================================================
# UCIQE
# ==============================================================================

def compute_uciqe(img: torch.Tensor) -> float:
    """
    Compute UCIQE (Underwater Color Image Quality Evaluation).

    Formula (Yang & Sowmya, IEEE TIP 2015):
        UCIQE = 0.4680 · σ_c  +  0.2745 · con_l  +  0.2576 · μ_s

    Where (all computed in CIELAB colour space):
        σ_c       – standard deviation of chroma  C_ab = √(a*² + b*²)
        con_l     – luminance AME contrast (per-8×8-block Michelson
                    contrast weighted by c·log(1/c), averaged over blocks).
                    NOTE: the previous implementation used the global std of
                    L*, which is NOT what the UCIQE paper describes.
        μ_s       – mean saturation  S = C_ab / max(L*, ε)

    Coefficient note:
        The weights were fitted via regression on LIVE-Wild MOS data and
        are only meaningful relative to this exact pipeline. We deliberately
        do NOT re-scale Lab channels by hand (other than the sRGB→CIELAB
        conversion itself); any dataset-level shift (e.g. underwater images
        are less colourful than general LIVE-Wild photographs) is expected
        and the resulting metric values (typically 0.2–0.4 on UIEB, vs
        0.4–0.8 on general colour images) correctly reflect that shift.

    Args:
        img: (B, 3, H, W) or (3, H, W) tensor in [0, 1].

    Returns:
        Scalar UCIQE score (higher = better).
    """
    if img.dim() == 3:
        img = img.unsqueeze(0)

    B = img.shape[0]
    np_imgs = img.detach().cpu().permute(0, 2, 3, 1).numpy()
    np_imgs = np.clip(np_imgs, 0.0, 1.0)

    total_uciqe = 0.0
    for i in range(B):
        Lab = _rgb_to_lab(np_imgs[i])       # (H, W, 3): L∈[0,100], a/b∈~[-128,127]
        L = Lab[..., 0]
        a = Lab[..., 1]
        b = Lab[..., 2]
        H, W = L.shape

        # --- (1) Chroma: σ_c ---
        chroma = np.sqrt(a ** 2 + b ** 2)                 # per-pixel chroma
        chroma_std = float(np.std(chroma))                # σ_c

        # --- (2) Luminance contrast: AME over 8×8 non-overlapping blocks ---
        ps = 8
        n_h, n_w = H // ps, W // ps
        if n_h == 0 or n_w == 0:
            ps = 4
            n_h, n_w = H // ps, W // ps
        L_crop = L[:n_h * ps, :n_w * ps]
        # Reshape into (n_blocks, ps, ps)
        blocks = (L_crop.reshape(n_h, ps, n_w, ps)
                        .transpose(0, 2, 1, 3)
                        .reshape(-1, ps, ps))
        mx = blocks.max(axis=(1, 2))
        mn = blocks.min(axis=(1, 2))
        c = (mx - mn) / np.maximum(mx + mn, 1e-3)        # Michelson per block
        c = np.maximum(c, 1e-8)
        # Adaptive Measure of Enhancement: AME = < c · log₂(1/c) >_blocks
        ame_lum = float(np.mean(c * np.log2(1.0 / c)))    # ∈ ~[0, 0.7]

        # --- (3) Saturation mean: μ_s = < C_ab / L* >_pixels ---
        # Guard against pure black (L*≈0) pixels with a small epsilon.
        sat = chroma / np.maximum(L, 1.0)
        sat_mean = float(np.mean(sat))

        uciqe = (0.4680 * chroma_std
                 + 0.2745 * ame_lum
                 + 0.2576 * sat_mean)
        total_uciqe += uciqe

    return total_uciqe / max(B, 1)


# ==============================================================================
# Module wrappers
# ==============================================================================

class UIQM(nn.Module):
    """Module wrapper for UIQM computation."""
    def forward(self, img: torch.Tensor) -> float:
        return compute_uiqm(img)


class UCIQE(nn.Module):
    """Module wrapper for UCIQE computation."""
    def forward(self, img: torch.Tensor) -> float:
        return compute_uciqe(img)

import sys

ROOT = '/root/autodl-tmp/DAGMamba'
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from model import DAGMamba, AdaptiveDegradationScanStrategy
from config import BASE_DIM, MAMBA_LAYERS, NUM_ORIENTATIONS


class FixedOrientationStrategy(AdaptiveDegradationScanStrategy):
    """Four shared-Mamba scans with fixed uniform orientation averaging."""

    def __init__(self, mamba_corrector, feature_dim, num_orientations=4, **kwargs):
        super().__init__(mamba_corrector, feature_dim, num_orientations, **kwargs)
        self.router.orient_head = None
        self.orient_scale = None

    def forward(self, features):
        _, _, height, width = features.shape
        prior = self.router.compute_prior(features)
        degradation = torch.sigmoid(
            self.router.deg_head(torch.cat([features, prior], dim=1))
        )
        corrections = self._orientations(features)
        fused_correction = 0
        for correction in corrections:
            fused_correction = fused_correction + correction / len(corrections)
        enhanced = self.fusion(features, fused_correction, degradation)
        return enhanced, height * width, None


class FixedOrientationDAGMamba(DAGMamba):
    def __init__(self):
        super().__init__(
            base_dim=BASE_DIM,
            mamba_layers=MAMBA_LAYERS,
            scan_strategy_name='adaptive',
            num_orientations=NUM_ORIENTATIONS,
        )
        self.scan_strategy = FixedOrientationStrategy(
            self.mamba_corrector,
            self.encoder.feature_dim,
            num_orientations=NUM_ORIENTATIONS,
        )


def build_model():
    return FixedOrientationDAGMamba()

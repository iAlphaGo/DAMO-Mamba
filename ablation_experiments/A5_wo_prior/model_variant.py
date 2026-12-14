import sys

ROOT = '/root/autodl-tmp/DAGMamba'
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from model import DAGMamba, AdaptiveDegradationScanStrategy, DegradationAwareRouter
from config import BASE_DIM, MAMBA_LAYERS, NUM_ORIENTATIONS


class NoPriorRouter(DegradationAwareRouter):
    """Keep the learned heads unchanged but provide no handcrafted prior information."""

    def forward(self, features):
        batch, _, height, width = features.shape
        prior = features.new_zeros(batch, 2, height, width)
        degradation = torch.sigmoid(
            self.deg_head(torch.cat([features, prior], dim=1))
        )
        orientation_logits = self.orient_head(
            torch.cat([features, prior, degradation], dim=1)
        )
        return degradation, torch.softmax(orientation_logits, dim=1)


class NoPriorStrategy(AdaptiveDegradationScanStrategy):
    def __init__(self, mamba_corrector, feature_dim, num_orientations=4, **kwargs):
        super().__init__(mamba_corrector, feature_dim, num_orientations, **kwargs)
        self.router = NoPriorRouter(feature_dim, num_orientations)


class NoPriorDAGMamba(DAGMamba):
    def __init__(self):
        super().__init__(
            base_dim=BASE_DIM,
            mamba_layers=MAMBA_LAYERS,
            scan_strategy_name='adaptive',
            num_orientations=NUM_ORIENTATIONS,
        )
        self.scan_strategy = NoPriorStrategy(
            self.mamba_corrector,
            self.encoder.feature_dim,
            num_orientations=NUM_ORIENTATIONS,
        )


def build_model():
    return NoPriorDAGMamba()

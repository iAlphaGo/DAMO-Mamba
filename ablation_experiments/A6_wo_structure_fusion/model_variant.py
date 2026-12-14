import sys

ROOT = '/root/autodl-tmp/DAGMamba'
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model import DAGMamba, AdaptiveDegradationScanStrategy
from config import BASE_DIM, MAMBA_LAYERS, NUM_ORIENTATIONS


class NoStructureFusionStrategy(AdaptiveDegradationScanStrategy):
    """Adaptive four-direction scanning followed by a plain residual correction."""

    def __init__(self, mamba_corrector, feature_dim, num_orientations=4, **kwargs):
        super().__init__(mamba_corrector, feature_dim, num_orientations, **kwargs)
        self.fusion = None

    def forward(self, features):
        _, _, height, width = features.shape
        degradation, orientation_weights = self.router(features)
        corrections = self._orientations(features)
        fused_correction = 0
        for index, correction in enumerate(corrections):
            weight = orientation_weights[:, index:index + 1] * self.orient_scale[index]
            fused_correction = fused_correction + weight * correction
        enhanced = features + fused_correction
        return enhanced, height * width, None


class NoStructureFusionDAGMamba(DAGMamba):
    def __init__(self):
        super().__init__(
            base_dim=BASE_DIM,
            mamba_layers=MAMBA_LAYERS,
            scan_strategy_name='adaptive',
            num_orientations=NUM_ORIENTATIONS,
        )
        self.scan_strategy = NoStructureFusionStrategy(
            self.mamba_corrector,
            self.encoder.feature_dim,
            num_orientations=NUM_ORIENTATIONS,
        )


def build_model():
    return NoStructureFusionDAGMamba()

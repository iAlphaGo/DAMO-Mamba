import torch

from damo_mamba.model import (
    AdaptiveDegradationScanStrategy,
    DAMOMamba,
    DegradationAwareRouter,
)

BASE_DIM = 24
NUM_ORIENTATIONS = 4
DATASET_NAME = 'UIEB'

DESCRIPTIONS = {
    'A2_wo_mamba': 'Remove all Mamba blocks; keep encoder, adaptive routing, fusion and decoder unchanged.',
    'A4_fixed_4dir': 'Replace learned per-pixel orientation weights with uniform 1/4 weights; keep degradation map and structure fusion.',
    'A5_wo_prior': 'Replace gradient-energy and local-variance priors with zeros; preserve learned routing and all other modules.',
    'A6_wo_structure_fusion': 'Replace StructurePreservingFusion with features + fused_correction; keep adaptive routing and gated decoder.',
}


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


class FixedOrientationDAMOMamba(DAMOMamba):
    def __init__(self):
        super().__init__(
            base_dim=BASE_DIM, mamba_layers=4, num_orientations=NUM_ORIENTATIONS
        )
        self.scan_strategy = FixedOrientationStrategy(
            self.mamba_corrector,
            self.encoder.feature_dim,
            num_orientations=NUM_ORIENTATIONS,
        )


class NoPriorRouter(DegradationAwareRouter):
    """Keep learned heads unchanged but provide no handcrafted prior information."""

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


class NoPriorDAMOMamba(DAMOMamba):
    def __init__(self):
        super().__init__(
            base_dim=BASE_DIM, mamba_layers=4, num_orientations=NUM_ORIENTATIONS
        )
        self.scan_strategy = NoPriorStrategy(
            self.mamba_corrector,
            self.encoder.feature_dim,
            num_orientations=NUM_ORIENTATIONS,
        )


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


class NoStructureFusionDAMOMamba(DAMOMamba):
    def __init__(self):
        super().__init__(
            base_dim=BASE_DIM, mamba_layers=4, num_orientations=NUM_ORIENTATIONS
        )
        self.scan_strategy = NoStructureFusionStrategy(
            self.mamba_corrector,
            self.encoder.feature_dim,
            num_orientations=NUM_ORIENTATIONS,
        )


def build_model(variant):
    if variant == 'A2_wo_mamba':
        return DAMOMamba(
            base_dim=BASE_DIM, mamba_layers=0, num_orientations=NUM_ORIENTATIONS
        )
    if variant == 'A4_fixed_4dir':
        return FixedOrientationDAMOMamba()
    if variant == 'A5_wo_prior':
        return NoPriorDAMOMamba()
    if variant == 'A6_wo_structure_fusion':
        return NoStructureFusionDAMOMamba()
    raise ValueError(f'Unknown ablation variant: {variant}')

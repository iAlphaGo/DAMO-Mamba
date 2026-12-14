import sys

ROOT = '/root/autodl-tmp/DAGMamba'
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model import DAGMamba
from config import BASE_DIM, MAMBA_LAYERS, NUM_ORIENTATIONS


def build_model():
    return DAGMamba(
        base_dim=BASE_DIM,
        mamba_layers=MAMBA_LAYERS,
        scan_strategy_name='adaptive',
        num_orientations=NUM_ORIENTATIONS,
    )

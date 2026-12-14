import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ablations.variants import DESCRIPTIONS, build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', required=True, choices=DESCRIPTIONS)
    args, remaining = parser.parse_known_args()

    sys.argv = [sys.argv[0], *remaining]
    sys.path.insert(0, str(ROOT))
    from train import main as train_main

    train_main(model_builder=lambda: build_model(args.variant))


if __name__ == '__main__':
    main()

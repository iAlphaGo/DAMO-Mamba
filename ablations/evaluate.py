import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ablations.variants import DATASET_NAME, DESCRIPTIONS, build_model
from test import main as test_main


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', required=True, choices=DESCRIPTIONS)
    parser.add_argument('--run_dir', required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)

    log_path = run_dir / 'logs' / 'train.log'
    text = log_path.read_text(errors='ignore')
    pattern = re.compile(r'\[VAL ep\s*(\d+)\].*?PSNR=\s*([-+]?\d+(?:\.\d+)?)')
    records = [
        {'epoch': int(match.group(1)), 'val_psnr': float(match.group(2))}
        for match in pattern.finditer(text)
    ]
    if not records:
        raise RuntimeError(f'No validation records found in {log_path}')

    best = max(records, key=lambda item: (item['val_psnr'], -item['epoch']))
    checkpoint = run_dir / 'checkpoints' / f"netG_{best['epoch']}.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    out_dir = run_dir / 'test_results' / f"best_ep{best['epoch']:03d}"
    selection = {
        'experiment': args.variant,
        'description': DESCRIPTIONS[args.variant],
        'dataset': DATASET_NAME,
        'best_epoch': best['epoch'],
        'best_val_psnr': best['val_psnr'],
        'checkpoint': str(checkpoint),
        'test_out_dir': str(out_dir),
        'num_validation_records': len(records),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'selection.json').write_text(json.dumps(selection, indent=2))

    sys.argv = [
        'test.py',
        '--ckpt', str(checkpoint),
        '--out_dir', str(out_dir),
        '--dataset', DATASET_NAME,
    ]
    test_main(model_builder=lambda: build_model(args.variant))


if __name__ == '__main__':
    main()

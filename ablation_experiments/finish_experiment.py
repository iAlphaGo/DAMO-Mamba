import argparse
import importlib
import json
import re
import sys
from pathlib import Path

ROOT = Path('/root/autodl-tmp/DAGMamba')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_dir', required=True)
    parser.add_argument('--run_dir', required=True)
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    run_dir = Path(args.run_dir)
    sys.path.insert(0, str(exp_dir))
    sys.path.insert(0, str(ROOT))

    config = importlib.import_module('config')
    model_variant = importlib.import_module('model_variant')

    log_path = run_dir / 'logs' / 'train.log'
    text = log_path.read_text(errors='ignore')
    records = []
    pattern = re.compile(r'\[VAL ep\s*(\d+)\].*?PSNR=\s*([0-9.]+)')
    for match in pattern.finditer(text):
        records.append({'epoch': int(match.group(1)), 'val_psnr': float(match.group(2))})
    if not records:
        raise RuntimeError(f'No validation records found in {log_path}')

    best = max(records, key=lambda item: (item['val_psnr'], -item['epoch']))
    checkpoint = run_dir / 'checkpoints' / f"netG_{best['epoch']}.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    out_dir = run_dir / 'test_results' / f"best_ep{best['epoch']:03d}"
    selection = {
        'experiment': config.EXP_NAME,
        'description': config.DESCRIPTION,
        'dataset': config.DATASET_NAME,
        'best_epoch': best['epoch'],
        'best_val_psnr': best['val_psnr'],
        'checkpoint': str(checkpoint),
        'test_out_dir': str(out_dir),
        'num_validation_records': len(records),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'selection.json').write_text(json.dumps(selection, indent=2))

    import test_adaptive
    test_adaptive.DAGMamba = lambda *args, **kwargs: model_variant.build_model()
    sys.argv = [
        'test_adaptive.py',
        '--ckpt', str(checkpoint),
        '--out_dir', str(out_dir),
        '--dataset', 'UIEB',
    ]
    test_adaptive.main()


if __name__ == '__main__':
    main()

import re
from pathlib import Path


def get_latest_checkpoint(checkpoints_dir):
    directory = Path(checkpoints_dir)
    if not directory.exists():
        return None

    checkpoints = []
    for path in directory.glob('netG_*.pt'):
        match = re.fullmatch(r'netG_(\d+)\.pt', path.name)
        if match:
            checkpoints.append((int(match.group(1)), path.name))
    return max(checkpoints)[1] if checkpoints else None

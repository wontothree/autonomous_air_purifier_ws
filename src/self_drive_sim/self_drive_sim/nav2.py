"""Run Small House without importing optional Nav2 dependencies in other modes."""

import hashlib
import os
from pathlib import Path
import sys

from ament_index_python.packages import get_package_share_path


def main():
    """Use this installation's resources and keep builds out of the package share."""
    resources = get_package_share_path('self_drive_sim') / 'small_house'
    cache = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
    key = hashlib.sha256(os.fsencode(resources)).hexdigest()[:16]
    os.environ.setdefault('A1_STATE_DIR', str(cache / 'self_drive_sim' / key))
    os.environ['A1_PACKAGE_DIR'] = str(Path(__file__).resolve().parent)
    args = sys.argv[1:] or ['run']
    os.execv('/bin/bash', ['bash', str(resources / 'a1'), *args])

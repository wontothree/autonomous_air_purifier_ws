"""Paths shared by the installed mode and the portable distribution."""

import os
from pathlib import Path
import shutil


PACKAGE = Path(__file__).resolve().parents[2]
RESOURCES = Path(os.environ.get('A1_RESOURCES', PACKAGE.parent / 'small_house'))
STATE = Path(os.environ.get('A1_STATE_DIR', RESOURCES))
HOUSE = Path(os.environ.get('A1_HOUSE_DIR', RESOURCES / 'assets/small_house'))
NATIVE = STATE / '.build/cmake'
GUARD = NATIVE / 'liba1_drive_guard.so'
MISSION = NATIVE / 'a1_mission'


def robot_directory():
    bundled = RESOURCES / 'namuhx-a1'
    if bundled.is_dir():
        return bundled
    from ament_index_python.packages import get_package_share_path
    return get_package_share_path('namuhx-a1')


def missing_render_tools():
    return [name for name in ('Xvfb', 'xvfb-run', 'xauth') if not shutil.which(name)]

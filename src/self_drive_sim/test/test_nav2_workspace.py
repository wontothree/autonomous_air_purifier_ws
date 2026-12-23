"""Check the ROS installation without starting Gazebo or downloading optional assets."""

import os
from pathlib import Path
import subprocess

from ament_index_python.packages import get_package_prefix, get_package_share_path
from self_drive_sim import nav2


def test_nav2_coexists_with_map_modes():
    executables = Path(get_package_prefix('self_drive_sim')) / 'lib/self_drive_sim'
    for name in ('train', 'test', 'debug', 'actor_collision', 'nav2'):
        assert os.access(executables / name, os.X_OK)
    launch = get_package_share_path('self_drive_sim') / 'launch'
    assert (launch / 'nav2_launch_small_house.py').is_file()
    for mode in ('train', 'test', 'debug'):
        for index in range(4):
            assert (launch / f'{mode}_launch_map{index}.py').is_file()
    assert (launch / 'test_launch_all.py').is_file()


def test_small_house_resources():
    resources = get_package_share_path('self_drive_sim') / 'small_house'
    model = get_package_share_path('namuhx-a1')
    assert (model / 'urdf/a1.xacro').is_file()
    assert (model / 'meshes/base.stl').is_file()
    roots = {'small_house': resources, 'self_drive_sim': Path(nav2.__file__).parent}
    for entry in (resources / 'deploy/source-files.txt').read_text().splitlines():
        prefix, name = entry.split('/', 1)
        assert (roots[prefix] / name).is_file(), entry


def test_help_outside_workspace(tmp_path):
    executable = Path(get_package_prefix('self_drive_sim')) / 'lib/self_drive_sim/nav2'
    result = subprocess.run(
        [executable, '--help'], check=True, text=True, capture_output=True,
        cwd=tmp_path, timeout=10, env=dict(os.environ, XDG_CACHE_HOME=str(tmp_path)),
    )
    assert 'Gazebo Harmonic' in result.stdout
    assert not (tmp_path / 'self_drive_sim').exists()

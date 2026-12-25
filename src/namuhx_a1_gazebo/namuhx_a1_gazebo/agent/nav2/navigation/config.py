"""Assemble the per-run Nav2 profile without editing its source files."""

from pathlib import Path

import yaml


PROJECT = Path(__file__).resolve().parents[1]
LOCALIZATION = PROJECT / 'localization/amcl.yaml'
PROFILES = (
    LOCALIZATION,
    PROJECT / 'navigation/planning.yaml',
    PROJECT / 'perception/costmaps.yaml',
    PROJECT / 'navigation/behavior.yaml',
    PROJECT / 'control/velocity.yaml',
)
MPPI_SAMPLING = {'trajectory_step': 100, 'time_step': 8}


def house_parameters(house, nav_server_timeout_ms=None):
    """Resolve a fresh, portable Small House profile for one simulation run."""
    params = {}
    for path in PROFILES:
        nodes = yaml.safe_load(path.read_text(encoding='utf-8'))
        if duplicate := params.keys() & nodes.keys():
            raise ValueError(f'Duplicate Nav2 nodes in {path}: {sorted(duplicate)}')
        params.update(nodes)
    server = params['map_server']['ros__parameters']
    server['yaml_filename'] = str((house / server['yaml_filename']).resolve(strict=True))
    if nav_server_timeout_ms is not None:
        params['bt_navigator']['ros__parameters']['default_server_timeout'] = nav_server_timeout_ms
    return params


def build_nav_params(work, house, nav_server_timeout_ms=None, *, mppi_traces=False):
    params = house_parameters(house, nav_server_timeout_ms)
    if mppi_traces:
        # Enable sampling before controller activation. Changing MPPI parameters
        # while following a path can reset the optimizer's warm start.
        follow = params['controller_server']['ros__parameters']['FollowPath']
        follow['visualize'] = True
        follow['TrajectoryVisualizer'].update(MPPI_SAMPLING)
    (work / 'nav2.yaml').write_text(yaml.safe_dump(params, sort_keys=False), encoding='utf-8')

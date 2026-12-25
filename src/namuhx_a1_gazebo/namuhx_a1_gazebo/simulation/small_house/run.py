#!/usr/bin/env python3
"""Launch A1 in Small House, supervise ROS and Gazebo, and clean up on exit."""

import argparse
from contextlib import ExitStack, suppress
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from threading import Event
from time import monotonic
from urllib.request import build_opener, ProxyHandler

from namuhx_a1_gazebo.simulation.small_house.config import (
    GUARD,
    missing_render_tools,
    MISSION,
    PACKAGE,
    STATE,
)
from namuhx_a1_gazebo.simulation.small_house.prepare import prepare


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--stage',
        choices=('house', 'robot', 'nav'),
        default='nav',
        help='Use nav for AMCL. The other stages are diagnostic only.',
    )
    parser.add_argument('--run-dir', type=Path, help='New directory for logs and generated files')
    parser.add_argument(
        '--domain', type=int, default=os.environ.get('ROS_DOMAIN_ID', '93'), metavar='0-101'
    )
    parser.add_argument('--partition', default=os.environ.get('GZ_PARTITION'))
    parser.add_argument('--real-time-factor', type=float, default=1.0)
    renderer = parser.add_mutually_exclusive_group()
    renderer.add_argument(
        '--egl', action='store_true', help='Use GPU EGL instead of software rendering'
    )
    renderer.add_argument(
        '--software', dest='egl', action='store_false', help='Use Xvfb and Mesa (default)'
    )
    parser.set_defaults(egl=False)
    parser.add_argument(
        '--camera', action='store_true', help='Publish an overhead view on /a1/overhead'
    )
    parser.add_argument(
        '--viewer', action='store_true', help='Start the live 3D dashboard once Nav2 is active'
    )
    parser.add_argument(
        '--mppi-traces',
        action=argparse.BooleanOptionalAction,
        help='Publish sparse MPPI trajectories from startup (default on with dashboard)',
    )
    parser.add_argument('--port', type=int, default=8810, help='Loopback port for the dashboard')
    parser.add_argument(
        '--nav-server-timeout-ms', type=int, help='Nav2 BT action acknowledgement timeout'
    )
    args = parser.parse_args(argv)
    if args.mppi_traces is None:
        args.mppi_traces = args.viewer
    if args.mppi_traces and args.stage != 'nav':
        parser.error('--mppi-traces requires --stage nav')
    if not 0 <= args.domain <= 101:
        parser.error('--domain must be in 0..101')
    if not args.partition:
        args.partition = f'a1-small-house-{args.domain}'
    if not isfinite(args.real_time_factor) or args.real_time_factor <= 0:
        parser.error('--real-time-factor must be positive and finite')
    if args.nav_server_timeout_ms is not None and args.nav_server_timeout_ms <= 0:
        parser.error('--nav-server-timeout-ms must be positive')
    if args.viewer and args.stage != 'nav':
        parser.error('The dashboard requires --stage nav')
    if not 1 <= args.port <= 65535:
        parser.error('--port must be in 1..65535')
    return args


def lock_instance(stack, args):
    """Prevent two copies of this launcher sharing either local transport."""
    directory = (
        Path(os.environ.get('XDG_RUNTIME_DIR') or Path.home() / '.cache') / 'a1-small-house'
    )
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, value in [('ROS_DOMAIN_ID', str(args.domain)), ('GZ_PARTITION', args.partition)]:
        suffix = hashlib.sha256(value.encode()).hexdigest()[:24]
        handle = stack.enter_context((directory / f'{name}-{suffix}.lock').open('a'))
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Another A1 instance is using {name}={value}') from None


def check_options(args):
    if os.environ.get('ROS_DISTRO') != 'jazzy':
        raise RuntimeError('Start with ./a1 run in a ROS 2 Jazzy environment.')
    if args.stage != 'house' and not GUARD.is_file():
        raise RuntimeError('DriveGuard missing. Run ./a1 setup first.')
    if args.stage == 'nav' and not os.access(MISSION, os.X_OK):
        raise RuntimeError('C++ mission executable missing. Run ./a1 setup first.')
    if not args.egl and missing_render_tools():
        raise RuntimeError(
            'Install xvfb and xauth for software rendering or use --egl with a GPU.'
        )
    if args.viewer:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(('127.0.0.1', args.port))
            except OSError as error:
                raise RuntimeError(
                    f'Cannot bind dashboard port {args.port}. Choose --port PORT. {error}'
                ) from error


def gazebo_command(args, world):
    command = ['gz', 'sim', '-v', '3', '-s', '-r']
    if args.egl:
        return [*command, '--headless-rendering', str(world)]
    return [
        'xvfb-run',
        '-a',
        'env',
        'LIBGL_ALWAYS_SOFTWARE=1',
        *command,
        '--render-engine-server',
        'ogre',
        str(world),
    ]


def shutdown(children):
    # ROS launchers own descendants. Signal whole groups even if a leader just exited.
    for _, proc in reversed(children):
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGINT)
    deadline = monotonic() + 10.0
    for _, proc in reversed(children):
        with suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=max(0.0, deadline - monotonic()))
    for _, proc in reversed(children):
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def launcher_gone():
    """Catch a launcher killed before it could signal this supervisor."""
    owner = os.environ.get('A1_LAUNCH_PID')
    return owner is not None and str(os.getppid()) != owner


def launch(args, stop):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    work = (args.run_dir or STATE / 'runs' / stamp).resolve()
    work.mkdir(parents=True, exist_ok=False)
    print(f'Run directory: {work}', flush=True)
    house = prepare(
        None,
        work,
        args.stage,
        args.real_time_factor,
        GUARD,
        args.camera,
        args.nav_server_timeout_ms,
        mppi_traces=args.mppi_traces,
    )
    # SIGINT/SIGTERM may arrive during Xacro processing or asset verification.
    if stop.is_set() or launcher_gone():
        return
    resources = [str(house / 'models')]
    if existing := os.environ.get('GZ_SIM_RESOURCE_PATH'):
        resources.append(existing)
    environment = dict(
        os.environ,
        ROS_DOMAIN_ID=str(args.domain),
        GZ_PARTITION=args.partition,
        GZ_SIM_RESOURCE_PATH=os.pathsep.join(resources),
        ROS_LOG_DIR=str(work / 'ros-logs'),
    )
    print(f'ROS_DOMAIN_ID={args.domain} GZ_PARTITION={args.partition}', flush=True)
    # Children run in the log directory, outside the Python package tree.
    environment['PYTHONPATH'] = os.pathsep.join(
        filter(None, (str(PACKAGE.parent), os.getenv('PYTHONPATH')))
    )
    children = []

    def start(name, command):
        with (work / f'{name}.log').open('w') as log:
            proc = subprocess.Popen(
                command,
                env=environment,
                cwd=work,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        children.append((name, proc))
        return proc

    try:
        start('gazebo', gazebo_command(args, work / 'small_house.sdf'))
        start(
            'bridge',
            [
                'ros2',
                'run',
                'ros_gz_bridge',
                'parameter_bridge',
                '--ros-args',
                '-p',
                f'config_file:={work / "bridge.yaml"}',
                '-p',
                'use_sim_time:=true',
            ],
        )
        if args.stage != 'house':
            start(
                'description',
                [
                    'ros2',
                    'run',
                    'robot_state_publisher',
                    'robot_state_publisher',
                    '--ros-args',
                    '--params-file',
                    str(work / 'robot.yaml'),
                ],
            )
        health = None
        if args.stage == 'nav':
            start(
                'nav2',
                [
                    'ros2',
                    'launch',
                    str(PACKAGE / 'agent/nav2/navigation/navigation.launch.py'),
                    f'params_file:={work / "nav2.yaml"}',
                ],
            )
            start('mission', [str(MISSION)])
            health = start(
                'health',
                [sys.executable, '-m', 'namuhx_a1_gazebo.evaluation.health', '--timeout', '90'],
            )

        dashboard_deadline = None
        address = f'http://127.0.0.1:{args.port}'
        local = build_opener(ProxyHandler({}))
        while not stop.wait(0.25) and not launcher_gone():
            for name, proc in children:
                code = proc.poll()
                if code is not None and (proc is not health or code != 0):
                    raise RuntimeError(f'{name} exited ({code}). See {work / (name + ".log")}')
            if health is not None and health.returncode == 0:
                children.remove(('health', health))
                health = None
                print('AMCL and Nav2 ready.', flush=True)
                if args.viewer:
                    start(
                        'viewer',
                        [
                            sys.executable,
                            '-m',
                            'namuhx_a1_gazebo.visualization.viser_viewer',
                            '--port',
                            str(args.port),
                            '--assets-dir',
                            str(work / 'orbit'),
                        ],
                    )
                    dashboard_deadline = monotonic() + 90.0
            if dashboard_deadline is not None:
                if monotonic() > dashboard_deadline:
                    raise RuntimeError(f'Dashboard startup timed out. See {work / "viewer.log"}')
                try:
                    with local.open(address + '/api/tracking', timeout=0.5) as response:
                        if json.load(response)['ready']:
                            print(f'Dashboard ready: {address}/mission', flush=True)
                            dashboard_deadline = None
                except (OSError, ValueError):
                    continue
    finally:
        shutdown(children)


def main():
    args = cli()
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    with ExitStack() as stack:
        lock_instance(stack, args)
        check_options(args)
        launch(args, stop)


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f'A1: {error}') from error

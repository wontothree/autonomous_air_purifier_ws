"""Deployment checks that do not start a simulation or issue ROS commands."""

from concurrent.futures import Future
from contextlib import ExitStack, redirect_stderr
from io import StringIO
import os
from pathlib import Path
import socket
import tempfile
from threading import Event
import unittest
from unittest.mock import DEFAULT, patch

from geometry_msgs.msg import TransformStamped
from namuhx_a1_gazebo.evaluation import health
from namuhx_a1_gazebo.simulation.small_house.run import (
    check_options,
    cli,
    gazebo_command,
    launch,
    launcher_gone,
    lock_instance,
)


class RuntimeTest(unittest.TestCase):
    def test_launch_parent_exit_is_detected_only_in_launch_mode(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(launcher_gone())
            os.environ['A1_LAUNCH_PID'] = str(os.getppid())
            self.assertFalse(launcher_gone())
            with patch('os.getppid', return_value=os.getppid() + 1):
                self.assertTrue(launcher_gone())

    def test_sparse_traces_are_optional_and_dashboard_scoped(self):
        self.assertTrue(cli(['--viewer']).mppi_traces)
        self.assertFalse(cli([]).mppi_traces)
        self.assertFalse(cli(['--viewer', '--no-mppi-traces']).mppi_traces)

    def test_override_domain_and_partition(self):
        with patch.dict(os.environ, {'ROS_DOMAIN_ID': '89', 'GZ_PARTITION': 'my-house'}):
            args = cli([])
            self.assertEqual((args.domain, args.partition), (89, 'my-house'))
            args = cli(['--domain', '91', '--partition', 'another-house'])
            self.assertEqual((args.domain, args.partition), (91, 'another-house'))

    def test_invalid_configuration_fails_before_launch(self):
        for argv in (
            ['--domain', '102'],
            ['--real-time-factor', 'nan'],
            ['--port', '65536'],
            ['--nav-server-timeout-ms', '0'],
            ['--stage', 'house', '--viewer'],
        ):
            with (
                self.subTest(argv=argv),
                self.assertRaises(SystemExit),
                redirect_stderr(StringIO()),
            ):
                cli(argv)

    def test_software_renderer_does_not_force_hardware_egl(self):
        software = gazebo_command(cli([]), 'home.sdf')
        self.assertIn('xvfb-run', software)
        self.assertNotIn('--headless-rendering', software)
        self.assertIn('--headless-rendering', gazebo_command(cli(['--egl']), 'home.sdf'))

    def test_duplicate_instance_rejected_and_locks_released(self):
        with (
            tempfile.TemporaryDirectory() as path,
            patch.dict(os.environ, {'XDG_RUNTIME_DIR': path}),
        ):
            args = cli(['--domain', '90', '--partition', 'home'])
            with ExitStack() as first:
                lock_instance(first, args)
                for domain, partition in [('91', 'home'), ('90', 'other')]:
                    with ExitStack() as second, self.assertRaises(RuntimeError):
                        lock_instance(second, cli(['--domain', domain, '--partition', partition]))
            with ExitStack() as restarted:
                lock_instance(restarted, args)

    def test_stop_during_asset_preparation_prevents_startup(self):
        stop = Event()
        with tempfile.TemporaryDirectory() as path:
            args = cli(['--run-dir', str(Path(path) / 'run')])
            with (
                patch(
                    'namuhx_a1_gazebo.simulation.small_house.run.prepare',
                    side_effect=lambda *args, **kwargs: stop.set(),
                ),
                patch('namuhx_a1_gazebo.simulation.small_house.run.subprocess.Popen') as popen,
                patch('namuhx_a1_gazebo.simulation.small_house.run.print'),
            ):
                launch(args, stop)
                popen.assert_not_called()

    def test_dashboard_collision_is_detected_before_starting_ros(self):
        with socket.socket() as reserved:
            reserved.bind(('127.0.0.1', 0))
            reserved.listen()
            args = cli(['--viewer', '--egl', '--port', str(reserved.getsockname()[1])])
            with self.assertRaisesRegex(RuntimeError, 'dashboard port'):
                check_options(args)


class ReadinessTest(unittest.TestCase):
    def setUp(self):
        # Exercise real ROS messages without initializing a graph.
        self.enterContext(patch.object(health.Node, '__init__', return_value=None))
        self.enterContext(
            patch.multiple(health.Node, create_client=DEFAULT, create_subscription=DEFAULT)
        )
        self.enterContext(patch.multiple(health, Buffer=DEFAULT, TransformListener=DEFAULT))
        self.probe = health.Health()

    def test_monitor_retries_lost_requests_and_expires_active_state(self):
        client = self.probe.lifecycle
        client.service_is_ready.return_value = True
        client.call_async.side_effect = lambda request: Future()
        self.assertFalse(self.probe.monitor_active(10.0))
        first = self.probe.request
        self.assertFalse(self.probe.monitor_active(10.01))
        self.assertIs(first, self.probe.request)
        self.assertFalse(self.probe.monitor_active(13.0))
        self.assertTrue(first.cancelled())
        active = health.State(id=health.State.PRIMARY_STATE_ACTIVE)
        self.probe.request.set_result(health.GetState.Response(current_state=active))
        self.assertTrue(self.probe.monitor_active(13.1))
        self.assertFalse(self.probe.monitor_active(16.0))

    def test_stale_map_transform_does_not_count_as_localized(self):
        sample = health.Odometry()
        sample.header.stamp.sec = 25
        self.probe.observe('/odom', sample)
        transform = TransformStamped()
        self.probe.tf.lookup_transform.return_value = transform
        for stamp, ready in [(20, False), (25, True), (30, False)]:
            with self.subTest(stamp=stamp):
                transform.header.stamp.sec = stamp
                self.assertEqual(self.probe.localized(), ready)

    def test_source_time_and_receipt_time_must_both_be_current(self):
        probe = self.probe
        clock = health.Clock()
        clock.clock.sec = 10
        probe.observe('/clock', clock)
        scan = health.LaserScan(range_min=0.1, range_max=8.0, ranges=[1.0] * health.SCAN_SAMPLES)
        odom = health.Odometry()
        for sec in (0, 1, 9, 11):
            scan.header.stamp.sec = odom.header.stamp.sec = sec
            probe.observe('/scan_front', scan)
            probe.observe('/odom', odom)
            self.assertNotIn('/scan_front', probe.observed)
            self.assertNotIn('/odom', probe.observed)
        scan.header.stamp.sec = odom.header.stamp.sec = 10
        probe.observe('/scan_front', scan)
        probe.observe('/odom', odom)
        with (
            patch.object(probe, 'localized', return_value=True),
            patch.object(probe, 'monitor_active', return_value=True),
        ):
            self.assertNotIn('/scan_front', probe.missing())
            self.assertNotIn('/odom', probe.missing())
            clock.clock.nanosec = 310_000_000
            probe.observe('/clock', clock)
            self.assertIn('/scan_front', probe.missing())
            self.assertIn('/odom', probe.missing())
            clock.clock.sec = 2
            probe.observe('/clock', clock)
            self.assertEqual(set(probe.observed), {'/clock'})

    def test_malformed_telemetry_does_not_refresh_health(self):
        for text in ('{', 'null', '{}'):
            self.probe.observe('/a1/mission/status', health.String(data=text))
        self.probe.observe('/scan_front', health.LaserScan())
        self.probe.observe(
            '/scan_back', health.LaserScan(ranges=[float('inf')] * health.SCAN_SAMPLES)
        )
        self.probe.observe('/odom', health.Odometry())
        bad = health.Odometry()
        bad.header.stamp.sec = 25
        bad.twist.twist.angular.z = float('nan')
        self.probe.observe('/odom', bad)
        self.assertEqual(self.probe.observed, {})

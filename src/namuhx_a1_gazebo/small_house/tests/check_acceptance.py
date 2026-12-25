"""Offline checks for independent mission evidence. No ROS nodes are started."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from namuhx_a1_gazebo.evaluation.verify import new_report, Probe
from namuhx_a1_gazebo.evaluation.verify_mission import (
    check_arrival,
    MissionProbe,
    REPLACEMENT,
    require_stationary,
)

ROOT = Path(__file__).resolve().parents[1]


class AcceptanceTest(unittest.TestCase):
    def test_saved_point_navigation_evidence(self):
        data = json.loads((ROOT / 'tests/fixtures/tracking/acceptance.json').read_text())
        self.assertTrue(
            data['passed'] and data['manual_preemption'] and data['stop_while_driving']
        )
        for key in ('before_stop', 'before_retarget'):
            self.assertTrue(data[key]['fresh'])
            self.assertGreater(abs(data[key]['linear_mps']), 0.08)
        for key in ('after_stop', 'after_arrival'):
            require_stationary(data[key])
        error = check_arrival(data['transitions'], REPLACEMENT)
        self.assertAlmostEqual(error, data['target_error_m'])
        self.assertGreater(data['contact_messages'], 0)
        self.assertEqual(data['obstacle_pairs'], [])

    def test_retarget_is_recorded_even_while_still_tracking(self):
        self.enterContext(redirect_stdout(StringIO()))
        state = {'state': 'tracking', 'busy': True, 'target': [2.0, 0.0], 'detail': None}
        probe = SimpleNamespace(state=state, transitions=[], measure=lambda: {'sim_s': 23.0})
        repeated = SimpleNamespace(data=json.dumps(state))
        MissionProbe.on_status(probe, repeated)
        self.assertFalse(probe.transitions)
        updated = SimpleNamespace(data=json.dumps(state | {'target': [1.5, 0.6]}))
        MissionProbe.on_status(probe, updated)
        MissionProbe.on_status(probe, updated)
        self.assertEqual(len(probe.transitions), 1)
        self.assertEqual(probe.transitions[0]['target'], [1.5, 0.6])

    def test_final_goal_requires_fresh_stationary_arrival(self):
        target = [1.5, 0.6]
        tracking = {'state': 'tracking', 'target': target, 'sim_s': 14.0, 'busy': True}
        settling = tracking | {'state': 'settling', 'sim_s': 21.0}
        arrived = settling | {
            'state': 'arrived',
            'busy': False,
            'sim_s': 22.0,
            'truth': [1.4, 0.6],
            'fresh': True,
            'linear_mps': 0.0,
            'angular_rad_s': 0.0,
        }
        self.assertAlmostEqual(check_arrival([tracking, settling, arrived], target), 0.1)
        for change in (
            {'fresh': False},
            {'linear_mps': 0.021},
            {'angular_rad_s': 0.06},
            {'truth': [float('nan'), 0.0]},
            {'truth': [2.0, 0.6]},
            {'busy': True},
            {'target': [2.0, 0.6]},
            {'sim_s': 21.3},
            {'sim_s': float('inf')},
        ):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                check_arrival([tracking, settling, arrived | change], target)
        with self.assertRaisesRegex(RuntimeError, 'settling'):
            check_arrival([tracking, arrived], target)

    def test_stalled_interrupted_or_rewound_navigation(self):
        target = [1.0, 2.0]
        probe = SimpleNamespace(
            clock=SimpleNamespace(sec=10, nanosec=0),
            state={'state': 'tracking', 'target': target, 'busy': True},
        )

        def no_progress(predicate, timeout, message):
            self.assertFalse(predicate())
            self.assertGreater(timeout, 0)
            raise RuntimeError(message)

        probe.wait = no_progress
        with self.assertRaisesRegex(RuntimeError, 'clock stalled'):
            MissionProbe.await_arrival(probe, target)
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            MissionProbe.await_arrival(probe, [2.0, 1.0])
        for end in (9.0, 101.0, float('nan')):
            probe.clock.sec = 10
            probe.wait = lambda *args, t=end: setattr(probe.clock, 'sec', t)
            with (
                self.subTest(end=end),
                self.assertRaisesRegex(RuntimeError, 'reversed or arrival'),
            ):
                MissionProbe.await_arrival(probe, target)
        probe.state.update(state='failed', detail='Goal rejected')
        probe.clock.sec = 10
        with self.assertRaisesRegex(RuntimeError, 'Goal rejected'):
            MissionProbe.await_arrival(probe, target)

    def test_measurement_requires_current_ground_truth_odometry_and_contacts(self):
        stamp = SimpleNamespace(sec=10, nanosec=0)
        speed = SimpleNamespace(linear=SimpleNamespace(x=0.0), angular=SimpleNamespace(z=0.0))
        odom = SimpleNamespace(
            twist=SimpleNamespace(twist=speed), header=SimpleNamespace(stamp=stamp)
        )
        probe = SimpleNamespace(
            clock=stamp,
            truth=SimpleNamespace(position=SimpleNamespace(x=0.0, y=1.0)),
            odom=odom,
            truth_time=10.0,
            contact_time=10.0,
        )
        self.assertTrue(MissionProbe.measure(probe)['fresh'])
        for key in ('truth_time', 'contact_time'):
            setattr(probe, key, 9.6)
            self.assertFalse(MissionProbe.measure(probe)['fresh'])
            setattr(probe, key, 10.0)
        probe.odom.header.stamp = SimpleNamespace(sec=11, nanosec=0)
        self.assertFalse(MissionProbe.measure(probe)['fresh'])

    def test_delayed_contact_keeps_its_source_stamp(self):
        from builtin_interfaces.msg import Time
        from geometry_msgs.msg import Pose
        from nav_msgs.msg import Odometry
        from ros_gz_interfaces.msg import Contact, Contacts

        probe = SimpleNamespace(
            clock=Time(sec=10),
            truth=Pose(),
            odom=Odometry(),
            truth_time=10.0,
            contact_messages=0,
            raw_pairs=set(),
            contacts=set(),
        )
        probe.odom.header.stamp.sec = 10
        contact = Contact()
        contact.collision1.name = 'a1::wheel_main_left_link::collision'
        contact.collision2.name = 'chair::leg'
        message = Contacts(contacts=[contact])
        for sec in (10, 1, 0, 11):
            message.header.stamp.sec = sec
            Probe.on_contacts(probe, message)
            self.assertEqual(MissionProbe.measure(probe)['fresh'], sec == 10)
        self.assertTrue(probe.contacts)

    def test_repeated_contacts_exclude_only_floor_support(self):
        probe = SimpleNamespace(contact_messages=0, clock=None, raw_pairs=set(), contacts=set())
        wheel = SimpleNamespace(name='a1::wheel_main_left_link::collision')
        floor = SimpleNamespace(name='FloorB_01_001::floor')
        chair = SimpleNamespace(name='chair::leg')
        for a, b in [(floor, wheel), (wheel, floor), (chair, wheel), (wheel, chair)]:
            event = SimpleNamespace(collision1=a, collision2=b)
            Probe.on_contacts(
                probe, SimpleNamespace(contacts=[event], header=SimpleNamespace(stamp=None))
            )
        self.assertEqual(probe.contacts, {(wheel.name, chair.name)})
        self.assertEqual(len(probe.raw_pairs), 2)
        self.assertEqual(probe.contact_messages, 4)

    def test_existing_evidence_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = new_report(Path(directory) / 'run' / 'evidence.json')
            path.write_text('preserve')
            with self.assertRaises(argparse.ArgumentTypeError):
                new_report(path)
            probe = SimpleNamespace(contact_messages=0, contacts=set(), raw_pairs=set(), trace=[])
            with self.assertRaises(FileExistsError):
                Probe.write_report(probe, path, {})
            self.assertEqual(path.read_text(), 'preserve')

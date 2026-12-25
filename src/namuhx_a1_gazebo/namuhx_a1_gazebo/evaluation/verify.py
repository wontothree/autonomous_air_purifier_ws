#!/usr/bin/env python3
"""Measure Small House, A1 drive and Nav2 behavior from an isolated ROS domain."""

import argparse
import json
from math import atan2, cos, hypot, isfinite, pi, sin
from pathlib import Path
import subprocess
from time import monotonic

from geometry_msgs.msg import PoseStamped, Twist
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ros_gz_interfaces.msg import Contacts
from rosgraph_msgs.msg import Clock
from namuhx_a1_gazebo.agent.nav2.perception.sensors import MAX_SAMPLE_SKEW_NS, SCAN_TOPICS, stamp_ns
from sensor_msgs.msg import LaserScan


def new_report(name):
    """Check before sending a command, then use exclusive creation at write time."""
    path = Path(name)
    if path.exists():
        raise argparse.ArgumentTypeError('Choose a new output file to preserve existing evidence')
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def source_seconds(stamp):
    ns = stamp_ns(stamp)
    return ns * 1e-9 if ns is not None else None


def xy(pose):
    return pose.position.x, pose.position.y


def yaw(pose):
    q = pose.orientation
    return atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))


def goal_pose(target, stamp):
    pose = PoseStamped()
    pose.header.frame_id = 'map'
    pose.header.stamp = stamp
    pose.pose.position.x, pose.pose.position.y = target
    pose.pose.orientation.w = 1.0
    return pose


def obstacle_pair(first, second):
    for robot, other in ((first, second), (second, first)):
        if 'a1' in robot.split('::') and 'a1' not in other.split('::'):
            support = {'FloorB_01_001', 'ground_plane'}.intersection(other.split('::'))
            if support and 'wheel' in robot:
                return None
            return robot, other
    return None


class Probe(Node):
    def __init__(self, stage):
        super().__init__('a1_acceptance')
        self.clock = None
        self.truth = None
        self.odom = None
        self.scans = {}
        self.contacts = set()
        self.contact_messages = 0
        self.contact_time = None
        self.truth_time = None
        self.raw_pairs = set()
        self.trace = []
        self.create_subscription(Clock, '/clock', self.set_clock, qos_profile_sensor_data)
        if stage == 'house':
            return
        for side, topic in SCAN_TOPICS.items():
            self.create_subscription(
                LaserScan,
                topic,
                lambda msg, side=side: self.scans.update({side: msg}),
                qos_profile_sensor_data,
            )
        self.create_subscription(Odometry, '/odom', self.set_odom, qos_profile_sensor_data)
        self.create_subscription(
            PoseStamped, '/a1/evaluation_pose', self.set_truth, qos_profile_sensor_data
        )
        self.create_subscription(
            Contacts, '/a1/contacts', self.on_contacts, qos_profile_sensor_data
        )
        if stage == 'robot':
            self.cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        if stage == 'nav':
            self.navigate = ActionClient(self, NavigateToPose, '/navigate_to_pose')

    def set_clock(self, msg):
        self.clock = msg.clock

    def set_odom(self, msg):
        self.odom = msg

    def set_truth(self, msg):
        stamp = source_seconds(msg.header.stamp)
        if stamp is None:
            return
        self.truth = msg.pose
        self.truth_time = stamp
        if self.clock is not None:
            self.trace.append([round(self.truth_time, 3), *xy(msg.pose)])

    def on_contacts(self, msg):
        self.contact_messages += 1
        if msg.contacts:
            # Never renew a delayed contact with its receipt time. Still classify
            # all obstacle contacts, including those with an invalid stamp.
            self.contact_time = source_seconds(msg.header.stamp)
        for contact in msg.contacts:
            first, second = contact.collision1.name, contact.collision2.name
            # Wheel support dominates the stream. Classify each unique pair once.
            key = (first, second) if first <= second else (second, first)
            if key in self.raw_pairs:
                continue
            self.raw_pairs.add(key)
            if pair := obstacle_pair(first, second):
                self.contacts.add(pair)

    def write_report(self, path, evidence):
        evidence.update(
            contact_messages=self.contact_messages,
            obstacle_pairs=sorted(self.contacts),
            raw_contact_pairs=sorted(self.raw_pairs),
            trace=self.trace,
        )
        with path.open('x', encoding='utf-8') as output:
            json.dump(evidence, output, indent=2)
            output.write('\n')

    def wait(self, predicate, timeout, message):
        end = monotonic() + timeout
        while not predicate():
            if monotonic() >= end:
                raise RuntimeError(message)
            rclpy.spin_once(self, timeout_sec=0.05)

    def for_wall(self, duration):
        end = monotonic() + duration
        self.wait(lambda: monotonic() >= end, duration + 0.5, 'Wall timer did not advance')

    def drive(self, linear, angular, duration):
        command = Twist()
        command.linear.x, command.angular.z = linear, angular
        end = monotonic() + duration
        while monotonic() < end:
            self.cmd.publish(command)
            self.for_wall(0.05)

    def await_still(self):
        def still():
            twist = self.odom.twist.twist
            return abs(twist.linear.x) < 0.015 and abs(twist.angular.z) < 0.04

        started = monotonic()
        self.wait(still, 2.0, 'A1 did not stop after command loss')
        duration = monotonic() - started
        position = xy(self.truth)
        angle = yaw(self.truth)
        stamp = self.truth_time
        odom_stamp = seconds(self.odom.header.stamp)
        self.for_wall(1.0)
        if self.truth_time <= stamp or seconds(self.odom.header.stamp) <= odom_stamp:
            raise RuntimeError('No new pose or odometry during the stop check')
        if (
            not still()
            or hypot(*(a - b for a, b in zip(position, xy(self.truth)))) >= 0.025
            or abs(atan2(sin(yaw(self.truth) - angle), cos(yaw(self.truth) - angle))) >= 0.055
        ):
            raise RuntimeError('A1 continued moving after the watchdog stop')
        return round(duration, 3)

    def wait_nav(self):
        for node in ('bt_navigator', 'collision_monitor'):
            client = self.create_client(GetState, f'/{node}/get_state')
            self.wait(client.service_is_ready, 30.0, f'No lifecycle service for {node}')
            deadline = monotonic() + 60.0
            while monotonic() < deadline:
                pending = client.call_async(GetState.Request())
                self.wait(pending.done, 5.0, f'No lifecycle response from {node}')
                if pending.result().current_state.id == State.PRIMARY_STATE_ACTIVE:
                    break
                self.for_wall(0.25)
            else:
                raise RuntimeError(f'Nav2 node {node} never became active')
        self.wait(self.navigate.server_is_ready, 15.0, 'NavigateToPose action server missing')


def calibrate_contacts(probe):
    x, y = xy(probe.truth)
    sdf = (
        '<sdf version="1.9"><model name="contact_calibration_box"><static>true</static>'
        f'<pose>{x} {y} 0.24 0 0 0</pose><link name="box"><collision name="collision">'
        '<geometry><box><size>0.3 0.3 0.48</size></box></geometry>'
        '</collision></link></model></sdf>'
    )
    creation = subprocess.run(
        [
            'gz',
            'service',
            '-s',
            '/world/default/create',
            '--reqtype',
            'gz.msgs.EntityFactory',
            '--reptype',
            'gz.msgs.Boolean',
            '--timeout',
            '3000',
            '--req',
            f'sdf: {json.dumps(sdf)}',
        ],
        capture_output=True,
        text=True,
        timeout=6.0,
    )
    if creation.returncode or 'data: true' not in creation.stdout:
        raise RuntimeError(
            f'Could not insert calibration obstacle: {creation.stdout} {creation.stderr}'
        )
    probe.wait(
        lambda: any('contact_calibration_box' in pair[1] for pair in probe.contacts),
        10.0,
        'No obstacle contact received during calibration',
    )


def verify(probe, stage, evidence):
    probe.wait(lambda: probe.clock is not None, 20.0, 'Simulation clock missing')
    first = seconds(probe.clock)
    probe.wait(
        lambda: seconds(probe.clock) > first + 0.25, 10.0, 'Simulation clock did not advance'
    )
    evidence['clock_advanced'] = True
    if stage == 'house':
        return

    def current_scans():
        now = stamp_ns(probe.clock)
        return (
            now is not None
            and len(probe.scans) == len(SCAN_TOPICS)
            and all(
                (stamp := stamp_ns(scan.header.stamp)) is not None
                and abs(now - stamp) <= MAX_SAMPLE_SKEW_NS
                for scan in probe.scans.values()
            )
        )

    probe.wait(
        lambda: probe.truth is not None and probe.odom is not None and current_scans(),
        30.0,
        'Recent LiDAR, odometry or ground truth missing',
    )
    evidence['scans'] = {
        side: {
            'frame': msg.header.frame_id,
            'rays': len(msg.ranges),
            'finite_returns': sum(isfinite(distance) for distance in msg.ranges),
            'span_degrees': round((msg.angle_max - msg.angle_min) * 180 / pi),
        }
        for side, msg in probe.scans.items()
    }
    for side, detail in evidence['scans'].items():
        if detail['frame'] != f'base_sensor_lidar_{side}' or not detail['finite_returns']:
            raise RuntimeError(f'Bad scan on {side}')

    if stage == 'contact':
        calibrate_contacts(probe)
        return
    if stage == 'robot':
        start = xy(probe.truth)
        probe.drive(0.17, 0.0, 2.0)
        evidence['linear_stop_wall_s'] = probe.await_still()
        distance = hypot(*(a - b for a, b in zip(start, xy(probe.truth))))
        start_yaw = yaw(probe.truth)
        probe.drive(0.0, 0.5, 1.8)
        evidence['rotation_stop_wall_s'] = probe.await_still()
        turn = yaw(probe.truth) - start_yaw
        evidence['drive_m'] = distance
        evidence['turn_rad'] = atan2(sin(turn), cos(turn))
        if distance <= 0.12 or abs(evidence['turn_rad']) <= 0.25:
            raise RuntimeError('A1 did not perform the straight and rotation commands')
    if stage == 'nav':
        # Readiness only. The explicit acceptance tool owns the motion tests.
        probe.wait_nav()
        evidence['nav_ready'] = True
    if probe.contacts:
        raise RuntimeError('At least one robot-obstacle contact was detected')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('house', 'robot', 'nav', 'contact'))
    parser.add_argument('--output', type=new_report, required=True)
    args = parser.parse_args()
    rclpy.init()
    probe = Probe(args.stage)
    evidence = {'stage': args.stage}
    try:
        verify(probe, args.stage, evidence)
        evidence['passed'] = True
    except RuntimeError as error:
        evidence.update(passed=False, failure=str(error))
    finally:
        try:
            probe.write_report(args.output, evidence)
        finally:
            probe.destroy_node()
            rclpy.try_shutdown()
    print(
        f'{args.stage}: {"passed" if evidence["passed"] else evidence["failure"]}; {args.output}',
        flush=True,
    )
    return 0 if evidence['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

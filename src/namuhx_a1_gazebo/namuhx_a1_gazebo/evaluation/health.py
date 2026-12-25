"""Read-only readiness check for the Small House ROS graph."""

import argparse
import json
from math import isfinite
from time import monotonic

from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from namuhx_a1_gazebo.agent.nav2.perception.sensors import (
    MAX_SAMPLE_SKEW_NS,
    SCAN_SAMPLES,
    SCAN_TOPICS,
    stamp_ns,
)
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

MAX_RECEIPT_AGE_S = 3.0
MAX_TF_SKEW_NS = 1_000_000_000  # Match the mission's one-second localization tolerance.
STATE_TIMEOUT_S = 2.0


class Health(Node):
    def __init__(self):
        super().__init__('a1_status')
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.observed = {}
        self.mission = None
        self.lifecycle = self.create_client(GetState, '/collision_monitor/get_state')
        self.request = None
        self.odom_stamp = None
        self.clock_stamp = None
        self.scan_stamps = {}
        self.request_deadline = 0.0
        self.active_until = 0.0
        self.next_check = 0.0
        self.topics = {'/clock': Clock, '/odom': Odometry, '/a1/mission/status': String}
        self.topics.update(dict.fromkeys(SCAN_TOPICS.values(), LaserScan))
        for topic, kind in self.topics.items():
            self.create_subscription(
                kind, topic, lambda msg, key=topic: self.observe(key, msg), qos_profile_sensor_data
            )

    def observe(self, topic, msg):
        if isinstance(msg, Clock):
            current = stamp_ns(msg.clock)
            if current is None or current == self.clock_stamp:
                return
            if self.clock_stamp is not None and current < self.clock_stamp:
                self.observed.clear()
                self.scan_stamps.clear()
                self.odom_stamp = None
            self.clock_stamp = current
        elif isinstance(msg, String):
            try:
                status = json.loads(msg.data)
            except ValueError:
                return
            if not isinstance(status, dict) or not isinstance(status.get('state'), str):
                return
            self.mission = status
        elif isinstance(msg, LaserScan):
            stamp = stamp_ns(msg.header.stamp)
            if (
                not self.current(stamp)
                or len(msg.ranges) != SCAN_SAMPLES
                or not any(isfinite(r) and msg.range_min <= r <= msg.range_max for r in msg.ranges)
            ):
                return
            self.scan_stamps[topic] = stamp
        elif isinstance(msg, Odometry):
            stamp = stamp_ns(msg.header.stamp)
            if (
                stamp is None
                or (self.clock_stamp is not None and not self.current(stamp))
                or not isfinite(msg.twist.twist.linear.x)
                or not isfinite(msg.twist.twist.angular.z)
            ):
                return
            self.odom_stamp = stamp
        self.observed[topic] = monotonic()

    def current(self, stamp):
        return (
            stamp is not None
            and self.clock_stamp is not None
            and abs(stamp - self.clock_stamp) <= MAX_SAMPLE_SKEW_NS
        )

    def localized(self):
        # TF can retain an old map transform after AMCL stops. Compare stamps in
        # simulation time, never with the probe's own wall clock.
        if self.odom_stamp is None:
            return False
        try:
            transform = self.tf.lookup_transform('map', 'base_link', Time())
        except TransformException:
            return False
        stamp = transform.header.stamp
        if stamp.sec < 0 or stamp.nanosec >= 1_000_000_000:
            return False
        t = Time.from_msg(stamp).nanoseconds
        p = transform.transform.translation
        return (
            t > 0
            and abs(self.odom_stamp - t) <= MAX_TF_SKEW_NS
            and isfinite(p.x)
            and isfinite(p.y)
        )

    def monitor_active(self, now):
        if not self.lifecycle.service_is_ready():
            self.active_until = 0.0
            if self.request is not None:
                self.request.cancel()
                self.request = None
            return False
        if self.request is not None:
            if now >= self.request_deadline:
                # Cancelling the rclpy future releases the pending client request.
                self.request.cancel()
                self.request = None
            elif self.request.done():
                state = self.request.result().current_state.id
                self.active_until = (
                    now + STATE_TIMEOUT_S if state == State.PRIMARY_STATE_ACTIVE else 0.0
                )
                self.request = None
        if self.request is None and now >= self.next_check:
            self.next_check = now + 0.25
            self.request_deadline = now + STATE_TIMEOUT_S
            self.request = self.lifecycle.call_async(GetState.Request())
        return now < self.active_until

    def missing(self):
        now = monotonic()
        pending = [
            key
            for key in self.topics
            if key not in self.observed or now - self.observed[key] > MAX_RECEIPT_AGE_S
        ]
        # A stream may keep arriving while its source timestamp stops advancing.
        for key, stamp in (('/odom', self.odom_stamp), *self.scan_stamps.items()):
            if key not in pending and not self.current(stamp):
                pending.append(key)
        if not self.localized():
            pending.append('map → base_link')
        if not self.monitor_active(now):
            pending.append('Nav2 collision_monitor')
        return pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timeout', type=int, default=10)
    args = parser.parse_args()
    rclpy.init()
    probe = Health()
    try:
        deadline = monotonic() + args.timeout
        while missing := probe.missing():
            if monotonic() >= deadline:
                print('Not ready: ' + ', '.join(missing))
                return 1
            rclpy.spin_once(probe, timeout_sec=0.2)
        print(json.dumps({'ready': True, 'mission': probe.mission}, ensure_ascii=False))
        return 0
    finally:
        probe.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    raise SystemExit(main())

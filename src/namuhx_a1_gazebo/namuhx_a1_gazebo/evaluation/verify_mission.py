#!/usr/bin/env python3
"""Check point navigation, stopping and retargeting in a fresh Small House simulation."""

import argparse
import json
from math import dist, isfinite

from geometry_msgs.msg import PoseStamped
import rclpy
from namuhx_a1_gazebo.evaluation.verify import (
    goal_pose,
    new_report,
    Probe,
    seconds,
    source_seconds,
    xy,
)
from std_msgs.msg import String
from std_srvs.srv import Trigger

# Test fixtures in the open area near spawn, with clearance for approach from either side.
STOP_GOAL = (2.0, 0.0)
FIRST_GOAL = (2.75, -0.4)
REPLACEMENT = (1.5, 0.6)
POSITION_TOLERANCE_M = 0.30


def require_stationary(measurement):
    if not (
        measurement.get('fresh')
        and all(isfinite(x) for x in measurement['truth'])
        and abs(measurement['linear_mps']) < 0.02
        and abs(measurement['angular_rad_s']) < 0.05
    ):
        raise RuntimeError('Stale measurement or robot still moving')


def check_arrival(events, target):
    """Compare the simulator position to the requested point, independently of AMCL."""
    if len(events) < 3 or [e['state'] for e in events[-3:]] != ['tracking', 'settling', 'arrived']:
        raise RuntimeError('Expected tracking, settling and arrival')
    tracking, settling, arrived = events[-3:]
    if (
        any(e['target'] != list(target) for e in events[-3:])
        or arrived['busy']
        or not tracking['busy']
        or not settling['busy']
    ):
        raise RuntimeError('Wrong goal or navigation still active')
    if not (
        tracking['sim_s'] <= settling['sim_s'] < arrived['sim_s']
        and all(isfinite(e['sim_s']) for e in events[-3:])
    ):
        raise RuntimeError('Invalid simulator timestamps')
    # The independent clock is sampled on receipt of 10 Hz status messages.
    if arrived['sim_s'] - settling['sim_s'] < 0.8:
        raise RuntimeError('Settling interval too short')
    require_stationary(arrived)
    error = dist(arrived['truth'], target)
    if error >= POSITION_TOLERANCE_M:
        raise RuntimeError(f'Arrival outside tolerance ({error:.3f} m)')
    return error


class MissionProbe(Probe):
    def __init__(self):
        super().__init__('nav')
        self.state = {}
        self.transitions = []
        self.create_subscription(String, '/a1/mission/status', self.on_status, 10)
        self.manual = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.stop = self.create_client(Trigger, '/a1/mission/stop')

    def request_stop(self):
        pending = self.stop.call_async(Trigger.Request())
        self.wait(pending.done, 5.0, 'No response to stop request')
        response = pending.result()
        if not response.success:
            raise RuntimeError(response.message)

    def measure(self):
        result = {'sim_s': seconds(self.clock) if self.clock is not None else None, 'fresh': False}
        if self.truth is not None and self.odom is not None:
            speed = self.odom.twist.twist
            result.update(
                truth=xy(self.truth), linear_mps=speed.linear.x, angular_rad_s=speed.angular.z
            )
            stamps = (self.truth_time, source_seconds(self.odom.header.stamp), self.contact_time)
            result['fresh'] = self.clock is not None and all(
                t is not None and 0.0 < t and abs(result['sim_s'] - t) <= 0.3 for t in stamps
            )
        return result

    def on_status(self, message):
        previous = self.state
        self.state = json.loads(message.data)
        if all(self.state[key] == previous.get(key) for key in ('state', 'target', 'busy')):
            return
        event = {**self.state, **self.measure()}
        self.transitions.append(event)
        print(json.dumps(event), flush=True)

    def send(self, target):
        self.manual.publish(goal_pose(target, self.clock))
        self.wait(
            lambda: (
                self.state.get('target') == list(target)
                and self.state['state'] in ('tracking', 'failed')
            ),
            10.0,
            f'No acknowledgement for {target}',
        )
        if self.state['state'] == 'failed':
            raise RuntimeError(self.state['detail'] or 'Goal rejected')

    def wait_for_motion(self, target):
        origin = xy(self.truth)
        self.send(target)

        def moving():
            if self.state['state'] != 'tracking' or self.state['target'] != list(target):
                raise RuntimeError('Goal interrupted before motion')
            sample = self.measure()
            return (
                sample['fresh']
                and abs(sample['linear_mps']) > 0.08
                and dist(origin, sample['truth']) > 0.12
            )

        self.wait(moving, 25.0, 'Missing fresh evidence of movement')
        return self.measure()

    def await_arrival(self, target):
        # Use simulator time for travel; catch a frozen /clock separately in wall time.
        start = previous = seconds(self.clock)
        while True:
            now = seconds(self.clock)
            if not previous <= now <= start + 90.0:
                raise RuntimeError('Simulation clock reversed or arrival deadline exceeded')
            if self.state['state'] == 'failed':
                raise RuntimeError(self.state['detail'] or 'Navigation failed')
            if self.state['target'] != list(target) or self.state['state'] not in (
                'tracking',
                'settling',
                'arrived',
            ):
                raise RuntimeError('Replacement goal interrupted')
            if self.state['state'] == 'arrived' and not self.state['busy']:
                return
            previous = now
            self.wait(lambda t=now: seconds(self.clock) != t, 15.0, 'Simulation clock stalled')


def check(probe, evidence):
    probe.wait_nav()
    probe.wait(
        lambda: (
            probe.stop.service_is_ready()
            and probe.odom is not None
            and probe.truth is not None
            and probe.clock is not None
            and probe.state.get('state') == 'idle'
            and not probe.state['busy']
            and probe.manual.get_subscription_count() > 0
        ),
        45.0,
        'Start a fresh, idle simulation',
    )
    probe.wait(
        lambda: bool(probe.raw_pairs) and probe.measure()['fresh'],
        10.0,
        'No fresh Gazebo contact or pose',
    )
    probe.await_still()
    # Sending into a shared graph can start two independent actions for one click.
    if (
        probe.manual.get_subscription_count() != 1
        or probe.count_publishers('/a1/mission/status') != 1
    ):
        raise RuntimeError('Expected one A1 controller in an isolated ROS domain')
    if probe.contacts or probe.state['state'] != 'idle':
        raise RuntimeError('Simulation is not idle and collision-free')

    try:
        evidence['before_stop'] = probe.wait_for_motion(STOP_GOAL)
        probe.request_stop()
        probe.wait(
            lambda: probe.state['state'] == 'stopped' and not probe.state['busy'],
            15.0,
            'Navigation did not release the cancelled goal',
        )
        # Verify rest at the actual state transition, before the extra hold check.
        require_stationary(probe.transitions[-1])
        probe.await_still()
        evidence['after_stop'] = probe.measure()
        require_stationary(evidence['after_stop'])
        evidence['stop_while_driving'] = True

        evidence['before_retarget'] = probe.wait_for_motion(FIRST_GOAL)
        start = len(probe.transitions)
        probe.send(REPLACEMENT)
        probe.await_arrival(REPLACEMENT)
        evidence['target_error_m'] = check_arrival(probe.transitions[start:], REPLACEMENT)
        probe.await_still()
        final = probe.measure()
        require_stationary(final)
        if (
            probe.state['state'] != 'arrived'
            or dist(final['truth'], REPLACEMENT) >= POSITION_TOLERANCE_M
            or probe.contacts
        ):
            raise RuntimeError('Unexpected movement, inaccurate stop or obstacle contact')
        evidence.update(manual_preemption=True, final_status=probe.state, after_arrival=final)
    except (RuntimeError, KeyboardInterrupt):
        # Do not leave a test goal running after a failed assertion or a user interrupt.
        target = probe.state.get('target')
        if (
            probe.state.get('busy')
            and target
            and tuple(target) in (STOP_GOAL, FIRST_GOAL, REPLACEMENT)
        ):
            probe.request_stop()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=new_report, required=True)
    args = parser.parse_args()
    rclpy.init()
    probe = MissionProbe()
    evidence = {'passed': False}
    try:
        check(probe, evidence)
        evidence['passed'] = True
    except RuntimeError as error:
        evidence['failure'] = str(error)
        print(error, flush=True)
    finally:
        try:
            evidence['transitions'] = probe.transitions
            probe.write_report(args.output, evidence)
        finally:
            probe.destroy_node()
            rclpy.try_shutdown()
    return 0 if evidence['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

"""Exercise the deployed A1 point-goal executable against a local simulated Nav2 server."""

from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from geometry_msgs.msg import PoseStamped, TransformStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.task import Future
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from namuhx_a1_gazebo.simulation.small_house.config import MISSION
from namuhx_a1_gazebo.simulation.small_house.run import lock_instance
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster

DOMAIN = 101


class MissionIntegration(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        lock_instance(stack, SimpleNamespace(domain=DOMAIN, partition='a1-mission-integration'))
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            patch.dict(
                os.environ,
                ROS_DOMAIN_ID=str(DOMAIN),
                ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
                ROS_LOG_DIR=str(directory),
            )
        )
        for key in ('ROS_LOCALHOST_ONLY', 'ROS_STATIC_PEERS', 'ROS_DISCOVERY_SERVER'):
            os.environ.pop(key, None)
        rclpy.init(args=[])
        self.addCleanup(rclpy.try_shutdown)
        self.node = rclpy.create_node('a1_mission_test')
        self.addCleanup(self.node.destroy_node)
        # Discover before advertising /clock, fake Nav2 or any other test endpoint.
        end = monotonic() + 1.0
        while monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
            self.assertEqual(
                self.node.get_node_names(),
                [self.node.get_name()],
                f'ROS domain {DOMAIN} is already in use',
            )

        self.requests = []
        self.handles = []
        self.gate = Future()
        self.reject = False
        self.result_gate = None
        self.cancel_attempts = 0
        self.reject_first_cancel = False
        self.server = ActionServer(
            self.node,
            NavigateToPose,
            '/navigate_to_pose',
            self.execute,
            goal_callback=self.goal,
            handle_accepted_callback=self.handles.append,
            cancel_callback=self.cancel,
            callback_group=ReentrantCallbackGroup(),
        )
        self.addCleanup(self.server.destroy)
        self.clock = self.node.create_publisher(Clock, '/clock', 10)
        self.tf = TransformBroadcaster(self.node)
        self.odom = self.node.create_publisher(Odometry, '/odom', 10)
        self.manual = self.node.create_publisher(PoseStamped, '/goal_pose', 10)
        self.stop = self.node.create_client(Trigger, '/a1/mission/stop')
        self.state = {}
        self.node.create_subscription(String, '/a1/mission/status', self.status, 10)
        self.time = 1.0
        self.position = (0.0, 0.0)
        self.process = subprocess.Popen([MISSION])
        self.addCleanup(self.shutdown)
        self.wait(
            lambda: (
                self.stop.service_is_ready()
                and self.state.get('state') == 'idle'
                and self.manual.get_subscription_count() == 1
            ),
            'mission startup',
        )

    def shutdown(self):
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
                self.fail('Mission executable ignored SIGINT')

    async def goal(self, request):
        self.requests.append(request.pose)
        # A click or Stop can arrive while Nav2 is deciding whether to accept.
        if not self.gate.done():
            await self.gate
        return GoalResponse.REJECT if self.reject else GoalResponse.ACCEPT

    def cancel(self, handle):
        self.cancel_attempts += 1
        if self.reject_first_cancel and self.cancel_attempts == 1:
            return CancelResponse.REJECT
        return CancelResponse.ACCEPT

    async def execute(self, handle):
        if handle.is_cancel_requested:
            handle.canceled()
            # The terminal status is published separately from the result RPC.
            if self.result_gate is not None:
                await self.result_gate
        else:
            handle.succeed()
        return NavigateToPose.Result()

    def status(self, message):
        self.state = json.loads(message.data)

    def pulse(self, pose=True, odom=True, odom_offset=0.0, pose_offset=0.0, speed=0.0):
        self.time += 0.1
        stamp = Time(seconds=self.time).to_msg()
        self.clock.publish(Clock(clock=stamp))
        if pose:
            transform = TransformStamped(child_frame_id='base_link')
            transform.header.frame_id = 'map'
            transform.header.stamp = Time(seconds=self.time + pose_offset).to_msg()
            transform.transform.translation.x, transform.transform.translation.y = self.position
            transform.transform.rotation.w = 1.0
            self.tf.sendTransform(transform)
        if odom:
            sample = Odometry()
            sample.header.stamp = Time(seconds=self.time + odom_offset).to_msg()
            sample.twist.twist.linear.x = speed
            self.odom.publish(sample)
        end = monotonic() + 0.015
        while monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.003)

    def wait(self, predicate, description, **samples):
        end = monotonic() + 6.0
        while not predicate():
            self.assertIsNone(self.process.poll(), 'Mission executable exited')
            if monotonic() >= end:
                self.fail(f'Timed out waiting for {description}, last status {self.state}')
            self.pulse(**samples)

    def click(self, xy, frame='map'):
        pose = PoseStamped()
        pose.header.frame_id = frame
        pose.pose.position.x, pose.pose.position.y = xy
        pose.pose.orientation.w = 1.0
        self.manual.publish(pose)

    def wait_idle(self, state, **samples):
        self.wait(
            lambda: self.state.get('state') == state and not self.state['busy'], state, **samples
        )

    def stop_goal(self):
        future = self.stop.call_async(Trigger.Request())
        self.wait(future.done, 'stop response')
        self.assertTrue(future.result().success)

    def start_goal(self):
        self.gate.set_result(None)
        for _ in range(12):
            self.pulse()
        self.click([1.0, 0.0])
        self.wait(lambda: self.handles, 'accepted goal')

    def test_stop_needs_release_and_measured_rest(self):
        self.start_goal()
        self.stop_goal()
        self.wait(lambda: self.handles[0].is_cancel_requested, 'cancel')
        for _ in range(8):
            self.pulse()
        self.assertEqual(self.state['state'], 'stopping')
        self.assertTrue(self.state['busy'])
        self.handles[0].execute()
        for inputs in ({'speed': 0.14}, {'odom': False}, {'odom_offset': -1.0}):
            for _ in range(9):
                self.pulse(**inputs)
            self.assertEqual(self.state['state'], 'stopping')
        self.wait_idle('stopped', pose=False)
        self.assertIsNone(self.state['target'])

    def test_rejected_cancel_is_retried_without_overlapping_actions(self):
        self.reject_first_cancel = True
        self.start_goal()
        self.stop_goal()
        self.wait(lambda: self.handles[0].is_cancel_requested, 'automatic cancel retry')
        self.assertGreaterEqual(self.cancel_attempts, 2)
        self.assertEqual(len(self.requests), 1)
        self.handles[0].execute()
        self.wait_idle('stopped')

    def test_late_acceptance_after_timeout_is_cancelled(self):
        for _ in range(12):
            self.pulse()
        self.click([1.0, 0.0])
        self.wait(lambda: self.requests, 'pending acceptance')
        self.wait(lambda: self.state['state'] == 'failed', 'acceptance deadline')
        self.assertTrue(self.state['busy'])
        self.assertIn('unresolved', self.state['detail'])
        self.gate.set_result(None)
        self.wait(
            lambda: self.handles and self.handles[0].is_cancel_requested, 'cancel late handle'
        )
        self.handles[0].execute()
        self.wait_idle('failed')
        self.assertEqual(len(self.requests), 1)

    def test_terminal_status_recovers_lost_result_and_ignores_late_reply(self):
        self.start_goal()
        self.result_gate = Future()
        self.click([2.0, 0.0])
        self.wait(lambda: self.handles[0].is_cancel_requested, 'first cancel')
        self.handles[0].execute()
        self.wait(lambda: len(self.handles) == 2, 'release from status without result')
        self.assertFalse(self.result_gate.done())
        self.result_gate.set_result(None)
        for _ in range(12):
            self.pulse()
        self.assertEqual(self.state['state'], 'tracking')
        self.assertEqual(self.state['target'], [2.0, 0.0])
        self.position = (2.0, 0.0)
        self.handles[1].execute()
        self.wait_idle('arrived')

    def test_unconfirmed_cancel_expires_and_drops_queued_click(self):
        self.start_goal()
        self.click([2.0, 0.0])
        self.wait(lambda: self.handles[0].is_cancel_requested, 'pending cancel')
        # Freeze /clock: a wall deadline must still fire and must not authorize motion.
        end = monotonic() + 7.0
        while self.state['state'] != 'failed' and monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.1)
        self.assertEqual(self.state['state'], 'failed')
        self.assertTrue(self.state['busy'])
        self.assertIn('unresolved', self.state['detail'])
        self.click([3.0, 0.0])
        for _ in range(5):
            self.pulse()
        self.assertEqual(self.state['state'], 'failed')
        self.handles[0].execute()
        self.wait_idle('failed')
        self.assertEqual(len(self.requests), 1)
        self.click([4.0, 0.0])
        self.wait(lambda: len(self.handles) == 2, 'new click after confirmed release')
        self.assertEqual(self.requests[-1].pose.position.x, 4.0)
        self.stop_goal()
        self.wait(lambda: self.handles[-1].is_cancel_requested, 'cleanup')
        self.handles[-1].execute()
        self.wait_idle('stopped')

    def test_motion_between_timer_ticks_invalidates_arrival(self):
        self.start_goal()
        self.position = (1.0, 0.0)
        self.handles[0].execute()
        self.wait(lambda: self.state['state'] == 'settling', 'settling')
        for _ in range(15):
            for offset, speed in ((0.033, 0.14), (0.066, 0.0)):
                sample = Odometry()
                sample.header.stamp = Time(seconds=self.time + offset).to_msg()
                sample.twist.twist.linear.x = speed
                self.odom.publish(sample)
                rclpy.spin_once(self.node, timeout_sec=0.008)
            self.pulse()
        self.assertEqual(self.state['state'], 'settling')
        self.wait_idle('arrived')

    def test_nav2_lifecycle(self):
        self.assertEqual(
            self.state, {'state': 'idle', 'busy': False, 'target': None, 'detail': None}
        )
        self.assertNotIn('/a1/mission/start', dict(self.node.get_service_names_and_types()))
        a, b, c = [1.0, -1.0], [2.0, 0.5], [1.25, 1.0]
        self.click(a, 'odom')
        self.click([float('nan'), 1.0])
        for _ in range(6):
            self.pulse()
        self.assertEqual(self.state['state'], 'idle')
        self.assertFalse(self.requests)

        # Stop before acceptance must cancel the late handle.
        self.click(a)
        self.wait(lambda: self.requests, 'first click')
        self.stop_goal()
        self.gate.set_result(None)
        self.wait(
            lambda: self.handles and self.handles[0].is_cancel_requested, 'late cancellation'
        )
        self.handles[0].execute()
        self.wait_idle('stopped')
        self.assertIsNone(self.state['target'])

        # While waiting on either acceptance or cancellation, only the final click survives.
        self.gate = Future()
        self.click(a)
        self.wait(lambda: len(self.requests) == 2, 'request before replacement')
        self.click(b)
        self.wait(lambda: self.state['target'] == b, 'first replacement')
        self.gate.set_result(None)
        self.wait(
            lambda: len(self.handles) == 2 and self.handles[1].is_cancel_requested, 'preemption'
        )
        self.click(c)
        self.wait(lambda: self.state['target'] == c, 'second replacement')
        self.assertEqual(len(self.requests), 2)
        self.handles[1].execute()
        self.wait(lambda: len(self.handles) == 3, 'latest click')
        pose = self.requests[-1]
        self.assertEqual(pose.header.frame_id, 'map')
        self.assertEqual([pose.pose.position.x, pose.pose.position.y], c)
        self.assertTrue(self.state['busy'])
        self.handles[-1].execute()
        self.wait(lambda: self.state['state'] == 'settling', 'Nav2 success')
        for _ in range(14):
            self.pulse()
        self.assertEqual(self.state['state'], 'settling', 'wrong position')
        self.position = c
        for inputs in (
            {'speed': 0.12},
            {'odom_offset': -1.0},
            {'odom_offset': 2.0},
            {'pose': False},
        ):
            for _ in range(16):
                self.pulse(**inputs)
            self.assertEqual(self.state['state'], 'settling', inputs)
        self.wait_idle('arrived')
        self.assertEqual(self.state['target'], c)

        self.click(a)
        self.wait(lambda: len(self.handles) == 4, 'request before timeout')
        self.time += 421.0
        self.wait(lambda: self.handles[-1].is_cancel_requested, 'timeout cancellation')
        self.handles[-1].execute()
        self.wait_idle('failed')
        self.assertIn('timed out', self.state['detail'])

        self.reject = True
        self.click(b)
        self.wait(
            lambda: len(self.requests) == 5 and self.state['target'] == b, 'rejected request'
        )
        self.wait_idle('failed')
        self.assertEqual(self.state['target'], b)
        self.assertIn('rejected', self.state['detail'])

        self.reject = False
        self.click(a)
        self.wait(lambda: len(self.handles) == 5 and self.state['state'] == 'tracking', 'retry')
        self.assertIsNone(self.state['detail'])
        self.click(b)
        self.wait(lambda: self.handles[-1].is_cancel_requested, 'active replacement')
        self.stop_goal()
        self.handles[-1].execute()
        self.wait_idle('stopped')
        self.assertEqual(len(self.requests), 6, 'stop must clear the replacement')

        # Freshly delivered but stale or future-dated data cannot authorize new motion.
        for index, inputs in enumerate(
            (
                {'pose': False},
                {'odom': False},
                {'odom_offset': -1.0},
                {'odom_offset': 3.0},
                {'pose_offset': 2.0},
            )
        ):
            for _ in range(15):
                self.pulse(**inputs)
            xy = [float(index), 1.0]
            self.click(xy)
            self.wait(
                lambda xy=xy: self.state['target'] == xy, 'click with stale samples', **inputs
            )
            self.wait_idle('failed', **inputs)
            self.assertIn('fresh', self.state['detail'])
        self.assertEqual(len(self.requests), 6)


if __name__ == '__main__':
    unittest.main()

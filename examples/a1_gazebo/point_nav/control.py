"""Gazebo Transport controller. Only the destination marker can be repositioned."""
from collections import deque
import math
import time

import numpy as np
from gz.transport13 import Node
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.laserscan_pb2 import LaserScan
from gz.msgs10.odometry_pb2 import Odometry
from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.stringmsg_pb2 import StringMsg
from gz.msgs10.twist_pb2 import Twist
from gz.msgs10.vector3d_pb2 import Vector3d

from self_drive_sim.agent.agent import Agent
from .world import floor_map, START


class Controller:
    def __init__(self):
        self.agent = Agent()
        self.agent.initialize_map(floor_map().to_map_info(START, 0.))
        self.agent.navigator.controller.linear_velocity_gain = 2.
        self.node = Node()
        self.cmd = self.node.advertise('/a1/cmd_vel', Twist)
        self.status = self.node.advertise('/a1/status', StringMsg)
        self.poses = deque(maxlen=1)
        self.scans = deque(maxlen=1)
        self.goals = deque(maxlen=1)
        self.node.subscribe(Odometry, '/a1/pose', self.on_pose)
        self.node.subscribe(LaserScan, '/a1/scan', self.on_scan)
        self.node.subscribe(Vector3d, '/a1/goal', self.goals.append)
        self.last_state = None
        self.last_status = 0.
        self.goal = None

    def on_pose(self, msg):
        p, q = msg.pose.position, msg.pose.orientation
        yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y + q.z*q.z))
        self.poses.append((time.monotonic(), (p.x, p.y, yaw)))

    def on_scan(self, msg):
        scan = np.array(msg.ranges)
        if len(scan) == 241 and np.all(scan > 0):
            self.scans.append((time.monotonic(), np.minimum(scan, msg.range_max),
                               msg.angle_min, msg.angle_step))

    def velocity(self, linear=0., angular=0.):
        command = Twist()
        command.linear.x = float(linear)
        command.angular.z = float(angular)
        self.cmd.publish(command)

    def set_goal(self, point):
        self.velocity()
        target = (point.x, point.y)
        if abs(point.z) <= .04 and self.agent.set_goal(*target):
            self.goal = target
        else:
            self.goal = None
            self.agent.set_waypoints([])
            self.agent.navigator.state = 'UNREACHABLE'
        marker = Pose(name='destination')
        marker.position.x, marker.position.y = target
        marker.position.z = .006 if self.goal else -2.
        marker.orientation.w = 1.
        self.node.request('/world/indoor/set_pose', marker, Pose, Boolean, 300)
        print('click', target, 'z', point.z, 'route', list(self.agent.navigator.waypoints), flush=True)

    def update(self):
        now = time.monotonic()
        state = 'WAITING_FOR_SCAN'
        speeds = (0., 0.)
        if self.poses and self.scans:
            tp, pose = self.poses[-1]
            ts, scan, start, step = self.scans[-1]
            if now - min(tp, ts) < .75 and all(map(math.isfinite, pose)):
                self.agent.pose = pose
                if self.goals:
                    self.set_goal(self.goals.popleft())
                nav = self.agent.navigator
                nav.costmap.scan_min_angle = start
                nav.costmap.scan_angle_increment = step
                speeds = nav.command(pose, scan)
                state = nav.state
        self.velocity(*speeds)
        if now - self.last_status > .4 or self.last_state != state:
            remaining = math.dist(self.agent.pose[:2], self.goal) if self.goal else 0.
            message = {
                'IDLE': '바닥을 클릭해 목적지를 선택하세요',
                'WAITING_FOR_SCAN': '위치와 라이다 수신 대기 중',
                'NAVIGATING': f'주행 중   ·   목표까지 {remaining:.2f} m',
                'ARRIVED': '도착   ·   다음 목적지를 클릭하세요',
                'BLOCKED': '장애물 감지   ·   정지',
                'UNREACHABLE': '벽에서 떨어진 바닥을 클릭하세요',
            }[state]
            self.status.publish(StringMsg(data='A1   ·   '+message))
            if state != self.last_state:
                print(state, self.agent.pose, flush=True)
            self.last_status, self.last_state = now, state
        return state

    def close(self):
        self.velocity()
        for topic in ('/a1/pose', '/a1/scan', '/a1/goal'):
            self.node.unsubscribe(topic)

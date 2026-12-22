"""Local differential-drive simulation with a simulated 241-beam front LiDAR."""

import math

import numpy as np

from ..agent.agent import Agent
from ..agent.map import Map, OCCUPANCY_GRID_MAP1
from .floor_map import FloorMap


class IndoorDrive:
    def __init__(self):
        walls = Map().string_to_np_array_map(OCCUPANCY_GRID_MAP1)
        self.floor = FloorMap(walls.shape, wall_grid=walls, grid_size=.2, grid_origin=(25, 25))
        self.agent = Agent()
        self.agent.initialize_map(self.floor.to_map_info((0., -2.), 0.))
        self.agent.navigator.controller.linear_velocity_gain = 2.0
        self.last_request = None
        laser = self.agent.navigator.costmap
        self.angles = laser.scan_min_angle + np.arange(laser.scan_point_num)*laser.scan_angle_increment
        self.ranges = np.arange(.05, laser.scan_max_range, .04)
        self.offset = laser.baselink_to_laser[0]

    def click(self, point):
        self.last_request = point
        self.agent.set_goal(*point)

    def scan(self):
        x, y, yaw = self.agent.pose
        angles = yaw + self.angles[:, None]
        xs = x + self.offset * math.cos(yaw) + np.cos(angles) * self.ranges
        ys = y + self.offset * math.sin(yaw) + np.sin(angles) * self.ranges
        i, j = self.floor.pos2grid((xs, ys))
        hits = self.floor.wall_grid[np.rint(i).astype(int).clip(0, self.floor.height-1),
                                    np.rint(j).astype(int).clip(0, self.floor.width-1)]
        return np.where(hits.any(axis=1), self.ranges[hits.argmax(axis=1)], np.inf)

    def tick(self, dt=.1):
        if not self.agent.navigator.waypoints:
            return
        v, w = self.agent.navigator.command(self.agent.pose, self.scan())
        yaw = self.agent.pose[2]
        # Integrate the differential-drive arc before accepting the next click.
        angle = w * dt
        travel = v * dt if w == 0 else 2 * v * math.sin(angle/2) / w
        dx = travel * math.cos(yaw + angle/2)
        dy = travel * math.sin(yaw + angle/2)
        x, y, _ = self.agent.pose
        self.agent.pose = (x + dx, y + dy, math.remainder(yaw + angle, 2 * math.pi))

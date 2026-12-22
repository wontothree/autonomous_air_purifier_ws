"""Point and waypoint navigation from displacement and front laser scans."""

import math

import numpy as np

from .autonomous_navigator import AutonomousNavigator
from .interfaces import Observation, Velocity
from .map import Map
from .planner import GridPlanner
from .monte_carlo_localizer import MonteCarloLocalizer, Pose
from ..simulation.floor_map import MapInfo


class Agent:
    def __init__(self, logger=None):
        self.logger = logger
        self.reset()

    def reset(self):
        self.navigator = AutonomousNavigator()
        self.pose = (0.0, 0.0, 0.0)
        self.mcl = None
        self.planner = None

    def initialize_map(self, map_info: MapInfo, *, use_mcl=False):
        """Reset the route and set the world pose. MCL requires a wall map."""
        self.reset()
        self.pose = (*map_info.starting_pos, map_info.starting_angle)
        if np.any(map_info.wall_grid):
            self.planner = GridPlanner(map_info)
        if not use_mcl:
            return
        if not np.any(map_info.wall_grid):
            raise ValueError("MCL requires a map with walls")
        grid_size = float(map_info.grid_size)
        scale = max(1, round(grid_size / 0.02))
        self.resolution = grid_size / scale
        self.origin = tuple(-float(i) * grid_size for i in map_info.grid_origin)
        maps = Map()
        self.grid = maps.upscale_occupancy_grid_map(map_info.wall_grid, scale)
        self.distances = maps.occupancy_grid_to_distance_map(self.grid, self.resolution)
        self.mcl = MonteCarloLocalizer()
        self.mcl.initialize_particles(Pose(*self.pose))

    def set_goal(self, x, y):
        """Plan to a world point. An unreachable request cancels the previous command."""
        goal = (float(x), float(y))
        route = self.planner.plan(self.pose[:2], goal) if self.planner else [goal]
        self.set_waypoints(route)
        if not route:
            self.navigator.state = "UNREACHABLE"
        return bool(route)

    def set_waypoints(self, points):
        self.navigator.set_waypoints(points)

    def set_reference_route(self, map_id, start_node, end_node):
        self.navigator.set_reference_route(map_id, start_node, end_node)

    @property
    def state(self):
        return self.navigator.state

    @property
    def arrived(self):
        return self.state == "ARRIVED"

    def _update_pose(self, dx, dy, dyaw, scan):
        x, y, yaw = self.pose
        if self.mcl is None:
            # GazeboEnv reports successive world-frame position differences.
            self.pose = x + dx, y + dy, math.remainder(yaw + dyaw, 2 * math.pi)
            return
        mcl = self.mcl
        mcl.update_particles_by_motion_model(math.hypot(dx, dy), dyaw)
        if scan is not None:
            mcl.update_weights_by_measurement_model(
                scan, self.grid, self.distances, self.origin, self.resolution
            )
        mcl.estimate_robot_pose()
        self.pose = mcl.estimated_x, mcl.estimated_y, mcl.estimated_yaw
        mcl.resample_particles()

    def act(self, observation: Observation) -> Velocity:
        """Update odometry even when stopped. Return linear and angular speed."""
        dx, dy = observation["disp_position"]
        dyaw = observation["disp_angle"]
        if not all(map(math.isfinite, (dx, dy, dyaw))):
            return 0.0, 0.0
        scan = np.asarray(observation["sensor_lidar_front"], dtype=float).ravel()
        sensor = self.navigator.costmap
        if scan.size != sensor.scan_point_num or np.any(np.isnan(scan) | (scan <= 0)):
            scan = None
        else:
            # Positive infinity is the Gazebo no-return value.
            scan = np.minimum(scan, sensor.scan_max_range)
        self._update_pose(dx, dy, dyaw, scan)
        return self.navigator.command(self.pose, scan)

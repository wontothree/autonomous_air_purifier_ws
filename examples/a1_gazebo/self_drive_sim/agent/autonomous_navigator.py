"""Track an ordered path in world coordinates using front LiDAR."""

from collections import deque
from math import cos, dist, isfinite, pi, sin

import numpy as np

from .go_to_goal_controller import GoToGoalController
from .interfaces import Velocity
from .local_costmap_generator import LocalCostMapGenerator
from .reference_waypoints import all_map_reference_waypoints


class AutonomousNavigator:
    def __init__(self, position_threshold=0.05):
        self.position_threshold = position_threshold
        self.costmap = LocalCostMapGenerator()
        self.controller = GoToGoalController(max_linear_velocity=0.3)
        self.waypoints = deque()
        self.state = "IDLE"

    def set_waypoints(self, points):
        """Replace the current route. An empty sequence cancels navigation."""
        route = deque()
        for x, y in points:
            if not (isfinite(x) and isfinite(y)):
                raise ValueError("Waypoint coordinates must be finite")
            route.append((float(x), float(y)))
        self.waypoints = route
        self.state = "NAVIGATING" if route else "IDLE"

    def set_reference_route(self, map_id, start_node, end_node):
        points = all_map_reference_waypoints.get(map_id, {}).get((start_node, end_node))
        if not points:
            raise ValueError("Unknown map or route")
        self.set_waypoints(points)

    def _blocked(self, pose, target, scan):
        # The costmap already includes the robot footprint. Sample the
        # segment to the next waypoint, up to two metres ahead.
        # The footprint filter can discard very close returns. Check the
        # forward sector before applying that filter.
        angles = self.costmap.scan_min_angle + np.arange(scan.size) * self.costmap.scan_angle_increment
        if np.any(scan[np.abs(angles) <= pi / 4] <= 0.15):
            return True
        grid = self.costmap.generate_costmap(scan)
        x, y, yaw = pose
        dx, dy = target[0] - x, target[1] - y
        length = dist(pose[:2], target)
        ahead = min(2.0, length)
        steps = int(np.ceil(2 * ahead / self.costmap.map_resolution))
        scale = np.linspace(0, ahead / length, steps + 1) / self.costmap.map_resolution
        rows = grid.shape[0] // 2 + np.rint((dx*cos(yaw) + dy*sin(yaw)) * scale).astype(int)
        cols = grid.shape[1] // 2 + np.rint((dy*cos(yaw) - dx*sin(yaw)) * scale).astype(int)
        return bool(np.any(grid[rows, cols] >= self.costmap.max_cost))

    def command(self, pose, scan) -> Velocity:
        if not self.waypoints:
            return 0.0, 0.0
        # Reach turn points precisely so we do not cut the inside of a door.
        while self.waypoints:
            tolerance = self.position_threshold if len(self.waypoints) == 1 else .008
            if dist(pose[:2], self.waypoints[0]) > tolerance:
                break
            self.waypoints.popleft()
        if not self.waypoints:
            self.state = "ARRIVED"
            return 0.0, 0.0
        if scan is None:
            self.state = "WAITING_FOR_SCAN"
            return 0.0, 0.0
        target = self.waypoints[0]
        blocked = self._blocked(pose, target, scan)
        velocity = self.controller.go_to_goal_controller(pose, target, blocked)
        self.state = "BLOCKED" if blocked and velocity == (0.0, 0.0) else "NAVIGATING"
        return velocity

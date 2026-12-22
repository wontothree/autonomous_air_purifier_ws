"""A* in metres on an x-first wall grid. Cells are centred on grid2pos()."""

import heapq
import math

import numpy as np
from scipy.ndimage import distance_transform_edt


class GridPlanner:
    def __init__(self, info, clearance=.37):
        size = float(info.grid_size)
        factor = max(1, round(size / .05))
        self.step = size / factor
        self.lower = (-np.asarray(info.grid_origin, dtype=float) - .5) * size
        walls = info.wall_grid.repeat(factor, axis=0).repeat(factor, axis=1)
        # Include the map boundary and leave space for the inflated footprint,
        # the controller's arrival tolerance and the finite grid resolution.
        distance = distance_transform_edt(np.pad(~walls.astype(bool), 1))[1:-1, 1:-1]
        self.free = distance * self.step >= clearance + self.step / 2

    def cell(self, point):
        return tuple(np.floor((np.asarray(point) - self.lower) / self.step).astype(int))

    def point(self, cell):
        return tuple(self.lower + (np.asarray(cell) + .5) * self.step)

    def valid(self, cell):
        x, y = cell
        return 0 <= x < self.free.shape[0] and 0 <= y < self.free.shape[1] and self.free[x, y]

    def clear(self, a, b):
        # Traverse at subcell spacing. Reject diagonal corner cuts.
        n = max(1, math.ceil(math.dist(a, b) * 3 / self.step))
        x, y = np.floor((np.linspace(a, b, n+1) - self.lower) / self.step).astype(int).T
        return (self.free[x, y].all() and self.free[x[:-1], y[1:]].all()
                and self.free[x[1:], y[:-1]].all())

    def plan(self, start, goal):
        if not all(map(math.isfinite, (*start, *goal))):
            return []
        first, last = self.cell(start), self.cell(goal)
        if not self.valid(first) or not self.valid(last):
            return []
        if self.clear(start, goal):
            return [goal]
        queue = [(0., 0., first)]
        cost, parent = {first: 0.}, {}
        while queue:
            _, g, node = heapq.heappop(queue)
            if g > cost[node]:
                continue
            if node == last:
                cells = [last]
                while cells[-1] != first:
                    cells.append(parent[cells[-1]])
                points = [start] + [self.point(c) for c in cells[-2:0:-1]] + [goal]
                return self._simplify(points)
            x, y = node
            for dx, dy in ((1,0), (-1,0), (0,1), (0,-1), (1,1), (1,-1), (-1,1), (-1,-1)):
                nxt = x + dx, y + dy
                if not self.valid(nxt):
                    continue
                if dx and dy and not (self.free[x+dx, y] and self.free[x, y+dy]):
                    continue
                new = g + math.hypot(dx, dy)
                if new < cost.get(nxt, math.inf):
                    cost[nxt], parent[nxt] = new, node
                    heapq.heappush(queue, (new + math.dist(nxt, last), new, nxt))
        return []

    def _simplify(self, points):
        route = []
        i = 0
        while i < len(points)-1:
            j = i + 1
            while j+1 < len(points) and self.clear(points[i], points[j+1]):
                j += 1
            route.append(points[j])
            i = j
        return route

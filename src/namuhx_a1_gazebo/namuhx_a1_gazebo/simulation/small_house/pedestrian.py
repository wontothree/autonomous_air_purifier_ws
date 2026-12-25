"""Single Small House pedestrian. World coordinates in metres, time in simulation seconds."""

import ctypes
import math
import random

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from namuhx_a1_gazebo.simulation.small_house.config import NATIVE

ROOMS = {'거실': (1.0, 1.0), '침실': (-4.75, 2.0), '주방': (7.0, -2.5)}
CLEARANCE = 0.33
YIELD = 0.75


class Floor:
    def __init__(self, free, origin, resolution):
        self.origin = np.asarray(origin, dtype=float)
        self.scale = resolution
        self.shape = free.shape
        self.clear, self.nearest = distance_transform_edt(free, return_indices=True)
        self.clear *= resolution
        # Four-connected edges prevent diagonal corner cutting. Straight segments
        # are shortened later only where there is clearance along their full length.
        nodes = np.arange(free.size, dtype=np.int32).reshape(free.shape)
        nodes[self.clear < CLEARANCE] = -1
        a = np.r_[nodes[:-1, :].ravel(), nodes[:, :-1].ravel()]
        b = np.r_[nodes[1:, :].ravel(), nodes[:, 1:].ravel()]
        valid = (a >= 0) & (b >= 0)
        self.a, self.b = a[valid], b[valid]
        self.weights = 1 + 0.04 / self.clear.ravel()[self.a] ** 2
        y, x = np.indices(free.shape)
        self.x, self.y = self.origin[:, None] + resolution * (
            np.array([x.ravel(), y.ravel()]) + 0.5
        )

    @classmethod
    def from_ros(cls, grid):
        info = grid.info
        if abs(info.origin.orientation.w) < 0.999999:
            raise ValueError('회전된 지도는 지원하지 않습니다.')
        free = np.asarray(grid.data).reshape(info.height, info.width) == 0
        return cls(free, [info.origin.position.x, info.origin.position.y], info.resolution)

    def cell(self, p):
        x, y = np.floor((p - self.origin) / self.scale).astype(int)
        if not (0 <= y < self.shape[0] and 0 <= x < self.shape[1]):
            raise ValueError('지도 밖의 보행 좌표입니다.')
        return y, x

    def visible(self, a, b, robot, margin=CLEARANCE):
        n = max(2, math.ceil(math.dist(a, b) / (0.5 * self.scale)) + 1)
        points = np.linspace(a, b, n)
        x, y = np.floor((points - self.origin) / self.scale).astype(int).T
        if min(x) < 0 or min(y) < 0 or max(x) >= self.shape[1] or max(y) >= self.shape[0]:
            return False
        return bool(
            np.all(self.clear[y, x] >= margin)
            and np.all(np.sum((points - robot) ** 2, axis=1) >= YIELD**2)
        )

    def route(self, start, goal, robot):
        source, target = [np.ravel_multi_index(self.cell(p), self.shape) for p in (start, goal)]
        dist2 = (self.x - robot[0]) ** 2 + (self.y - robot[1]) ** 2
        allowed = dist2 >= (YIELD + 0.045) ** 2
        allowed[source] = True
        keep = allowed[self.a] & allowed[self.b]
        weights = self.weights + 3 * np.exp(-dist2[self.a])
        graph = csr_matrix((weights[keep], (self.a[keep], self.b[keep])), shape=(self.x.size,) * 2)
        _, prev = dijkstra(graph, indices=source, directed=False, return_predecessors=True)
        ids = []
        while target != source:
            if target < 0:
                return []
            ids.append(target)
            target = prev[target]
        path = [np.array([self.x[k], self.y[k]]) for k in reversed(ids)]
        path.append(np.array(goal))
        result = []
        while path:
            end = min(len(path) - 1, 70)
            while end > 0 and not self.visible(start, path[end], robot, 0.39):
                end //= 2
            start = path[end]
            result.append(start)
            path = path[end + 1:]
        return result


class Pedestrian:
    def __init__(self, floor, start, seed=42):
        lib = NATIVE / 'libpedestrian.so'
        if not lib.exists():
            raise ValueError('먼저 ./a1 build를 실행하세요.')
        self.sfm = ctypes.CDLL(str(lib)).pedestrian_step
        self.sfm.argtypes = [
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self.sfm.restype = None
        self.floor = floor
        self.pos = np.array(start, dtype=float)
        if floor.clear[floor.cell(self.pos)] < CLEARANCE:
            raise ValueError('가구에서 더 떨어진 지점에 배치하세요.')
        self.velocity = np.zeros(2)
        self.random = random.Random(seed)
        self.room = None
        self.route = []
        self.activity = '목적지 선택'
        self.rest = self.cooldown = self.stalled = 0.0
        self.visits = 0
        self.heading = 0.0

    def plan(self, robot):
        choices = [k for k, p in ROOMS.items() if math.dist(self.pos, p) > 1 and k != self.room]
        self.random.shuffle(choices)
        if self.room:
            choices.insert(0, self.room)
        self.route = []
        for room in choices:
            path = self.floor.route(self.pos, ROOMS[room], robot)
            if path:
                self.room, self.route = room, path
                break
        self.cooldown = 1.0

    def wait(self, activity):
        self.activity = activity
        self.velocity[:] = 0

    def step(self, dt, robot, robot_velocity=(0.0, 0.0)):
        robot = np.asarray(robot)
        self.cooldown -= dt
        if self.rest > 0:
            self.rest -= dt
            return self.wait('머무는 중')
        if math.dist(self.pos, robot) < YIELD:
            self.route = []
            return self.wait('A1 양보')
        if self.room and math.dist(self.pos, ROOMS[self.room]) < 0.23:
            self.visits += 1
            self.rest = self.random.uniform(1.5, 4.0)
            self.room, self.route = None, []
            self.cooldown = 0.0
            return self.wait('도착')
        if self.cooldown <= 0 and (
            not self.route
            or self.stalled > 0.8
            or not self.floor.visible(self.pos, self.route[0], robot, 0.28)
        ):
            self.plan(robot)
            self.stalled = 0.0
        if not self.route:
            return self.wait('경로 대기')
        while len(self.route) > 1 and (
            math.dist(self.pos, self.route[0]) < 0.1
            or self.floor.visible(self.pos, self.route[1], robot, 0.38)
        ):
            self.route.pop(0)
        waypoint = self.route[0]
        row, col = self.floor.cell(self.pos)
        obstacle = (
            self.floor.origin + (self.floor.nearest[:, row, col][::-1] + 0.5) * self.floor.scale
        )
        args = (ctypes.c_double * 12)(
            *self.pos, *self.velocity, *waypoint, *obstacle, *robot, *robot_velocity
        )
        result = (ctypes.c_double * 2)()
        self.sfm(dt, args, result)
        velocity = np.array(result)
        if not np.isfinite(velocity).all():
            return self.wait('속도 확인')
        next_pos = self.pos + dt * velocity
        if not self.floor.visible(self.pos, next_pos, robot, 0.285):
            self.stalled += dt
            return self.wait('우회 대기')
        speed = math.hypot(*velocity)
        self.stalled = self.stalled + dt if speed < 0.06 else 0.0
        if speed > 0.05:
            self.heading = math.atan2(velocity[1], velocity[0])
        self.pos, self.velocity = next_pos, velocity
        self.activity = 'A1 주변 우회' if math.dist(robot, self.pos) < 1.6 else '이동 중'

    def status(self):
        return {
            'position': self.pos.tolist(),
            'room': self.room,
            'activity': self.activity,
            'visits': self.visits,
            'speed': round(math.hypot(*self.velocity), 2),
            'path': [p.tolist() for p in self.route],
        }

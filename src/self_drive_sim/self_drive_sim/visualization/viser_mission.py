"""Serve the point-goal dashboard and retain only the current goal's measured route."""

from math import hypot
from pathlib import Path

from aiohttp import web
import numpy as np

ASSETS = Path(__file__).with_name('mission_board')


class Route:
    """Freeze each full line strip so only the current batch is sent to Viser."""

    def __init__(self, scene):
        self.scene = scene
        self.handles = []
        self._new_batch()

    def _new_batch(self):
        # Existing handles may still reference views of the previous buffer.
        self.batch = np.empty((64, 2, 3), dtype=np.float32)
        self.size = 0

    def append(self, previous, point):
        self.batch[self.size] = (previous, point)
        self.size += 1
        if self.size == 1:
            self.handles.append(
                self.scene.add_line_segments(
                    f'/tracking/route/{len(self.handles)}',
                    points=self.batch[:1],
                    colors=(47, 211, 169),
                    thickness=4.5,
                    thickness_units='screen',
                )
            )
        else:
            self.handles[-1].points = self.batch[: self.size]
        if self.size == len(self.batch):
            self._new_batch()

    def clear(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self._new_batch()


class TrackingBoard:
    def __init__(self, scene):
        self.route = Route(scene)
        self.target = scene.add_icosphere(
            '/tracking/target', radius=0.14, color=(255, 140, 24), visible=False
        )
        # The sphere alone is only a few pixels wide in the whole-house phone view.
        scene.add_label(
            '/tracking/target/label', '목표', anchor='top-center', position=(0.0, 0.0, -0.14)
        )
        self.last_waypoint = None
        self.status = {}
        self.position = None
        self.connected = False

    def observe(self, status, position, live):
        self.connected = live and bool(status)
        self.position = (round(position[0], 3), round(position[1], 3)) if live else None
        phase = status.get('state')
        target = status.get('target')
        navigating = phase in ('tracking', 'settling')
        if navigating and (
            target != self.status.get('target')
            or self.status.get('state') not in ('tracking', 'settling')
        ):
            self.route.clear()
            self.last_waypoint = None
        self.status = status
        self.target.visible = self.connected and navigating and target is not None
        if not self.target.visible:
            self.last_waypoint = None
            return

        self.target.position = (*target, 0.13)
        point = (*self.position, 0.045)
        if self.last_waypoint is not None:
            previous = self.last_waypoint
            if hypot(point[0] - previous[0], point[1] - previous[1]) < 0.06:
                return
            self.route.append(previous, point)
        self.last_waypoint = point

    def response(self, path, snapshot=None):
        if path == '/api/tracking':
            return web.json_response(
                {
                    'connected': self.connected,
                    'status': self.status,
                    'position': self.position,
                    **snapshot,
                },
                headers={'Cache-Control': 'no-store'},
            )
        if path in ('/mission', '/mission/'):
            return web.FileResponse(ASSETS / 'index.html')
        if path in ('/mission-assets/mission.css', '/mission-assets/mission.js'):
            return web.FileResponse(ASSETS / path.rsplit('/', 1)[1])
        return None

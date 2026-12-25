#!/usr/bin/env python3
"""Serve a loopback browser view of a running A1 Gazebo simulation."""

import argparse
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from math import atan2, ceil, cos, floor, hypot, sin, tan
from pathlib import Path
from threading import Event, Thread
from time import monotonic
from urllib.parse import urlsplit

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid
from PIL import Image
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile
from namuhx_a1_gazebo.agent.nav2.perception.sensors import CAMERA_FOV, CAMERA_HEIGHT, CAMERA_SIZE
from sensor_msgs.msg import Image as ROSImage
from std_msgs.msg import String
from std_srvs.srv import Trigger

ASSETS = Path(__file__).with_name('viewer')
HORIZON = 2 * CAMERA_HEIGHT * tan(CAMERA_FOV / 2)


def has_clearance(grid, x, y):
    info = grid.info
    origin = info.origin
    q = origin.orientation
    yaw = atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
    dx, dy = x - origin.position.x, y - origin.position.y
    col = (cos(yaw) * dx + sin(yaw) * dy) / info.resolution
    row = (-sin(yaw) * dx + cos(yaw) * dy) / info.resolution
    radius = 0.22 / info.resolution
    for j in range(floor(row - radius), ceil(row + radius)):
        for i in range(floor(col - radius), ceil(col + radius)):
            if hypot(i + 0.5 - col, j + 0.5 - row) <= radius:
                if not (0 <= i < info.width and 0 <= j < info.height):
                    return False
                if grid.data[j * info.width + i] != 0:
                    return False
    return True


class Viewer(Node):
    def __init__(self, *, name='a1_browser_viewer', camera=True):
        super().__init__(name)
        self.frame = None
        self.last_image = None
        self.position = None
        self.status = None
        self.grid = None
        self.goal = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.stop_client = self.create_client(Trigger, '/a1/mission/stop')
        if camera:
            self.create_subscription(
                ROSImage, '/a1/overhead', self.on_image, qos_profile_sensor_data
            )
        self.create_subscription(
            PoseStamped, '/a1/evaluation_pose', self.on_pose, qos_profile_sensor_data
        )
        self.create_subscription(String, '/a1/mission/status', self.on_status, 10)
        self.create_subscription(
            OccupancyGrid,
            '/map',
            self.on_map,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )

    def on_image(self, message):
        encoding = {'rgb8': 'RGB', 'bgr8': 'BGR', 'rgba8': 'RGBA', 'bgra8': 'BGRA'}.get(
            message.encoding
        )
        if encoding is None or (message.width, message.height) != CAMERA_SIZE:
            return
        # Frame numbers identify image content. Refresh liveness even when a
        # parked camera sends identical pixels, without re-encoding the JPEG.
        raw = (encoding, message.step, bytes(message.data))
        if self.frame and raw == self.last_image:
            self.frame = (self.frame[0], self.frame[1], monotonic())
            return
        mode = 'RGBA' if len(encoding) == 4 else 'RGB'
        image = Image.frombytes(mode, CAMERA_SIZE, raw[2], 'raw', encoding, message.step)
        result = BytesIO()
        if mode == 'RGBA':
            image = image.convert('RGB')
        image.save(result, format='JPEG', quality=83)
        self.last_image = raw
        jpeg = result.getvalue()
        index = self.frame[0] + int(jpeg != self.frame[1]) if self.frame else 1
        self.frame = (index, jpeg, monotonic())

    def on_pose(self, message):
        p = message.pose.position
        self.position = ([round(p.x, 3), round(p.y, 3)], monotonic())

    def on_status(self, message):
        self.status = (json.loads(message.data), monotonic())

    def on_map(self, message):
        if message.info.resolution > 0:
            self.grid = message

    def state(self):
        frame, status, position = self.frame, self.status, self.position
        now = monotonic()
        return {
            'frame': frame[0] if frame else None,
            'live': bool(frame and now - frame[2] < 2.5),
            'ready': self.ready(),
            'stop_ready': self.stop_client.service_is_ready(),
            'position': position[0] if position and now - position[1] < 2.5 else None,
            'width_m': HORIZON,
            'height_m': HORIZON * CAMERA_SIZE[1] / CAMERA_SIZE[0],
            'mission': status[0] if status and now - status[1] < 2.5 else None,
        }

    def ready(self):
        status = self.status
        return bool(
            status
            and monotonic() - status[1] < 2.5
            and self.grid is not None
            and not (status[0].get('state') == 'failed' and status[0].get('busy'))
            and self.goal.get_subscription_count() == 1
            and self.stop_client.service_is_ready()
        )

    def send_goal(self, body):
        x, y = body.get('x'), body.get('y')
        if any(type(value) not in (int, float) or not -20 < value < 20 for value in (x, y)):
            return 400, {'error': '목표 좌표가 올바르지 않습니다.'}
        if not self.ready():
            return 503, {'error': 'Nav2 연결을 기다리는 중입니다.'}
        if not has_clearance(self.grid, x, y):
            return 422, {'error': '벽과 가구에서 떨어진 바닥을 선택하세요.'}
        msg = PoseStamped()
        msg.header.frame_id = 'map'
        msg.pose.position.x, msg.pose.position.y = float(x), float(y)
        msg.pose.orientation.w = 1.0
        self.goal.publish(msg)
        return 202, {'goal': [x, y]}

    @staticmethod
    def trigger(client):
        if not client.service_is_ready():
            return 503, None
        finished = Event()
        request = client.call_async(Trigger.Request())
        request.add_done_callback(lambda _: finished.set())
        if not finished.wait(3.0):
            client.remove_pending_request(request)
            return 504, None
        return 200, request.result()

    def stop(self):
        status, result = self.trigger(self.stop_client)
        if status == 503:
            return 503, {'error': '정지 서비스에 아직 연결되지 않았습니다.'}
        if status == 504:
            return 504, {'error': '정지 서비스 응답 시간이 초과되었습니다.'}
        if not result.success:
            return 503, {'error': '정지 서비스가 요청을 처리하지 못했습니다.'}
        # Trigger acknowledges the request. Only mission telemetry confirms rest.
        return 200, {'stop_requested': True, 'stopped': False}


def handler_for(viewer):
    assets = {
        '/': ('index.html', 'text/html; charset=utf-8'),
        '/viewer.css': ('viewer.css', 'text/css; charset=utf-8'),
        '/viewer.js': ('viewer.js', 'text/javascript; charset=utf-8'),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def respond(self, status, data, mime='application/json; charset=utf-8'):
            if isinstance(data, dict):
                data = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header(
                'Content-Security-Policy',
                "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'",
            )
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def host(self):
            host = self.headers.get('Host', '')
            allowed = ('127.0.0.1', 'localhost')
            base, separator, port = host.partition(':')
            return (
                host
                if base in allowed and (not separator or port.isascii() and port.isdecimal())
                else None
            )

        def do_GET(self):
            if not self.host():
                return self.respond(403, {})
            path = urlsplit(self.path).path
            if path in assets:
                name, mime = assets[path]
                return self.respond(200, (ASSETS / name).read_bytes(), mime)
            if path == '/api/state':
                return self.respond(200, viewer.state())
            if path == '/frame.jpg' and (frame := viewer.frame):
                return self.respond(200, frame[1], 'image/jpeg')
            return self.respond(404, {})

        def do_POST(self):
            host = self.host()
            if not host or self.headers.get('Origin') != f'http://{host}':
                return self.respond(403, {'error': '뷰어 탭에서만 조작할 수 있습니다.'})
            if self.headers.get_content_type() != 'application/json':
                return self.respond(415, {})
            try:
                length = int(self.headers.get('Content-Length', '0'))
                body = json.loads(self.rfile.read(length)) if 0 < length <= 256 else None
            except (ValueError, UnicodeError):
                body = None
            if not isinstance(body, dict):
                return self.respond(400, {'error': '요청 형식이 올바르지 않습니다.'})
            if self.path == '/api/goal':
                return self.respond(*viewer.send_goal(body))
            if self.path == '/api/stop':
                return self.respond(*viewer.stop())
            return self.respond(404, {})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8811)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('--port must be in the range 1…65535')
    with ExitStack() as cleanup:
        rclpy.init()
        cleanup.callback(rclpy.try_shutdown)
        viewer = Viewer()
        cleanup.callback(viewer.destroy_node)
        server = cleanup.enter_context(
            ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(viewer))
        )
        http = Thread(target=server.serve_forever, daemon=True)
        http.start()
        cleanup.callback(http.join)
        cleanup.callback(server.shutdown)
        print(f'Browser viewer listening on http://127.0.0.1:{server.server_port}', flush=True)
        try:
            rclpy.spin(viewer)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass


if __name__ == '__main__':
    main()

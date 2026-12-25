#!/usr/bin/env python3
"""Loopback gateway from the A1 browser lab to the running Small House."""

import argparse
import asyncio
from base64 import b64encode
import json
import logging
from math import atan2, cos, hypot, isfinite, sin
from threading import Thread
from time import monotonic
import zlib

from aiohttp import web
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from namuhx_a1_gazebo.agent.nav2.perception.sensors import SCAN_TOPICS
from namuhx_a1_gazebo.visualization.viewer import Viewer
from sensor_msgs.msg import JointState, LaserScan
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

PERIOD = 0.125
TOPICS = {
    'front': (SCAN_TOPICS['front'], LaserScan),
    'rear': (SCAN_TOPICS['back'], LaserScan),
    'wheels': ('/joint_states', JointState),
    'odom': ('/odom', Odometry),
    'plan': ('/plan', Path),
    'mppi': ('/optimal_trajectory', Path),
    'candidates': ('/trajectories', MarkerArray),
    'controller': ('/cmd_vel_nav', Twist),
    'smoothed': ('/cmd_vel_smoothed', Twist),
    'drive': ('/cmd_vel', Twist),
}
WHEELS = ('wheel_main_left_joint', 'wheel_main_right_joint')


def yaw(q):
    return atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))


def clean(value, digits=3):
    return round(value, digits) if isfinite(value) else None


def event(name, payload):
    return (
        f'event: {name}\ndata: '
        f'{json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)}'
        '\n\n'
    ).encode()


class Walker:
    """One kinematic pedestrian, driven by simulation time and visible to Gazebo sensors."""

    name = 'a1_lab_pedestrian'

    def __init__(self, bridge):
        from gz.transport13 import Node
        from rosgraph_msgs.msg import Clock

        self.node = Node()
        self.bridge = bridge
        self.state = None
        self.agent = None
        self.lock = asyncio.Lock()
        self.clock = None
        bridge.create_subscription(Clock, '/clock', self.tick, qos_profile_sensor_data)

    def tick(self, msg):
        self.clock = msg.clock.sec + msg.clock.nanosec * 1e-9

    def request(self, service, msg):
        from gz.msgs10.boolean_pb2 import Boolean

        ok, reply = self.node.request('/world/default/' + service, msg, type(msg), Boolean, 1000)
        if not ok or not reply.data:
            raise ValueError('Gazebo 요청 실패 · ' + service)

    def model(self, x, y):
        parts = []
        for name, z, shape, color, offset in [
            ('head', 1.59, '<sphere><radius>.115</radius></sphere>', '.84 .59 .41', 0),
            (
                'torso',
                1.14,
                '<cylinder><radius>.17</radius><length>.65</length></cylinder>',
                '1 .32 .04',
                0,
            ),
            (
                'left',
                0.42,
                '<cylinder><radius>.077</radius><length>.82</length></cylinder>',
                '.11 .18 .30',
                0.09,
            ),
            (
                'right',
                0.42,
                '<cylinder><radius>.077</radius><length>.82</length></cylinder>',
                '.11 .18 .30',
                -0.09,
            ),
            (
                'arm_l',
                1.15,
                '<cylinder><radius>.047</radius><length>.53</length></cylinder>',
                '1 .44 .1',
                0.183,
            ),
            (
                'arm_r',
                1.15,
                '<cylinder><radius>.047</radius><length>.53</length></cylinder>',
                '1 .44 .1',
                -0.183,
            ),
        ]:
            parts.append(
                f'<visual name="{name}"><pose>0 {offset} {z} 0 0 0</pose>'
                f'<geometry>{shape}</geometry>'
                f'<material><ambient>{color} 1</ambient>'
                f'<diffuse>{color} 1</diffuse></material></visual>'
            )
        return (
            f'<sdf version="1.9"><model name="{self.name}"><static>true</static>'
            f'<pose>{x} {y} 0 0 0 0</pose>'
            '<link name="body"><collision name="person"><pose>0 0 .85 0 0 0</pose><geometry>'
            '<cylinder><radius>.21</radius><length>1.7</length></cylinder></geometry></collision>'
            + ''.join(parts)
            + '</link></model></sdf>'
        )

    async def change(self, body):
        from gz.msgs10.entity_factory_pb2 import EntityFactory
        from gz.msgs10.entity_pb2 import Entity
        from namuhx_a1_gazebo.visualization.viewer import has_clearance

        async with self.lock:
            action = body.get('action')
            if action == 'auto':
                from namuhx_a1_gazebo.simulation.small_house.pedestrian import (
                    Floor,
                    Pedestrian,
                    ROOMS,
                )

                grid, truth = self.bridge.grid, self.bridge.truth
                if grid is None or self.clock is None or not truth or monotonic() - truth[1] > 1.5:
                    raise ValueError('시뮬레이션 신호 대기 중')
                start = self.state['position'] if self.state else body.get('start', ROOMS['주방'])
                if (
                    not isinstance(start, (list, tuple))
                    or len(start) != 2
                    or not all(type(v) in (int, float) and abs(v) < 20 for v in start)
                ):
                    raise ValueError('시작 위치를 다시 지정하세요.')
                if hypot(start[0] - truth[0][0], start[1] - truth[0][1]) < 0.8:
                    raise ValueError('A1에서 더 떨어진 위치를 선택하세요.')
                floor = await asyncio.to_thread(Floor.from_ros, grid)
                agent = Pedestrian(floor, start)
                agent.plan(truth[0][:2])
                if not agent.route:
                    raise ValueError('다른 방까지 연결되는 경로가 없습니다.')
                if self.state is None:
                    await asyncio.to_thread(
                        self.request, 'create', EntityFactory(sdf=self.model(*start))
                    )
                self.agent = agent
                self.state = dict(mode='auto', paused=False, **agent.status())
                self.last = self.clock
            elif action == 'place':
                a, b = body.get('a'), body.get('b')
                for p in (a, b):
                    if (
                        not isinstance(p, list)
                        or len(p) != 2
                        or not all(type(v) in (float, int) and abs(v) < 20 for v in p)
                    ):
                        raise ValueError('두 위치를 다시 지정하세요.')
                length = hypot(b[0] - a[0], b[1] - a[1])
                if not 0.5 <= length <= 12:
                    raise ValueError('보행 구간은 0.5~12 m로 지정하세요.')
                grid, truth = self.bridge.grid, self.bridge.truth
                if grid is None or self.clock is None or not truth or monotonic() - truth[1] > 1.5:
                    raise ValueError('시뮬레이션 신호 대기 중')
                n = int(length / 0.025) + 1
                for i in range(n + 1):
                    x, y = [u + (v - u) * i / n for u, v in zip(a, b)]
                    if (
                        not has_clearance(grid, x, y)
                        or hypot(x - truth[0][0], y - truth[0][1]) < 0.65
                    ):
                        raise ValueError('벽·가구·현재 A1 위치에서 더 떨어진 구간을 선택하세요.')
                if self.state is None:
                    await asyncio.to_thread(
                        self.request, 'create', EntityFactory(sdf=self.model(*a))
                    )
                self.agent = None
                self.state = {
                    'mode': 'shuttle',
                    'a': a,
                    'b': b,
                    'position': a,
                    'paused': False,
                    'length': length,
                }
                self.elapsed = 0.0
                self.last = self.clock
            elif action == 'pause' and self.state:
                self.state['paused'] = not self.state['paused']
                self.last = self.clock
            elif action == 'remove' and self.state:
                await asyncio.to_thread(
                    self.request, 'remove', Entity(name=self.name, type=Entity.MODEL)
                )
                self.state = self.agent = None
            else:
                raise ValueError('먼저 보행자를 배치하세요.')

    async def move(self):
        from gz.msgs10.pose_pb2 import Pose

        while True:
            await asyncio.sleep(0.05)
            async with self.lock:
                s = self.state
                if not s or s['paused'] or self.last == self.clock:
                    continue
                dt = min(0.2, max(0, self.clock - self.last))
                self.last = self.clock
                truth = self.bridge.truth
                if not truth or monotonic() - truth[1] > 1.5:
                    s['paused'] = True
                    continue
                if self.agent:
                    rx, ry, yaw_robot = truth[0]
                    odom = self.bridge.fresh('odom', monotonic(), 1.0)
                    v = odom.twist.twist.linear.x if odom else 0.0
                    while dt > 1e-8:
                        step = min(dt, 0.05)
                        self.agent.step(step, (rx, ry), (v * cos(yaw_robot), v * sin(yaw_robot)))
                        dt -= step
                    x, y = self.agent.pos
                    angle = self.agent.heading
                else:
                    self.elapsed += dt
                    phase = self.elapsed * 0.45 / s['length'] % 2
                    x, y = [u + (v - u) * (1 - abs(phase - 1)) for u, v in zip(s['a'], s['b'])]
                    if hypot(x - truth[0][0], y - truth[0][1]) < 0.6:
                        s['paused'] = True
                        continue
                    angle = atan2(s['b'][1] - s['a'][1], s['b'][0] - s['a'][0]) + (
                        3.14159265 if phase > 1 else 0
                    )
                msg = Pose(name=self.name)
                msg.position.x, msg.position.y = float(x), float(y)
                msg.orientation.z, msg.orientation.w = sin(angle / 2), cos(angle / 2)
                try:
                    await asyncio.to_thread(self.request, 'set_pose', msg)
                    if self.agent:
                        s.update(self.agent.status())
                    else:
                        s['position'] = [x, y]
                except ValueError:
                    s['paused'] = True

    async def lifecycle(self, app):
        task = asyncio.create_task(self.move())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if self.state:
                try:
                    await self.change({'action': 'remove'})
                except ValueError as error:
                    logging.warning('Could not remove pedestrian on shutdown: %s', error)

    async def handle(self, request):
        try:
            if request.content_type != 'application/json':
                raise ValueError('JSON 요청이 필요합니다.')
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError('잘못된 요청')
            await self.change(body)
            return web.json_response({'walker': self.state})
        except ValueError as exc:
            return web.json_response({'error': str(exc)}, status=400)


class LabBridge(Viewer):
    def __init__(self):
        super().__init__(name='a1_lab_bridge_social', camera=False)
        self.truth = None
        self.walker = Walker(self)
        self.samples = {}
        self.map_event = None
        self.costmap_event = None
        self.costmap_at = 0.0
        self.last_frame = b''
        self.last_snapshot = None
        self.last_frame_at = 0.0
        self.seq = 0
        self.transforms = Buffer()
        self.listener = TransformListener(self.transforms, self)
        for key, (topic, msg_type) in TOPICS.items():
            self.create_subscription(
                msg_type,
                topic,
                lambda msg, name=key: self.save(name, msg),
                qos_profile_sensor_data,
            )
        self.create_subscription(
            OccupancyGrid, '/global_costmap/costmap', self.on_costmap, qos_profile_sensor_data
        )

    def on_pose(self, message):
        pose = message.pose
        self.truth = ((pose.position.x, pose.position.y, yaw(pose.orientation)), monotonic())

    def on_map(self, message):
        super().on_map(message)
        info = message.info
        if self.grid is not message:
            return
        self.map_event = event(
            'map',
            {
                'width': info.width,
                'height': info.height,
                'resolution': info.resolution,
                'origin': [
                    info.origin.position.x,
                    info.origin.position.y,
                    yaw(info.origin.orientation),
                ],
                'cells': b64encode(message.data).decode('ascii'),
            },
        )

    def on_costmap(self, message):
        info = message.info
        now = monotonic()
        if now - self.costmap_at < 0.8 or info.resolution <= 0:
            return
        transform = self.transform('map', message.header.frame_id)
        if transform is None:
            return
        point = info.origin.position
        ox, oy = self.apply(transform, point.x, point.y)
        self.costmap_event = event(
            'costmap',
            {
                'width': info.width,
                'height': info.height,
                'resolution': info.resolution,
                'origin': [ox, oy, transform[2] + yaw(info.origin.orientation)],
                'cells': b64encode(zlib.compress(message.data, level=3)).decode('ascii'),
            },
        )
        self.costmap_at = now

    def save(self, key, message):
        self.samples[key] = (message, monotonic())

    def fresh(self, name, now, seconds):
        sample = self.samples.get(name)
        return sample[0] if sample is not None and now - sample[1] <= seconds else None

    def transform(self, target, source):
        if not source:
            return None
        if source == target:
            return 0.0, 0.0, 0.0
        try:
            tf = self.transforms.lookup_transform(target, source, Time()).transform
        except TransformException:
            return None
        return tf.translation.x, tf.translation.y, yaw(tf.rotation)

    @staticmethod
    def apply(transform, x, y):
        tx, ty, a = transform
        return tx + x * cos(a) - y * sin(a), ty + x * sin(a) + y * cos(a)

    def path(self, data):
        if data is None or not data.poses:
            return []
        tf = self.transform('map', data.header.frame_id)
        if tf is None:
            return []
        poses = data.poses
        stride = max(1, (len(poses) - 1) // 130 + 1)
        points = [self.apply(tf, p.pose.position.x, p.pose.position.y) for p in poses[:-1:stride]]
        last = poses[-1].pose.position
        points.append(self.apply(tf, last.x, last.y))
        return [[round(x, 3), round(y, 3)] for x, y in points if isfinite(x) and isfinite(y)]

    def laser(self, scan, pose):
        if scan is None:
            return None
        values = [
            r if isfinite(r) and scan.range_min <= r <= scan.range_max else None
            for r in scan.ranges
        ]
        hits = [r for r in values if r is not None]
        beam = {
            'min': clean(min(hits)) if hits else None,
            'count': len(values),
            'max': clean(scan.range_max),
            'ranges': [clean(r) if r is not None else None for r in values],
            'valid': len(hits),
            'rangeMin': clean(scan.range_min),
            'angleMin': clean(scan.angle_min, 6),
            'angleStep': clean(scan.angle_increment, 7),
            'frame': scan.header.frame_id,
            'origin': None,
            'heading': None,
            'points': [],
        }
        tf = self.transform('base_link', scan.header.frame_id) if pose is not None else None
        if tf is None:
            return beam
        px, py = self.apply(pose, tf[0], tf[1])
        beam['origin'] = [round(px, 3), round(py, 3)]
        heading = pose[2] + tf[2]
        beam['heading'] = clean(heading, 6)
        for i, distance in enumerate(values):
            if i % 3 or distance is None:
                continue
            a = heading + scan.angle_min + i * scan.angle_increment
            beam['points'].append(
                [round(px + distance * cos(a), 3), round(py + distance * sin(a), 3)]
            )
        return beam

    def candidate_points(self, data):
        if data is None:
            return {'count': 0, 'points': []}
        markers = [
            item
            for item in data.markers
            if item.ns == 'Candidate Trajectories' and item.action == Marker.ADD
        ]
        transforms = {}
        points = []
        stride = max(1, (len(markers) + 359) // 360)
        for marker in markers[::stride]:
            frame = marker.header.frame_id
            if frame not in transforms:
                transforms[frame] = self.transform('map', frame)
            tf = transforms[frame]
            if tf is None:
                continue
            pt = marker.pose.position
            x, y = self.apply(tf, pt.x, pt.y)
            if isfinite(x) and isfinite(y):
                points.append([round(x, 3), round(y, 3)])
        return {'count': len(markers), 'points': points}

    @staticmethod
    def path_info(data):
        if data is None:
            return None
        points = [pose.pose.position for pose in data.poses]
        length = sum(hypot(b.x - a.x, b.y - a.y) for a, b in zip(points, points[1:]))
        return {'count': len(points), 'length': clean(length), 'frame': data.header.frame_id}

    def snapshot(self, now):
        self.seq += 1
        truth = self.truth
        pose = truth[0] if truth is not None and now - truth[1] <= 1.5 else None
        pose = pose if pose is not None and all(isfinite(v) for v in pose) else None
        report = self.status
        mission = report[0] if report is not None and now - report[1] <= 2.5 else {}
        joints = self.fresh('wheels', now, 1.5)
        rates = dict(zip(joints.name, joints.velocity)) if joints else {}
        angles = dict(zip(joints.name, joints.position)) if joints else {}
        odom = self.fresh('odom', now, 1.5)
        plan = self.fresh('plan', now, 3.0)
        optimal = self.fresh('mppi', now, 1.0)
        cmds = {}
        for name in ('controller', 'smoothed', 'drive'):
            twist = self.fresh(name, now, 1.5)
            cmds[name] = [clean(twist.linear.x), clean(twist.angular.z)] if twist else None
        return {
            'seq': self.seq,
            'walker': self.walker.state,
            'walkerEnabled': True,
            'autoEnabled': True,
            'pose': [round(v, 4) for v in pose] if pose is not None else None,
            'ready': pose is not None and self.ready(),
            'mission': {key: mission.get(key) for key in ('state', 'busy', 'detail')},
            'navfn': self.path(plan),
            'mppi': self.path(optimal),
            'planInfo': self.path_info(plan),
            'optimalInfo': self.path_info(optimal),
            'candidates': self.candidate_points(self.fresh('candidates', now, 1.0)),
            'cmds': cmds,
            'costmapAge': round(now - self.costmap_at, 2) if self.costmap_at else None,
            'front': self.laser(self.fresh('front', now, 1.5), pose),
            'rear': self.laser(self.fresh('rear', now, 1.5), pose),
            'wheels': [
                {
                    'rate': clean(rates.get(name, float('nan'))),
                    'angle': clean(angles.get(name, float('nan'))),
                }
                for name in WHEELS
            ],
            'twist': [clean(odom.twist.twist.linear.x), clean(odom.twist.twist.angular.z)]
            if odom
            else None,
        }

    def telemetry_frame(self):
        now = monotonic()
        if now - self.last_frame_at >= PERIOD - 0.005:
            self.last_snapshot = self.snapshot(now)
            self.last_frame = event('sample', self.last_snapshot)
            self.last_frame_at = now
        return self.last_frame


def create_app(bridge, port, origins):
    def access(request):
        if request.host not in (f'127.0.0.1:{port}', f'localhost:{port}'):
            return None
        origin = request.headers.get('Origin')
        if origin in origins:
            return {'Access-Control-Allow-Origin': origin, 'Vary': 'Origin'}
        if origin is None and request.method == 'GET':
            return {}
        return None

    @web.middleware
    async def allow_loopback(request, handler):
        headers = access(request)
        if headers is None:
            return web.json_response(
                {'error': '이 페이지에서 Gazebo 브리지에 접근할 수 없습니다.'}, status=403
            )
        request['cors'] = headers
        response = await handler(request)
        if not response.prepared:
            response.headers.update(headers)
        return response

    async def options(_request):
        return web.Response(
            status=204,
            headers={
                'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
                'Access-Control-Allow-Headers': 'Content-Type',
                'Access-Control-Max-Age': '600',
            },
        )

    async def stream(request):
        response = web.StreamResponse(
            headers={
                'Content-Type': 'text/event-stream; charset=utf-8',
                'Cache-Control': 'no-cache, no-transform',
                'X-Accel-Buffering': 'no',
                **request['cors'],
            }
        )
        await response.prepare(request)
        previous_map, previous_costmap, previous_frame = None, None, None
        try:
            while True:
                current_map = bridge.map_event
                if current_map and previous_map is not current_map:
                    await response.write(current_map)
                    previous_map = current_map
                costmap = bridge.costmap_event
                if costmap and previous_costmap is not costmap:
                    await response.write(costmap)
                    previous_costmap = costmap
                next_frame = bridge.telemetry_frame()
                if previous_frame is not next_frame:
                    await response.write(next_frame)
                    previous_frame = next_frame
                await asyncio.sleep(PERIOD)
        except (ConnectionError, asyncio.CancelledError):
            pass
        return response

    async def state(_request):
        bridge.telemetry_frame()
        return web.json_response(bridge.last_snapshot, headers={'Cache-Control': 'no-store'})

    async def goal(request):
        if request.content_type != 'application/json':
            return web.json_response({'error': 'JSON 목표 좌표가 필요합니다.'}, status=415)
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return web.json_response({'error': '목표 좌표가 올바르지 않습니다.'}, status=400)
        truth = bridge.truth
        if truth is None or monotonic() - truth[1] > 1.5:
            return web.json_response(
                {'error': 'Gazebo 위치 데이터가 갱신될 때까지 기다리세요.'}, status=503
            )
        status, result = bridge.send_goal(body)
        return web.json_response(result, status=status)

    async def stop(request):
        if request.content_type != 'application/json':
            return web.json_response({'error': 'JSON 정지 명령이 필요합니다.'}, status=415)
        status, result = await asyncio.to_thread(bridge.stop)
        return web.json_response(result, status=status)

    app = web.Application(middlewares=[allow_loopback], client_max_size=4096)
    app.cleanup_ctx.append(bridge.walker.lifecycle)
    app.router.add_post('/api/lab/walker', bridge.walker.handle)
    app.router.add_get('/api/lab/stream', stream)
    app.router.add_get('/api/lab/state', state)
    app.router.add_post('/api/lab/goal', goal)
    app.router.add_post('/api/lab/stop', stop)
    app.router.add_route('OPTIONS', '/api/lab/{path:goal|stop|walker}', options)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8812)
    parser.add_argument(
        '--origin',
        action='append',
        help='Allowed browser origin. Repeat for another local server.',
    )
    parser.add_argument(
        '--mppi-traces',
        action='store_true',
        help='Enable sparse Nav2 diagnostics if an existing viewer does not manage them.',
    )
    args = parser.parse_args()
    origins = args.origin or ['http://127.0.0.1:8876', 'http://localhost:8876']
    if not 1 <= args.port <= 65535:
        parser.error('--port must be in the range 1…65535')
    # Let aiohttp handle termination while ROS remains available for cleanup.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    bridge = LabBridge()

    def spin():
        try:
            rclpy.spin(bridge)
        except ExternalShutdownException:
            pass

    thread = Thread(target=spin, daemon=True)
    thread.start()
    trace = None
    try:
        if args.mppi_traces:
            from namuhx_a1_gazebo.visualization.viser_diagnostics import MppiTrace

            trace = MppiTrace(bridge)
            trace.start()
        web.run_app(
            create_app(bridge, args.port, origins),
            host='127.0.0.1',
            port=args.port,
            access_log=None,
            shutdown_timeout=1,
        )
    finally:
        try:
            if trace:
                trace.restore()
        finally:
            rclpy.try_shutdown()
            thread.join(timeout=3)
            bridge.destroy_node()


if __name__ == '__main__':
    main()

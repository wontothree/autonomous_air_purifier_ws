#!/usr/bin/env python3
"""Live Viser view of the running Gazebo Small House and its ROS navigation controls."""

import argparse
import asyncio
from contextlib import ExitStack
from math import atan2, cos, radians, sin
from pathlib import Path
from signal import SIGTERM
from threading import Thread
from time import monotonic

from aiohttp import ClientError, ClientSession, web, WSMsgType
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions
from namuhx_a1_gazebo.visualization.viewer import Viewer
from namuhx_a1_gazebo.visualization.viser_assets import export_scene, gazebo_scene
from namuhx_a1_gazebo.visualization.viser_diagnostics import (
    MppiTrace,
    Overlays,
    PALETTE,
    pose_values,
    set_markdown,
    Telemetry,
    WHEELS,
)
from namuhx_a1_gazebo.visualization.viser_mission import TrackingBoard
from namuhx_a1_gazebo.visualization.viser_pedestrian import WalkingFigure
import viser

ORBIT_POSITION = (0.0, -6.0, 23.0)
ORBIT_LOOK_AT = (0.0, 0.0, 0.40)
# A top view keeps the local grid and covariance visible on a phone. Each
# offset frames the data at its own scale, from scan hits down to centimeters.
INSPECTION_VIEWS = {
    'lidar': (0.0, -1.7, 9.0),
    'control': (0.0, -0.95, 4.9),
    'amcl': (0.0, -0.7, 3.3),
}
PHASES = {
    'idle': '목표 대기',
    'tracking': '이동 중',
    'settling': '정차 확인',
    'arrived': '도착',
    'stopping': '정지 중',
    'stopped': '정지',
    'failed': '이동 실패',
}


def floor_goal(origin, direction):
    """Intersect the viewer ray with the map plane, excluding backward hits."""
    o, d = np.asarray(origin), np.asarray(direction)
    if (
        o.shape != (3,)
        or d.shape != (3,)
        or not np.isfinite([o, d]).all()
        or o[2] <= 0.0
        or d[2] >= -1e-5
    ):
        return None
    point = o - (o[2] / d[2]) * d
    return float(point[0]), float(point[1])


class OrbitROS(Viewer):
    def __init__(self):
        super().__init__(name='a1_viser_viewer', camera=False)
        self.pose = None

    def on_pose(self, message):
        p = message.pose.position
        q = message.pose.orientation
        self.pose = ((p.x, p.y, p.z), (q.w, q.x, q.y, q.z), monotonic())


class Orbit:
    def __init__(self, ros, server, assets, model, telemetry, trace_error=None):
        self.ros, self.server = ros, server
        self.telemetry = telemetry
        self.trace_error = trace_error
        self.camera_mode = {}
        self.inspection = {}
        self.previous_pose = None
        self.previous_dynamic = None
        self.notice = (None, False, 0.0)
        server.scene.set_up_direction('+z')
        server.scene.world_axes.visible = False
        server.initial_camera.position = ORBIT_POSITION
        server.initial_camera.look_at = ORBIT_LOOK_AT
        server.initial_camera.fov = radians(48.0)
        server.gui.main_panel.dock_right()
        server.gui.configure_theme(
            dark_mode=True,
            control_width='small',
            show_share_button=False,
            brand_color=(92, 205, 168),
        )
        server.scene.add_glb('/house', (assets / 'house.glb').read_bytes())
        self.exterior = server.scene.add_glb(
            '/exterior', (assets / 'exterior.glb').read_bytes(), visible=False
        )
        self.walker = WalkingFigure(server.scene)
        self.walker_status = server.gui.add_markdown('')
        self.robot = server.scene.add_frame('/a1', show_axes=False, visible=False)
        self.links = {}
        for link in model.link:
            position, orientation = pose_values(link.pose)
            name = f'/a1/{link.name}'
            self.links[link.name] = server.scene.add_glb(
                name,
                (assets / f'{link.name}.glb').read_bytes(),
                position=position,
                wxyz=orientation,
            )
        self.robot_label = server.scene.add_label(
            '/a1/label', 'A1', position=(0.0, 0.0, 0.85), anchor='bottom-center'
        )
        for side, name in WHEELS.items():
            # The main wheel cylinders are symmetric. Mark both faces in their rotating link frame.
            spokes = [[(0.012, 0.0, z), (0.046, 0.0, z)] for z in (-0.016, 0.016)]
            server.scene.add_line_segments(
                f'/a1/{name}_link/spoke',
                points=np.asarray(spokes),
                colors=PALETTE[side],
                thickness=4.0,
                thickness_units='screen',
            )
        self.status = server.gui.add_markdown('Gazebo 연결 중')
        self.feedback = server.gui.add_markdown('')
        server.gui.add_markdown(
            '드래그로 회전 · 휠로 확대\n\n**빈 바닥을 클릭하거나 탭**하면 그곳으로 이동합니다.'
        )
        with server.gui.add_folder('카메라'):
            orbit = server.gui.add_button('집 전체 보기')
            follow = server.gui.add_button('A1 따라가기')
            person_view = server.gui.add_button('보행자 따라가기')
            wheels = server.gui.add_button('바퀴 가까이 보기')
            body = server.gui.add_checkbox('차체 보이기', initial_value=True)
            walls = server.gui.add_checkbox('외벽 보이기', initial_value=False)
        self.board = TrackingBoard(server.scene)
        self.add_navigation()
        self.overlays = Overlays(server, telemetry)

        def show_body(visible):
            self.links['base_link'].visible = visible
            self.robot_label.visible = visible

        @orbit.on_click
        def _orbit(event):
            self.camera_mode[event.client_id] = 'house'
            body.value = True
            show_body(True)
            if event.client:
                with event.client.atomic():
                    event.client.camera.position = ORBIT_POSITION
                    event.client.camera.look_at = ORBIT_LOOK_AT

        @person_view.on_click
        def _person_view(event):
            self.camera_mode[event.client_id] = 'pedestrian'

        @follow.on_click
        def _follow(event):
            self.camera_mode[event.client_id] = 'follow'
            body.value = True
            show_body(True)
            if event.client and self.ros.pose:
                self.move_camera(event.client, self.ros.pose, 'follow')

        @wheels.on_click
        def _wheels(event):
            self.camera_mode[event.client_id] = 'wheels'
            body.value = False
            show_body(False)
            if event.client and self.ros.pose:
                self.move_camera(event.client, self.ros.pose, 'wheels')

        @body.on_update
        def _body(_):
            show_body(body.value)

        @walls.on_update
        def _walls(_):
            self.exterior.visible = walls.value

        @server.on_client_disconnect
        def _disconnect(client):
            self.camera_mode.pop(client.client_id, None)
            self.inspection.pop(client.client_id, None)

    def layer_snapshot(self):
        # Viser controls and the dashboard operate on the same scene. A snapshot
        # must own its dictionaries so the cached JSON detects subsequent edits.
        layers = {key: handle.value for key, handle in self.overlays.layers.items()}
        state = {
            key: 'off'
            if not enabled
            else 'live'
            if self.overlays.layer_state.get(key) == 'live'
            else 'waiting'
            for key, enabled in layers.items()
        }
        error = self.trace_error if layers['mppi'] else None
        if error:
            state['mppi'] = 'error'
        return {'layers': layers, 'layer_state': state, 'layer_error': error}

    def inspect_robot(self, position, view):
        # A manually selected Viser camera takes precedence. Translate the
        # view with the robot without undoing the user's pinch zoom or orbit.
        center = np.array([position[0], position[1], 0.2])
        for client_id, client in self.server.get_clients().items():
            if client_id in self.camera_mode:
                continue
            previous = self.inspection.get(client_id)
            if previous is None and view is None:
                continue
            camera = client.camera
            with client.atomic():
                if view is None:
                    camera.position = ORBIT_POSITION
                    camera.look_at = ORBIT_LOOK_AT
                    self.inspection.pop(client_id, None)
                elif previous is None or previous[0] != view:
                    camera.position = center + INSPECTION_VIEWS[view]
                    camera.look_at = center
                    self.inspection[client_id] = (view, center)
                elif np.linalg.norm(center - previous[1]) > 0.015:
                    camera.position = center + (camera.position - camera.look_at)
                    self.inspection[client_id] = (view, center)

    def add_navigation(self):
        stop = self.server.gui.add_button('정지', color='red')

        @stop.on_click
        def _stop(_):
            self.stop()

        @self.server.scene.on_click()
        async def _place(event):
            # Viser dispatches async handlers in order on its own event loop.
            self.place(event.ray_origin, event.ray_direction)

    def notify(self, text, error=False):
        self.notice = (text, error, monotonic() + 4.0)

    def place(self, origin, direction):
        goal = floor_goal(origin, direction)
        if goal is None:
            self.notify('위에서 집 안의 빈 바닥을 선택하세요.', True)
            return
        if not self.board.connected:
            self.notify('시뮬레이터 연결을 기다려 주세요.', True)
            return
        x, y = goal
        code, response = self.ros.send_goal({'x': x, 'y': y})
        if code == 202:
            self.notify(f'목표 전송 · ({x:.2f}, {y:.2f}) m')
        else:
            self.notify(response['error'], True)

    def stop(self):
        code, response = self.ros.stop()
        if code == 200:
            self.notify('정지를 요청했습니다.')
        else:
            self.notify(response['error'], True)
        return code, response

    def snapshot(self):
        text, error, expiry = self.notice
        active = monotonic() < expiry
        return {
            **self.layer_snapshot(),
            'ready': self.board.connected and self.ros.ready(),
            'feedback': text if active else None,
            'feedback_error': active and error,
        }

    @staticmethod
    def move_camera(client, pose, mode):
        (x, y, z), (w, qx, qy, qz), _ = pose
        yaw = atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))
        forward = np.array([cos(yaw), sin(yaw), 0.0])
        side = np.array([-forward[1], forward[0], 0.0])
        base = np.array([x, y, z])
        with client.atomic():
            if mode == 'wheels':
                client.camera.position = base + 0.45 * forward + 0.60 * side + (0.0, 0.0, 0.26)
                client.camera.look_at = base + (0.0, 0.0, 0.08)
            else:
                client.camera.position = base - 1.80 * forward + 0.45 * side + (0.0, 0.0, 1.28)
                client.camera.look_at = base + 0.65 * forward + (0.0, 0.0, 0.32)

    def tick(self):
        pose = self.ros.pose
        walker = self.telemetry.walker
        sample = walker[0] if walker and monotonic() - walker[1] < 2.5 else None
        with self.server.atomic():
            self.walker.update(sample)
        if sample:
            (x, y, z), _ = sample
            set_markdown(self.walker_status, f'**보행자** · ({x:.2f}, {y:.2f}) m')
            for client_id, client in self.server.get_clients().items():
                if self.camera_mode.get(client_id) == 'pedestrian':
                    with client.atomic():
                        client.camera.position = (x + 0.8, y - 3.8, z + 5.4)
                        client.camera.look_at = (x, y, z + 0.7)
        elif self.walker_status.content:
            self.walker_status.content = ''
        dynamics = self.telemetry.dynamic
        if dynamics and monotonic() - dynamics[1] < 1.0:
            links, sample_at = dynamics
            pose = (*links['a1'], sample_at)
            if dynamics is not self.previous_dynamic:
                self.previous_dynamic = dynamics
                with self.server.atomic():
                    for name, handle in self.links.items():
                        if name in links:
                            handle.position, handle.wxyz = links[name]
        if pose:
            position, orientation, stamp = pose
            changed = self.previous_pose != (position, orientation)
            if changed:
                self.previous_pose = position, orientation
                with self.server.atomic():
                    self.robot.position = position
                    self.robot.wxyz = orientation
                    self.robot.visible = True
                for client_id, client in self.server.get_clients().items():
                    if (mode := self.camera_mode.get(client_id)) in ('follow', 'wheels'):
                        self.move_camera(client, pose, mode)
            now = monotonic()
            report = self.ros.status
            status = report[0] if report and now - report[1] < 2.5 else {}
            phase = PHASES.get(status.get('state'), 'Nav2 연결 중')
            notice, _, expiry = self.notice
            set_markdown(self.feedback, notice if now < expiry else '')
            live = now - stamp < 2.5
            link = 'Gazebo 실시간' if live else 'Gazebo 연결 끊김'
            text = f'**{link}** · {phase}  \nA1 ({position[0]:.2f}, {position[1]:.2f}) m'
            set_markdown(self.status, text)
            self.board.observe(status, position, live)
            self.overlays.tick(position if live else None)
            layers = self.overlays.layers
            view = (
                'control'
                if layers['mppi'].value or layers['local_costmap'].value
                else 'lidar'
                if layers['lidar'].value
                else 'amcl'
                if layers['amcl'].value
                else None
            )
            self.robot_label.visible = view is None and self.links['base_link'].visible
            if live:
                self.inspect_robot(position, view)


async def copy_websocket(source, destination):
    async for message in source:
        if message.type == WSMsgType.BINARY:
            await destination.send_bytes(message.data)
        elif message.type == WSMsgType.TEXT:
            await destination.send_str(message.data)


# Viser 1.1.1 handles drag thresholds but tracks only the first pointer.
# A stationary finger during a pinch is not a goal. Cancel only the pending
# scene click at window level, leaving camera controls on the canvas intact.
TOUCH_GUARD = b"""<script>
(() => {
  const pointers = new Set();
  let pinch = false;
  window.addEventListener('pointerdown', e => {
    if (e.pointerType !== 'touch') return;
    pointers.add(e.pointerId);
    if (pointers.size > 1) pinch = true;
    const canvas = e.target;
    if (canvas instanceof HTMLCanvasElement && canvas.hasPointerCapture(e.pointerId))
      canvas.releasePointerCapture(e.pointerId);
  }, true);
  window.addEventListener('pointerup', e => {
    if (!pointers.delete(e.pointerId)) return;
    if (pinch) window.dispatchEvent(new PointerEvent('pointercancel', {pointerId:e.pointerId}));
    if (!pointers.size) pinch = false;
  }, true);
  window.addEventListener('pointercancel', e => {
    pointers.delete(e.pointerId);
    if (!pointers.size) pinch = false;
  }, true);
  window.addEventListener('blur', () => {pointers.clear(); pinch = false;});
})();
</script>"""


def dashboard(orbit, session):
    """Expose the Viser websocket and tracking controls on one local origin."""
    backend = f'http://127.0.0.1:{orbit.server.get_port()}'

    @web.middleware
    async def local_only(request, handler):
        host = request.host
        name, separator, port = host.partition(':')
        if name not in ('127.0.0.1', 'localhost') or (separator and not port.isdecimal()):
            raise web.HTTPForbidden()
        if request.method == 'POST' or request.headers.get('Upgrade', '').lower() == 'websocket':
            if request.headers.get('Origin') != f'http://{host}':
                raise web.HTTPForbidden()
        response = await handler(request)
        if not response.prepared:
            response.headers['X-Frame-Options'] = 'SAMEORIGIN'
            response.headers['X-Content-Type-Options'] = 'nosniff'
        return response

    async def websocket(request):
        offered = tuple(
            p.strip()
            for p in request.headers.get('Sec-WebSocket-Protocol', '').split(',')
            if p.strip()
        )
        async with session.ws_connect(
            backend + '/', protocols=offered, max_msg_size=0
        ) as upstream:
            selected = (upstream.protocol,) if upstream.protocol else ()
            downstream = web.WebSocketResponse(protocols=selected, max_msg_size=0, compress=False)
            await downstream.prepare(request)
            pumps = [
                asyncio.create_task(copy_websocket(a, b))
                for a, b in ((upstream, downstream), (downstream, upstream))
            ]
            try:
                await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for pump in pumps:
                    pump.cancel()
                await asyncio.gather(*pumps, return_exceptions=True)
            return downstream

    async def proxy(request):
        snapshot = orbit.snapshot() if request.path == '/api/tracking' else None
        if (asset := orbit.board.response(request.path, snapshot)) is not None:
            return asset
        try:
            if request.headers.get('Upgrade', '').lower() == 'websocket':
                return await websocket(request)
            target = backend + request.rel_url.raw_path_qs
            async with session.get(target, allow_redirects=False) as response:
                body = await response.read()
                if request.path == '/':
                    body = body.replace(b'</head>', TOUCH_GUARD + b'</head>', 1)
                if request.path == '/' and request.query.get('map') == '1':
                    # Viser 1.1.1 opens a bottom sheet on narrow screens. Keep the
                    # embedded map clear without removing controls from the full view.
                    style = (
                        b'<style>@media(max-width:520px){[style*="position: fixed"]'
                        b'[style*="max-height: 60%"][style*="width: 20em"]'
                        b'{display:none!important}}'
                        b'</style>'
                    )
                    body = body.replace(b'</head>', style + b'</head>', 1)
                return web.Response(
                    status=response.status,
                    body=body,
                    headers={
                        'Content-Type': response.headers.get(
                            'Content-Type', 'application/octet-stream'
                        ),
                    },
                )
        except (ClientError, TimeoutError) as error:
            raise web.HTTPServiceUnavailable(
                text='3D 화면을 불러올 수 없습니다. 잠시 후 다시 연결하세요.'
            ) from error

    async def command(request):
        try:
            status, data = await asyncio.to_thread(orbit.stop)
        except RuntimeError:
            return web.json_response({'error': 'ROS 정지 서비스 연결을 확인하세요.'}, status=503)
        return web.json_response(data, status=status)

    async def change_layers(request):
        if request.content_type != 'application/json':
            return web.json_response({'error': 'JSON 형식으로 레이어를 지정하세요.'}, status=415)
        try:
            changes = await request.json()
        except (ValueError, RecursionError, LookupError):
            return web.json_response({'error': '레이어 요청을 읽을 수 없습니다.'}, status=400)
        controls = orbit.overlays.layers
        if (
            not isinstance(changes, dict)
            or not changes
            or any(
                key not in controls or not isinstance(value, bool)
                for key, value in changes.items()
            )
        ):
            return web.json_response(
                {'error': '레이어 이름과 켜기·끄기 값을 확인하세요.'}, status=400
            )
        # Only change presentation. In particular, never send Nav2 parameters
        # or navigation commands from a layer toggle.
        with orbit.server.atomic():
            for key, enabled in changes.items():
                controls[key].value = enabled
        return web.json_response(orbit.layer_snapshot())

    app = web.Application(middlewares=[local_only], client_max_size=4096)
    app.router.add_post('/api/tracking/stop', command)
    app.router.add_post('/api/tracking/layers', change_layers)
    app.router.add_get('/{path:.*}', proxy)
    return app


async def serve(orbit, port):
    async with ClientSession() as session:
        runner = web.AppRunner(dashboard(orbit, session), access_log=None, shutdown_timeout=1.0)
        await runner.setup()
        try:
            await web.TCPSite(runner, '127.0.0.1', port).start()
            print(f'목표 추적 대시보드 http://127.0.0.1:{port}/mission', flush=True)
            print(f'Viser 3D http://127.0.0.1:{port}/', flush=True)
            while rclpy.ok():
                orbit.tick()
                await asyncio.sleep(0.05)
        finally:
            await runner.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8810)
    parser.add_argument('--world', default='default')
    parser.add_argument('--assets-dir', type=Path, required=True)
    parser.add_argument(
        '--mppi-traces',
        action='store_true',
        help='Enable sparse MPPI diagnostics during this viewer session',
    )
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('--port must be in the range 1…65535')
    try:
        run_viewer(args)
    except (RuntimeError, OSError, ValueError) as error:
        raise SystemExit(f'A1 뷰어 시작 또는 실행 실패 · {error}') from error


def run_viewer(args):
    model = export_scene(gazebo_scene(args.world), args.assets_dir)
    with ExitStack() as cleanup:
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        spinner = None
        try:
            ros = OrbitROS()
            cleanup.callback(ros.destroy_node)
            telemetry = Telemetry(ros, args.world, model)
            server = viser.ViserServer(host='127.0.0.1', port=0, label='A1 · Gazebo Small House')
            cleanup.callback(server.stop)

            def spin():
                try:
                    rclpy.spin(ros)
                except ExternalShutdownException:
                    pass

            spinner = Thread(target=spin, daemon=True)
            spinner.start()
            spin_viewer(args, model, ros, telemetry, server)
        finally:
            rclpy.try_shutdown()
            if spinner and spinner.is_alive():
                spinner.join(timeout=2.0)


def spin_viewer(args, model, ros, telemetry, server):
    traces = MppiTrace(ros)
    trace_error = None

    async def run():
        task = asyncio.current_task()
        asyncio.get_running_loop().add_signal_handler(SIGTERM, task.cancel)
        await serve(Orbit(ros, server, args.assets_dir, model, telemetry, trace_error), args.port)

    try:
        try:
            if args.mppi_traces:
                traces.start()
                print('MPPI sparse traces enabled', flush=True)
            elif not traces.values()['FollowPath.visualize'].bool_value:
                trace_error = (
                    'MPPI 출력이 꺼져 있습니다. 시뮬레이션 시작 시 --mppi-traces를 사용하세요.'
                )
        except RuntimeError as error:
            trace_error = 'MPPI 진단 설정을 확인할 수 없습니다.'
            print(f'MPPI traces unavailable: {error}', flush=True)
        asyncio.run(run())
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        try:
            traces.restore()
        except RuntimeError as error:
            print(f'Could not restore MPPI visualization settings: {error}', flush=True)


if __name__ == '__main__':
    main()

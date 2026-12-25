"""Test point tracking, overlays and dashboard commands without running ROS or Viser."""

from contextlib import nullcontext
import json
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from aiohttp.test_utils import TestClient, TestServer
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid
import numpy as np
from namuhx_a1_gazebo.visualization.viewer import Viewer
from namuhx_a1_gazebo.visualization.viser_diagnostics import covariance_ellipse, Overlays
from namuhx_a1_gazebo.visualization.viser_mission import TrackingBoard
from namuhx_a1_gazebo.visualization.viser_viewer import dashboard, floor_goal, Orbit
from sensor_msgs.msg import LaserScan


class Scene:
    def __init__(self):
        self.lines = {}

    def add_icosphere(self, name, **props):
        return SimpleNamespace(**props)

    def add_label(self, name, text, **props):
        return SimpleNamespace(text=text, **props)

    def add_line_segments(self, name, **props):
        # Retain the NumPy view just as an asynchronous consumer might.
        handle = SimpleNamespace(remove=lambda: self.lines.pop(name), **props)
        self.lines[name] = handle
        return handle


class DashboardTest(unittest.TestCase):
    def setUp(self):
        self.scene = Scene()
        self.board = TrackingBoard(self.scene)

    def sample(self, x, target=(7.0, -2.5), phase='tracking'):
        status = {
            'state': phase,
            'busy': phase in ('tracking', 'settling'),
            'target': list(target),
            'detail': None,
        }
        self.board.observe(status, (x, 0.0, 0.0), True)

    def payload(self):
        return json.loads(self.board.response('/api/tracking', {}).body)

    def test_full_batches_keep_their_geometry(self):
        for i in range(140):
            self.sample(i / 10)
        pieces = [handle.points for handle in self.scene.lines.values()]
        self.assertEqual([len(piece) for piece in pieces], [64, 64, 11])
        segments = np.concatenate(pieces)
        np.testing.assert_allclose(segments[:, 0, 0], np.arange(139) / 10)
        np.testing.assert_allclose(segments[:, 1, 0], np.arange(1, 140) / 10)

    def test_new_goal_clears_route_and_old_waypoint(self):
        self.sample(0.0)
        self.sample(0.2)
        self.assertEqual(len(self.scene.lines), 1)
        goal = (-1.5, 2.0)
        self.sample(3.0, goal)
        self.assertFalse(self.scene.lines)
        self.assertEqual(self.payload()['status']['target'], list(goal))
        self.assertEqual(self.board.target.position[:2], goal)
        self.sample(3.1, goal, 'settling')
        points = next(iter(self.scene.lines.values())).points
        np.testing.assert_allclose(points[:, :, 0], [[3.0, 3.1]])

    def test_completed_route_is_visible_until_next_click_even_at_same_target(self):
        self.sample(0.0)
        self.sample(0.2)
        self.sample(0.4, phase='arrived')
        self.assertFalse(self.board.target.visible)
        self.assertEqual(len(self.scene.lines), 1)
        self.sample(0.6)
        self.assertTrue(self.board.target.visible)
        self.assertFalse(self.scene.lines)

    def test_missing_pose_or_status_breaks_the_route(self):
        self.sample(0.0)
        self.board.observe(self.board.status, (0.0, 0.0, 0.0), False)
        self.assertFalse(self.payload()['connected'])
        self.assertIsNone(self.payload()['position'])
        self.assertFalse(self.board.target.visible)
        self.sample(0.5)
        self.assertFalse(self.scene.lines)
        self.board.observe({}, (0.5, 0.0, 0.0), True)
        self.assertFalse(self.payload()['connected'])
        self.assertFalse(self.board.target.visible)
        self.sample(1.0)
        self.assertTrue(self.board.target.visible)
        self.assertFalse(self.scene.lines)
        self.sample(1.1)
        self.assertEqual(len(self.scene.lines), 1)


class FloorClickTest(unittest.TestCase):
    def setUp(self):
        self.orbit = Orbit.__new__(Orbit)
        self.orbit.board = TrackingBoard(Scene())
        self.orbit.board.observe({'state': 'idle'}, (0.0, 0.0, 0.0), True)
        self.orbit.ros = MagicMock()

    def test_intersection_sends_one_goal_without_moving_marker_before_ros_confirmation(self):
        origin, direction = (1.0, 2.0, 4.0), (1.0, -3.0, -2.0)
        self.assertEqual(floor_goal(origin, direction), (3.0, -4.0))
        self.orbit.ros.send_goal.return_value = 202, {'goal': [3.0, -4.0]}
        self.orbit.place(origin, direction)
        self.orbit.ros.send_goal.assert_called_once_with({'x': 3.0, 'y': -4.0})
        self.assertFalse(self.orbit.notice[1])
        self.assertFalse(self.orbit.board.target.visible)

    def test_invalid_rays_and_disconnected_clicks_never_send_goals(self):
        down = (0.0, 0.0, -1.0)
        above = (1.0, 2.0, 3.0)
        for origin, direction in (
            (above, (0.0, 0.0, 1.0)),
            (above, (1.0, 0.0, 0.0)),
            (above, (1.0, 0.0, -1e-7)),
            ((0.0, 0.0, -1.0), down),
            ((0.0, 0.0, 0.0), down),
            ((0.0, 0.0), down),
            ((float('nan'), 0.0, 1.0), down),
            (above, (float('inf'), 0.0, -1.0)),
        ):
            with self.subTest(origin=origin, direction=direction):
                self.assertIsNone(floor_goal(origin, direction))
                self.orbit.place(origin, direction)
                self.assertTrue(self.orbit.notice[1])
        self.orbit.board.observe({}, above, False)
        self.orbit.place(above, down)
        self.assertTrue(self.orbit.notice[1])
        self.orbit.ros.send_goal.assert_not_called()

    def test_rejected_click_reports_reason_and_keeps_current_target(self):
        self.orbit.board.observe(
            {'state': 'tracking', 'target': [1.0, 2.0]}, (0.0, 0.0, 0.0), True
        )
        self.orbit.ros.send_goal.return_value = 422, {'error': 'blocked'}
        self.orbit.place((3.0, 2.0, 4.0), (0.0, 0.0, -1.0))
        self.assertEqual(self.orbit.notice[:2], ('blocked', True))
        self.assertEqual(self.orbit.board.target.position[:2], (1.0, 2.0))
        self.orbit.ros.stop.assert_not_called()


class GoalPublisherTest(unittest.TestCase):
    def setUp(self):
        self.viewer = Viewer.__new__(Viewer)
        grid = self.viewer.grid = OccupancyGrid()
        grid.info.width = grid.info.height = 20
        grid.info.resolution = 0.1
        grid.info.origin.orientation.w = 1.0
        grid.data = [0] * 400
        self.viewer.status = ({'state': 'idle'}, monotonic())
        self.viewer.goal = MagicMock()
        self.viewer.goal.get_subscription_count.return_value = 1
        self.viewer.stop_client = MagicMock()
        self.viewer.stop_client.service_is_ready.return_value = True

    def test_camera_reuses_static_jpeg_and_refreshes_liveness(self):
        from namuhx_a1_gazebo.visualization.viewer import CAMERA_SIZE

        viewer = self.viewer
        viewer.frame = viewer.last_image = None
        w, h = CAMERA_SIZE
        sample = SimpleNamespace(
            width=w, height=h, encoding='rgb8', step=w * 3, data=bytes(w * h * 3)
        )
        viewer.on_image(sample)
        index, jpeg, _ = viewer.frame
        viewer.frame = (index, jpeg, 0.0)
        with patch('namuhx_a1_gazebo.visualization.viewer.Image.frombytes') as decode:
            viewer.on_image(sample)
            decode.assert_not_called()
        self.assertEqual(viewer.frame[:2], (index, jpeg))
        self.assertGreater(viewer.frame[2], 0.0)
        sample.data = bytes([255]) * len(sample.data)
        viewer.on_image(sample)
        self.assertEqual(viewer.frame[0], index + 1)
        self.assertNotEqual(viewer.frame[1], jpeg)

    def test_stop_does_not_depend_on_goal_readiness_or_a_live_frame(self):
        viewer = self.viewer
        viewer.frame = viewer.position = None
        viewer.goal.get_subscription_count.return_value = 2
        state = viewer.state()
        self.assertFalse(state['ready'] or state['live'])
        self.assertTrue(state['stop_ready'])
        viewer.trigger = MagicMock(return_value=(200, SimpleNamespace(success=True)))
        self.assertEqual(viewer.stop(), (200, {'stop_requested': True, 'stopped': False}))
        viewer.trigger.assert_called_once_with(viewer.stop_client)
        viewer.goal.get_subscription_count.return_value = 1
        viewer.status = ({'state': 'failed', 'busy': True}, monotonic())
        self.assertFalse(viewer.ready())
        self.assertTrue(viewer.state()['stop_ready'])

    def test_blocked_and_off_map_goals_are_not_published(self):
        for cost in (-1, 100):
            self.viewer.grid.data[10 * 20 + 11] = cost
            self.assertEqual(self.viewer.send_goal({'x': 1.0, 'y': 1.0})[0], 422)
        self.assertEqual(self.viewer.send_goal({'x': 0.05, 'y': 1.0})[0], 422)
        self.assertEqual(self.viewer.send_goal({'x': float('nan'), 'y': 1.0})[0], 400)
        self.viewer.goal.publish.assert_not_called()

    def test_goal_requires_fresh_status_and_one_consumer(self):
        point = {'x': 0.5, 'y': 0.75}
        for count in (0, 2):
            self.viewer.goal.get_subscription_count.return_value = count
            self.assertEqual(self.viewer.send_goal(point)[0], 503)
        self.viewer.goal.get_subscription_count.return_value = 1
        self.viewer.status = ({'state': 'idle'}, monotonic() - 3.0)
        self.assertEqual(self.viewer.send_goal(point)[0], 503)
        self.viewer.goal.publish.assert_not_called()
        self.viewer.status = ({'state': 'idle'}, monotonic())
        self.assertEqual(self.viewer.send_goal(point)[0], 202)
        self.viewer.goal.publish.assert_called_once()
        (msg,) = self.viewer.goal.publish.call_args.args
        self.assertEqual(
            (msg.header.frame_id, msg.pose.position.x, msg.pose.position.y), ('map', 0.5, 0.75)
        )


class LayerApiTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.orbit = Orbit.__new__(Orbit)
        self.orbit.server = SimpleNamespace(get_port=lambda: 1, atomic=nullcontext)
        self.orbit.board = TrackingBoard(Scene())
        self.orbit.board.observe({'state': 'idle', 'target': None}, (0.1, 0.2, 0.0), True)
        self.orbit.ros = MagicMock()
        self.orbit.ros.ready.return_value = True
        self.orbit.notice = (None, False, 0.0)
        self.orbit.trace_error = None
        self.orbit.overlays = SimpleNamespace(
            layers={k: SimpleNamespace(value=False) for k in ('mppi', 'lidar', 'plan')},
            layer_state={'mppi': 'off', 'lidar': 'off', 'plan': 'off'},
        )
        self.api = TestClient(TestServer(dashboard(self.orbit, None)))
        await self.api.start_server()
        self.addAsyncCleanup(self.api.close)
        self.headers = {'Origin': str(self.api.make_url('/')).rstrip('/')}
        self.path = '/api/tracking/layers'

    async def test_only_stop_and_layers_are_http_commands(self):
        for path in ('/api/tracking/start', '/api/air-mission/start', '/api/tracking/goal'):
            with self.subTest(path=path):
                reply = await self.api.post(path, json={}, headers=self.headers)
                self.assertIn(reply.status, (404, 405))
        self.assertEqual((await self.api.post('/api/tracking/stop')).status, 403)
        self.orbit.ros.stop.assert_not_called()
        self.orbit.ros.send_goal.assert_not_called()
        self.orbit.ros.stop.return_value = 200, {'stop_requested': True, 'stopped': False}
        reply = await self.api.post('/api/tracking/stop', headers=self.headers)
        self.assertEqual(reply.status, 200)
        self.assertEqual(await reply.json(), {'stop_requested': True, 'stopped': False})
        self.orbit.ros.stop.assert_called_once_with()

    async def test_feed_reports_position_and_click_rejection(self):
        self.orbit.notify('blocked', True)
        response = await self.api.get('/api/tracking')
        self.assertEqual(response.headers['Cache-Control'], 'no-store')
        data = await response.json()
        self.assertTrue(data['connected'] and data['ready'])
        self.assertEqual(data['position'], [0.1, 0.2])
        self.assertTrue(data['feedback_error'])
        self.assertEqual(data['feedback'], 'blocked')
        self.orbit.notice = ('expired', True, 0.0)
        self.orbit.board.observe({}, (0.1, 0.2, 0.0), False)
        data = await (await self.api.get('/api/tracking')).json()
        self.assertIsNone(data['feedback'])
        self.assertFalse(data['feedback_error'])
        self.assertFalse(data['ready'])

    async def test_layer_changes_update_idle_feed_without_touching_tracking(self):
        initial = await (await self.api.get('/api/tracking')).json()
        response = await self.api.post(self.path, json={'lidar': True}, headers=self.headers)
        self.assertEqual((await response.json())['layer_state']['lidar'], 'waiting')
        self.orbit.overlays.layer_state['lidar'] = 'live'
        current = await (await self.api.get('/api/tracking')).json()
        self.assertFalse(initial['layers']['lidar'])
        self.assertTrue(current['layers']['lidar'])
        self.assertEqual(current['layer_state']['lidar'], 'live')
        self.assertEqual(initial['status'], current['status'])
        self.orbit.trace_error = 'disabled'
        response = await self.api.post(self.path, json={'mppi': True}, headers=self.headers)
        result = await response.json()
        self.assertEqual(result['layer_state']['mppi'], 'error')
        self.assertTrue(result['layers']['lidar'])
        self.orbit.ros.stop.assert_not_called()
        self.orbit.ros.send_goal.assert_not_called()

    async def test_rejected_requests_cannot_partially_change_layers(self):
        for data in ({'plan': True, 'speed': True}, {'plan': 1}, {'plan': 'off'}, [], {}):
            reply = await self.api.post(self.path, json=data, headers=self.headers)
            self.assertEqual(reply.status, 400)
        self.assertEqual((await self.api.post(self.path, json={'plan': True})).status, 403)
        self.assertEqual(
            (await self.api.post(self.path, data='{}', headers=self.headers)).status, 415
        )
        self.assertFalse(self.orbit.overlays.layers['plan'].value)


class OverlayGeometryTest(unittest.TestCase):
    def setUp(self):
        self.data = MagicMock()
        self.data.frame_points.side_effect = lambda pts, *args, **kw: (
            np.asarray(pts) + (1.0, 2.0, 0.0)
        )
        self.overlays = Overlays(MagicMock(), self.data)

    def test_ellipse_has_correct_95_percent_axes(self):
        pose = PoseWithCovarianceStamped()
        pose.pose.covariance[0], pose.pose.covariance[7] = 0.04, 0.01
        xy = covariance_ellipse(pose)[:, :2]
        np.testing.assert_allclose((xy**2 / [0.04, 0.01]).sum(axis=1), 5.991465)
        pose.pose.covariance[7] = -1.0
        self.assertIsNone(covariance_ellipse(pose))

    def test_local_costmap_dimensions_and_missing_transform(self):
        grid = OccupancyGrid()
        grid.header.frame_id = 'odom'
        grid.info.width, grid.info.height, grid.info.resolution = 3, 2, 0.5
        grid.data = [-1, 0, 100, 80, 30, 10]
        self.assertTrue(self.overlays.show_costmap('local_costmap', grid))
        handle = self.overlays.heatmaps['local_costmap']
        np.testing.assert_allclose(handle.position, (1.75, 2.5, 0.027))
        self.assertEqual((handle.render_width, handle.render_height), (1.5, 1.0))
        self.assertEqual(list(handle.image[0, :, 3]), [0, 0, 235])
        self.data.frame_points.side_effect = lambda *args: np.empty((0, 3))
        self.assertFalse(self.overlays.show_costmap('local_costmap', grid))
        self.assertFalse(handle.visible or self.overlays.line_handles['window'].visible)

    def test_lidar_rays_start_at_scanner_and_exclude_invalid_returns(self):
        scan = LaserScan(range_min=0.1, range_max=6.0, angle_increment=0.1)
        scan.ranges = [1.0, 2.0, float('inf'), 1.0, float('nan'), 1.0, 8.0]
        self.overlays.show_scan('front', scan)
        np.testing.assert_allclose(
            self.overlays.rays['front'].points, [[[1.0, 2.0, 0.0], [2.0, 2.0, 0.0]]]
        )
        self.overlays.show_scan('front', None)
        self.assertFalse(
            self.overlays.rays['front'].visible or self.overlays.point_handles['front'].visible
        )


if __name__ == '__main__':
    unittest.main()

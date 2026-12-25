"""Draw live Gazebo and Nav2 telemetry in the Small House Viser scene."""

from math import atan2, cos, isfinite, sin
from threading import Event
from time import monotonic

from geometry_msgs.msg import PolygonStamped, PoseWithCovarianceStamped, Twist
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node as GazeboNode
from gz.transport13 import SubscribeOptions
from nav2_msgs.msg import CollisionMonitorState, ParticleCloud
from nav_msgs.msg import OccupancyGrid, Odometry, Path
import numpy as np
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParametersAtomically
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile
from rclpy.time import Time
from namuhx_a1_gazebo.agent.nav2.navigation.config import MPPI_SAMPLING
from namuhx_a1_gazebo.agent.nav2.perception.sensors import SCAN_TOPICS
from namuhx_a1_gazebo.evaluation.health import MAX_TF_SKEW_NS
from sensor_msgs.msg import JointState, LaserScan
from tf2_ros import Buffer, TransformException, TransformListener
from trimesh.transformations import quaternion_matrix
from visualization_msgs.msg import MarkerArray

WHEELS = {'left': 'wheel_main_left', 'right': 'wheel_main_right'}
WHEEL_RADIUS = 0.0501
PALETTE = {
    'front': (66, 224, 254),
    'back': (253, 131, 203),
    'particles': (244, 191, 76),
    'plan': (47, 140, 255),
    'optimal': (104, 250, 113),
    'candidates': (186, 119, 251),
    'left': (38, 220, 205),
    'right': (255, 139, 48),
    'footprint': (239, 244, 247),
    'window': (44, 228, 216),
    'uncertainty': (126, 65, 230),
    'amcl': (240, 73, 57),
}
# Lookup tables index OccupancyGrid costs 1–100. Zero and unknown are transparent.
HEATMAPS = {
    'costmap': np.linspace((255, 172, 69, 62), (242, 64, 52, 210), 101, dtype=np.uint8),
    'local_costmap': np.linspace(
        (*PALETTE['window'], 95), (255, 65, 126, 235), 101, dtype=np.uint8
    ),
}
for ramp in HEATMAPS.values():
    ramp[0] = 0

# Elevate the XY diagnostics above the 0.78 m body so the robot cannot hide a tight cluster.
AMCL_HEIGHT = 0.95
TELEMETRY = {
    'front': (SCAN_TOPICS['front'], LaserScan),
    'back': (SCAN_TOPICS['back'], LaserScan),
    'amcl': ('/amcl_pose', PoseWithCovarianceStamped),
    'particles': ('/particle_cloud', ParticleCloud),
    'plan': ('/plan', Path),
    'optimal': ('/optimal_trajectory', Path),
    'candidates': ('/trajectories', MarkerArray),
    'costmap': ('/global_costmap/costmap', OccupancyGrid),
    'local_costmap': ('/local_costmap/costmap', OccupancyGrid),
    'guard': ('/collision_monitor_state', CollisionMonitorState),
    'footprint': ('/local_costmap/published_footprint', PolygonStamped),
    'raw': ('/cmd_vel_nav', Twist),
    'smoothed': ('/cmd_vel_smoothed', Twist),
    'drive': ('/cmd_vel', Twist),
    'odom': ('/odom', Odometry),
    'wheels': ('/joint_states', JointState),
}


def xyz(point):
    return point.x, point.y, point.z


def wxyz(quaternion):
    return quaternion.w, quaternion.x, quaternion.y, quaternion.z


def pose_values(pose):
    return xyz(pose.position), wxyz(pose.orientation)


def rotate(points, rotation):
    return np.asarray(points) @ quaternion_matrix(wxyz(rotation))[:3, :3].T


def set_markdown(handle, text):
    # Viser parses Markdown on every assignment, even for identical strings.
    if handle.content != text:
        handle.content = text


def covariance_ellipse(amcl):
    """95% XY contour under a Gaussian approximation, not a measured accuracy bound."""
    p = amcl.pose.pose.position
    cov = np.asarray(amcl.pose.covariance).reshape(6, 6)[:2, :2]
    if not np.isfinite(cov).all() or not np.isfinite((p.x, p.y)).all():
        return None
    values, axes = np.linalg.eigh((cov + cov.T) * 0.5)
    if values[0] < -1e-10 or values[1] <= 0.0:
        return None
    # Two dimensions: chi-square quantile at p = .95, df = 2.
    radii = np.sqrt(5.991465 * np.maximum(0.0, values))
    angles = np.linspace(0.0, 2.0 * np.pi, 49)
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    xy = (circle * radii) @ axes.T + (p.x, p.y)
    return np.column_stack((xy, np.full(len(xy), AMCL_HEIGHT)))


class Telemetry:
    def __init__(self, node, world, robot):
        self.samples = {}
        self.dynamic = None
        self.ids = {robot.id: 'a1', **{link.id: link.name for link in robot.link}}
        self.tf = Buffer(node=node)
        self.listener = TransformListener(self.tf, node)
        # AMCL may not publish again while parked. Request the last estimate on late join.
        pose_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for key, (topic, message_type) in TELEMETRY.items():
            qos = pose_qos if key == 'amcl' else qos_profile_sensor_data
            node.create_subscription(
                message_type, topic, lambda msg, k=key: self.save(k, msg), qos
            )
        self.gz = GazeboNode()
        self.walker = None
        # The display refreshes at 20 Hz. Drop excess scene snapshots before Python decoding.
        display = SubscribeOptions()
        display.msgs_per_sec = 25
        self.gz.subscribe(Pose_V, f'/world/{world}/dynamic_pose/info', self.on_dynamics, display)
        self.gz.subscribe(Pose_V, f'/world/{world}/pose/info', self.on_world, display)

    def on_world(self, msg):
        self.walker = next(
            ((pose_values(p), monotonic()) for p in msg.pose if p.name == 'a1_lab_pedestrian'),
            None,
        )

    def save(self, key, msg):
        now = monotonic()
        if key == 'odom':
            # Record motion at the subscription rate, including a short move between UI ticks.
            twist = msg.twist.twist
            previous = self.samples.get('odom')
            if not (abs(twist.linear.x) < 0.001 and abs(twist.angular.z) < 0.001) or (
                previous and now - previous[1] > 1.0
            ):
                self.samples['last_motion'] = (None, now)
        self.samples[key] = (msg, now)

    def localization_current(self, odom):
        # AMCL keeps broadcasting map→odom even when parked without a new particle update.
        try:
            stamp = self.tf.lookup_transform('map', 'odom', Time()).header.stamp
        except TransformException:
            return False
        t = Time.from_msg(stamp).nanoseconds
        return t > 0 and abs(Time.from_msg(odom.header.stamp).nanoseconds - t) <= MAX_TF_SKEW_NS

    def on_dynamics(self, message):
        poses = {self.ids[p.id]: pose_values(p) for p in message.pose if p.id in self.ids}
        if 'a1' in poses:
            self.dynamic = (poses, monotonic())

    def frame_points(self, points, frame, reference='map'):
        points = np.asarray(points).reshape(-1, 3)
        if not frame or not len(points) or not np.isfinite(points).all():
            return np.empty((0, 3))
        if frame == reference:
            return points
        try:
            tf = self.tf.lookup_transform(reference, frame, Time()).transform
        except TransformException:
            return np.empty((0, 3))
        return rotate(points, tf.rotation) + xyz(tf.translation)


class MppiTrace:
    """Temporarily enable the controller's sparse diagnostic publishers."""

    def __init__(self, node):
        self.get = node.create_client(GetParameters, '/controller_server/get_parameters')
        self.set = node.create_client(
            SetParametersAtomically, '/controller_server/set_parameters_atomically'
        )
        self.config = {
            'FollowPath.visualize': ParameterValue(
                type=ParameterType.PARAMETER_BOOL, bool_value=True
            )
        }
        for key, step in MPPI_SAMPLING.items():
            self.config[f'FollowPath.TrajectoryVisualizer.{key}'] = ParameterValue(
                type=ParameterType.PARAMETER_INTEGER, integer_value=step
            )
        self.original = None

    @staticmethod
    def call(client, request):
        if not client.wait_for_service(timeout_sec=3.0):
            raise RuntimeError(f'Nav2 parameter service unavailable: {client.srv_name}')
        ready = Event()
        future = client.call_async(request)
        future.add_done_callback(lambda _: ready.set())
        if not ready.wait(4.0):
            client.remove_pending_request(future)
            raise RuntimeError(f'Nav2 parameter service timed out: {client.srv_name}')
        return future.result()

    def values(self):
        result = self.call(self.get, GetParameters.Request(names=list(self.config)))
        current = dict(zip(self.config, result.values))
        if any(k not in current or current[k].type != v.type for k, v in self.config.items()):
            raise RuntimeError('MPPI visualization parameters are unavailable')
        return current

    def update(self, values):
        request = SetParametersAtomically.Request(
            parameters=[Parameter(name=k, value=v) for k, v in values.items()]
        )
        result = self.call(self.set, request).result
        if not result.successful:
            raise RuntimeError(result.reason)

    def start(self):
        if self.original is not None:
            return
        current = self.values()
        if current == self.config:
            return
        self.original = current
        self.update(self.config)

    def restore(self):
        if self.original is not None:
            # Keep any operator edits made after we enabled sparse diagnostics.
            unchanged = {
                k: self.original[k] for k, v in self.values().items() if v == self.config[k]
            }
            if unchanged:
                self.update(unchanged)
            self.original = None


class Overlays:
    def __init__(self, server, data):
        self.data = data
        self.last_update = 0.0
        self.point_handles = {}
        self.line_handles = {}
        scene = server.scene
        self.heatmaps = {}
        self.last_grids = {}
        for key in HEATMAPS:
            self.heatmaps[key] = scene.add_image(
                f'/diagnostics/{key}',
                np.zeros((1, 1, 4), dtype=np.uint8),
                1.0,
                1.0,
                format='png',
                cast_shadow=False,
                receive_shadow=False,
                visible=False,
            )
        self.estimate = scene.add_icosphere(
            '/diagnostics/estimate', radius=0.018, color=PALETTE['amcl'], visible=False
        )
        for key in ('front', 'back', 'particles', 'candidates'):
            parent = '/a1/lidar' if key in ('front', 'back') else '/diagnostics'
            self.point_handles[key] = scene.add_point_cloud(
                f'{parent}/{key}',
                points=np.zeros((1, 3)),
                colors=PALETTE[key],
                visible=False,
                point_size=0.012 if key == 'particles' else 0.045,
                point_shape='circle',
                point_shading='flat',
            )
        self.rays = {
            side: scene.add_line_segments(
                f'/a1/lidar/{side}_rays',
                points=np.zeros((1, 2, 3)),
                colors=PALETTE[side],
                thickness=0.9,
                thickness_units='screen',
                visible=False,
            )
            for side in ('front', 'back')
        }
        for key in ('plan', 'optimal', 'amcl', 'uncertainty', 'footprint', 'window'):
            self.line_handles[key] = scene.add_line_segments(
                f'/diagnostics/{key}',
                points=np.zeros((1, 2, 3)),
                colors=PALETTE.get(key, PALETTE['particles']),
                thickness=4.0 if key in ('plan', 'optimal') else 2.0,
                thickness_units='screen',
                visible=False,
            )
        with server.gui.add_folder('바퀴·속도', expand_by_default=True):
            self.wheel_readout = server.gui.add_markdown('Gazebo 바퀴 데이터를 기다리는 중')
            self.vel_readout = server.gui.add_markdown('속도 데이터를 기다리는 중')
        with server.gui.add_folder('알고리즘 레이어', expand_by_default=True):
            self.layers = {
                'lidar': server.gui.add_checkbox(
                    'LiDAR · 전방 하늘 / 후방 분홍', initial_value=False
                ),
                'amcl': server.gui.add_checkbox(
                    'AMCL · 입자와 위치 오차, 95% 타원', initial_value=False
                ),
                'plan': server.gui.add_checkbox('NavFn A* · 전역 경로', initial_value=False),
                'mppi': server.gui.add_checkbox('MPPI · 후보와 최적 궤적', initial_value=False),
                'costmap': server.gui.add_checkbox(
                    '전역 비용지도 · 주황 → 빨강', initial_value=False
                ),
                'local_costmap': server.gui.add_checkbox(
                    '지역 비용지도 · 청록 → 분홍', initial_value=False
                ),
                'guard': server.gui.add_checkbox(
                    'Collision Monitor · 로봇 외곽', initial_value=False
                ),
            }
            self.nav_readout = server.gui.add_markdown('목표를 보내면 경로와 궤적이 나타납니다.')
        self.layer_state = {
            key: 'waiting' if switch.value else 'off' for key, switch in self.layers.items()
        }

    def show_points(self, key, points):
        handle = self.point_handles[key]
        if points is not None and len(points):
            handle.points = np.asarray(points, dtype=np.float32)
            handle.visible = True
        else:
            handle.visible = False

    def show_line(self, key, points, color=None):
        handle = self.line_handles[key]
        if points is not None and len(points) > 1:
            handle.points = np.stack((points[:-1], points[1:]), axis=1).astype(np.float32)
            if color is not None:
                handle.colors = np.asarray(color, dtype=np.uint8)
            handle.visible = True
        else:
            handle.visible = False

    def show_scan(self, side, scan):
        rays = self.rays[side]
        if scan is None:
            self.show_points(side, None)
            rays.visible = False
            return
        ranges = np.asarray(scan.ranges)[::2]
        valid = np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= scan.range_max)
        angles = (scan.angle_min + 2 * np.arange(len(ranges)) * scan.angle_increment)[valid]
        ranges = ranges[valid]
        points = np.column_stack(
            (ranges * np.cos(angles), ranges * np.sin(angles), np.zeros(len(angles)))
        )
        # Transform hits and the physical sensor origin together. Show only a
        # few beams so the room and the second scanner remain legible.
        scan_frame = np.vstack((np.zeros((1, 3)), points))
        base = self.data.frame_points(scan_frame, scan.header.frame_id, reference='base_link')
        self.show_points(side, base[1:])
        if len(base) > 1:
            hits = base[1::6]
            rays.points = np.stack((np.broadcast_to(base[0], hits.shape), hits), axis=1).astype(
                np.float32
            )
        rays.visible = len(base) > 1

    def path_points(self, path, height):
        points = [xyz(p.pose.position) for p in path.poses]
        points = self.data.frame_points(points, path.header.frame_id)
        points[:, 2] = height
        return points

    def show_costmap(self, key, grid):
        handle = self.heatmaps[key]
        local = key == 'local_costmap'
        if grid is not None:
            info = grid.info
            if (
                not info.width
                or not info.height
                or len(grid.data) != info.width * info.height
                or not isfinite(info.resolution)
                or info.resolution <= 0.0
            ):
                grid = None
        if grid is not None:
            # Transform the corners, not every cell. The rolling window lives in odom.
            width, height = info.width * info.resolution, info.height * info.resolution
            corners = (
                (0.0, 0.0, 0.0),
                (width, 0.0, 0.0),
                (width, height, 0.0),
                (0.0, height, 0.0),
                (0.0, 0.0, 0.0),
            )
            points = rotate(corners, info.origin.orientation) + xyz(info.origin.position)
            points = self.data.frame_points(points, grid.header.frame_id)
            if len(points) == 0:
                grid = None
        if grid is None:
            handle.visible = False
            if local:
                self.show_line('window', None)
            return False

        points[:, 2] = 0.027 if local else 0.016
        if local:
            self.show_line('window', points)
        dx, dy = (points[1] - points[0])[:2]
        half_yaw = 0.5 * atan2(dy, dx)
        handle.position = (points[0] + points[2]) * 0.5
        handle.wxyz = (cos(half_yaw), 0.0, 0.0, sin(half_yaw))
        previous = self.last_grids.get(key)
        if previous is not grid:
            handle.render_width, handle.render_height = width, height
            # Viser image +Y follows increasing row numbers, as in the ROS grid.
            # Skip PNG encoding for unchanged cells even if the window has moved.
            if previous is None or previous.info.width != info.width or previous.data != grid.data:
                cells = np.asarray(grid.data).reshape(info.height, info.width)
                handle.image = HEATMAPS[key][np.clip(cells, 0, 100)]
            self.last_grids[key] = grid
        handle.visible = True
        return True

    def tick(self, truth):
        now = monotonic()
        if now - self.last_update < 0.13:
            return
        self.last_update = now
        data = self.data.samples.copy()

        def sample(key, freshness=2.5):
            record = data.get(key)
            return record[0] if record and now - record[1] < freshness else None

        enabled = {key: switch.value for key, switch in self.layers.items()}
        for side in ('front', 'back'):
            self.show_scan(
                side, sample(side, 1.0) if enabled['lidar'] and truth is not None else None
            )

        odom = sample('odom', 1.0)
        last_motion = data.get('last_motion', (None, 0.0))[1]
        parked = odom and now - last_motion > 1.0 and self.data.localization_current(odom)

        def localization_sample(key):
            # Allow the last correction during braking. Later motion or a gap in
            # odometry invalidates it permanently, even if the robot stops again.
            if parked and key in data and data[key][1] >= last_motion - 0.5:
                return data[key][0]
            return sample(key)

        amcl, cloud = localization_sample('amcl'), localization_sample('particles')
        error = None
        if amcl and amcl.header.frame_id == 'map' and truth is not None:
            p = amcl.pose.pose.position
            if np.isfinite((p.x, p.y, *truth[:2])).all():
                error = np.hypot(p.x - truth[0], p.y - truth[1])
        self.estimate.visible = enabled['amcl'] and error is not None
        if self.estimate.visible:
            self.estimate.position = (p.x, p.y, AMCL_HEIGHT)
            self.show_line('amcl', [(p.x, p.y, AMCL_HEIGHT), (*truth[:2], AMCL_HEIGHT)])
            self.show_line('uncertainty', covariance_ellipse(amcl))
        else:
            self.show_line('amcl', None)
            self.show_line('uncertainty', None)
        points = None
        if enabled['amcl'] and cloud and truth is not None:
            every = max(1, (len(cloud.particles) + 179) // 180)
            points = self.data.frame_points(
                [xyz(p.pose.position) for p in cloud.particles[::every]], cloud.header.frame_id
            )
            points[:, 2] = AMCL_HEIGHT
        self.show_points('particles', points)

        plan = sample('plan', 3.0)
        optimal = sample('optimal', 1.0)
        self.show_line('plan', self.path_points(plan, 0.055) if plan and enabled['plan'] else None)
        self.show_line(
            'optimal', self.path_points(optimal, 0.09) if optimal and enabled['mppi'] else None
        )
        candidates = sample('candidates', 1.0)
        markers = (
            [
                m
                for m in candidates.markers
                if m.ns == 'Candidate Trajectories' and m.action == m.ADD
            ]
            if candidates and enabled['mppi']
            else []
        )
        points = None
        if markers and all(m.header.frame_id == markers[0].header.frame_id for m in markers):
            points = self.data.frame_points(
                [xyz(m.pose.position) for m in markers], markers[0].header.frame_id
            )
            points[:, 2] = 0.065
        self.show_points('candidates', points)

        for key in HEATMAPS:
            self.show_costmap(key, sample(key) if enabled[key] else None)

        guard = sample('guard', float('inf'))
        footprint = sample('footprint')
        points = None
        if footprint and enabled['guard'] and footprint.polygon.points:
            corners = [xyz(p) for p in footprint.polygon.points]
            points = self.data.frame_points([*corners, corners[0]], footprint.header.frame_id)
            points[:, 2] = 0.028
        limiting = guard is not None and guard.action_type != CollisionMonitorState.DO_NOTHING
        self.show_line('footprint', points, (255, 92, 67) if limiting else PALETTE['footprint'])

        visible = {
            'lidar': self.point_handles['front'].visible or self.point_handles['back'].visible,
            'amcl': self.estimate.visible or self.point_handles['particles'].visible,
            'plan': self.line_handles['plan'].visible,
            'mppi': self.line_handles['optimal'].visible
            or self.point_handles['candidates'].visible,
            'guard': self.line_handles['footprint'].visible,
            **{key: handle.visible for key, handle in self.heatmaps.items()},
        }
        self.layer_state = {
            key: 'off' if not on else 'live' if visible[key] else 'waiting'
            for key, on in enabled.items()
        }

        joints = sample('wheels')
        rates = dict(zip(joints.name, joints.velocity)) if joints else {}
        turns = [rates.get(f'{wheel}_joint') for wheel in WHEELS.values()]
        if all(rate is not None for rate in turns):
            wheel_text = (
                f'**왼쪽 청록** {turns[0]:+.2f} rad/s  \n**오른쪽 주황** {turns[1]:+.2f} rad/s  \n'
                f'바퀴 둘레 속도 {turns[0] * WHEEL_RADIUS:+.2f} / '
                f'{turns[1] * WHEEL_RADIUS:+.2f} m/s'
            )
        else:
            wheel_text = 'Gazebo 바퀴 데이터를 기다리는 중'
        set_markdown(self.wheel_readout, wheel_text)
        rows = []
        for key, label in (
            ('raw', 'Nav2'),
            ('smoothed', '스무더'),
            ('drive', 'Gazebo 입력'),
            ('odom', '오도메트리'),
        ):
            msg = sample(key)
            twist = msg.twist.twist if key == 'odom' and msg else msg
            value = f'{twist.linear.x:+.2f} m/s · {twist.angular.z:+.2f} rad/s' if twist else '—'
            rows.append(f'**{label}** {value}')
        actions = ('통과', '정지', '감속', '충돌 예상 시간 유지', '속도 제한')
        if guard and guard.action_type < len(actions):
            rows.append(f'**충돌 감시** {actions[guard.action_type]} {guard.polygon_name}')
        set_markdown(self.vel_readout, '  \n'.join(rows))
        a = f'{len(plan.poses)}점' if plan else '대기'
        m = f'후보 {len(markers)}점 · 최적 {len(optimal.poses)}점' if optimal else '대기'
        localization = (
            f'Gazebo 위치와 {error:.2f} m 차이' if error is not None else '위치 추정 대기'
        )
        set_markdown(
            self.nav_readout, f'**NavFn** · {a}  \n**MPPI** · {m}  \n**AMCL** · {localization}'
        )

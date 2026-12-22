import math
import random
from typing import List, Tuple

import rclpy
from rclpy.wait_for_message import wait_for_message
from rclpy.node import Node, Publisher
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan, Image
from nav_msgs.msg import Odometry
from std_srvs.srv import Empty

import numpy as np
from cv_bridge import CvBridge

from self_drive_sim.simulation.floor_map import FloorMap
from self_drive_sim.agent.interfaces import Observation, Info

SRV_WAIT_PERIOD = 1.0

DELTA_TIME = 0.1
HARD_COLLISION_THR = 0.7 # 강한 충돌로 판정되는 로봇 속력

MAX_LIN_SPD = 1.0
MAX_ANG_SPD = 2.0

COLLISION_SENSOR_NUM = 4
COLLISION_SENSOR_THR = 0.25 # 충돌 판정 거리 (중심에서). 0.2 ~ 0.3
COLLISION_COOLDOWN = 5.0 # 한 번 충돌하면 N초 동안은 횟수 추가 x, N초 이상 충돌이 지속되면 별개의 충돌로 취급


class SensorData():
    def __init__(self):
        self.lidar_front = np.array([])
        self.lidar_back = np.array([])
        self.tof_left = np.array([])
        self.tof_right = np.array([])
        self.camera = np.array([])
        self.ray = 0.0

        self.bridge = CvBridge() # tof data decoder

    def callback_lidar_front(self, msg: LaserScan):
        self.lidar_front = np.array(msg.ranges)

    def callback_lidar_back(self, msg: LaserScan):
        self.lidar_back = np.array(msg.ranges)

    def callback_tof_left(self, msg: Image):
        cv2 = self.bridge.imgmsg_to_cv2(msg)
        self.tof_left = np.array(cv2)

    def callback_tof_right(self, msg: Image):
        cv2 = self.bridge.imgmsg_to_cv2(msg)
        self.tof_right = np.array(cv2)

    def callback_camera(self, msg: Image):
        cv2 = self.bridge.imgmsg_to_cv2(msg)
        self.camera = np.array(cv2)

    def callback_ray(self, msg: LaserScan):
        self.ray = msg.ranges[1] # pick middle one from 3

class Robot():
    robot_name: str
    sensor_data: SensorData
    cmd_vel_pub: Publisher

    pos: Tuple[float, float]
    vel: Tuple[float, float]
    angle: float
    last_pos: Tuple[float, float]
    last_angle: float

    disp_std_pos = 0.01
    disp_std_angle = 0.01

    time_since_last_collision: float
    weak_collision_cnt: int

    terminated: bool

    def __init__(self):
        self.vel = (0.0, 0.0)
        self.pos = (0.0, 0.0)
        self.last_pos = (0.0, 0.0)
        self.angle = 0.0
        self.last_angle = 0.0

        self.collision_lidar_data = None
        self.time_since_last_collision = COLLISION_COOLDOWN
        self.weak_collision_cnt = 0

        self.terminated = False

    def reset(self):
        self.last_pos = self.pos
        self.last_angle = self.angle
        self.collision_lidar_data = None
        self.time_since_last_collision = COLLISION_COOLDOWN
        self.weak_collision_cnt = 0
        self.terminated = False

    def callback_odom(self, msg: Odometry):
        self.pos = (
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            )

        x, y, z, w = (
            msg.pose.pose.orientation.x,
            msg.pose.pose.orientation.y,
            msg.pose.pose.orientation.z,
            msg.pose.pose.orientation.w,
        )

        self.angle = math.atan2(2 * (w * z + x * y), 1 - 2 * (y**2 + z**2)) # yaw

        self.vel = (
            msg.twist.twist.linear.x,
            msg.twist.twist.linear.y,
        )

    def callback_collision_lidar(self, index: int, msg: LaserScan):
        data = np.array(msg.ranges)
        if self.collision_lidar_data is None:
            self.collision_lidar_data = np.full((
                COLLISION_SENSOR_NUM, data.size
            ), np.inf)
        self.collision_lidar_data[index] = data

    def move(self, linear, angular):
        # send control command to robot (diff drive, twist control)
        cmd = Twist()
        cmd.linear.x = linear
        cmd.angular.z = angular
        self.cmd_vel_pub.publish(cmd)

    def detect_collision(self):
        # detect collision every step
        # 0: no collision, 1: weak collision 2: strong collision
        if self.collision_lidar_data is None:
            return False
        collided = np.any(self.collision_lidar_data < COLLISION_SENSOR_THR)

        if collided:
            speed = math.sqrt(self.vel[0]**2 + self.vel[1]**2)
            if speed > HARD_COLLISION_THR:
                # hard collision; terminate immediately
                self.time_since_last_collision = 0.0
                return 2
            else:
                if self.time_since_last_collision < COLLISION_COOLDOWN:
                    self.time_since_last_collision += DELTA_TIME
                else:
                    self.weak_collision_cnt += 1
                    self.time_since_last_collision = 0.0
                return 1
        else:
            return 0

    def get_disp_pos(self):
        # calculate position displacement since last get_disp
        # add noise and return
        dx = self.pos[0] - self.last_pos[0]
        dy = self.pos[1] - self.last_pos[1]

        dx *= random.gauss(1.0, self.disp_std_pos)
        dy *= random.gauss(1.0, self.disp_std_pos)

        self.last_pos = (self.pos[0], self.pos[1])

        return (dx, dy)

    def get_disp_angle(self):
        # calculate angle displacement since last get_disp
        # add noise and return
        dth = self.angle - self.last_angle
        dth *= random.gauss(1.0, self.disp_std_angle)
        dth = (dth + math.pi) % (2 * math.pi) - math.pi

        self.last_angle = self.angle

        return dth

class GazeboEnv(Node):
    def __init__(self, random_seed=None, debug_mode=False):
        super().__init__('env')
        self.declare_parameter('robot_num', 1)
        self.declare_parameter('floormap_file', "")
        if random_seed is not None:
            random.seed(random_seed)
        self.debug_mode = debug_mode
        map_path = self.get_parameter('floormap_file').value
        self.fm = FloorMap.from_file(map_path) if map_path else FloorMap((1, 1))

        self.robot_num = self.get_parameter('robot_num').get_parameter_value().integer_value

        self.robots: List[Robot] = []
        for i in range(self.robot_num):
            robot_name = f"robot_{i}"
            sensor_data = SensorData()

            # sensor data subscriptions
            self.create_subscription(
                LaserScan,
                f"{robot_name}/base_sensor_lidar_front_controller/out",
                sensor_data.callback_lidar_front,
                10,
                )
            self.create_subscription(
                LaserScan,
                f"{robot_name}/base_sensor_lidar_back_controller/out",
                sensor_data.callback_lidar_back,
                10,
                )
            self.create_subscription(
                Image,
                f"{robot_name}/base_sensor_tof_left_sensor/depth/image_raw",
                sensor_data.callback_tof_left,
                10,
                )
            self.create_subscription(
                Image,
                f"{robot_name}/base_sensor_tof_right_sensor/depth/image_raw",
                sensor_data.callback_tof_right,
                10,
                )
            self.create_subscription(
                Image,
                f"{robot_name}/base_sensor_camera_sensor/image_raw",
                sensor_data.callback_camera,
                10,
                )
            self.create_subscription(
                LaserScan,
                f"{robot_name}/base_sensor_ray_controller/out",
                sensor_data.callback_ray,
                10,
                )

            # bot control publication
            cmd_vel_pub = self.create_publisher(Twist, f"{robot_name}/cmd_vel", 10)

            robot = Robot()
            robot.robot_name = robot_name
            robot.sensor_data = sensor_data
            robot.cmd_vel_pub = cmd_vel_pub
            self.create_subscription(
                Odometry,
                f"{robot_name}/odom",
                robot.callback_odom,
                10,
            )
            for i in range(COLLISION_SENSOR_NUM):
                self.create_subscription(
                    LaserScan,
                    f"{robot_name}/collision_ray_{i}_controller/out",
                    lambda x, idx=i, bot=robot: bot.callback_collision_lidar(idx, x),
                    10,
                )

            self.robots.append(robot)

        # simulation time
        self.sim_time = 0.0
        self.clock_qos_profile = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )

        # simulation service clients
        self.pause_cli = self.create_client(Empty, "/pause_physics")
        self.unpause_cli = self.create_client(Empty, "/unpause_physics")
        self.reset_cli = self.create_client(Empty, "/reset_world")

        # wait for services
        for cli in self.clients:
            while not cli.wait_for_service(timeout_sec=SRV_WAIT_PERIOD):
                self.get_logger().info(f"service ({cli.srv_name}) not available, waiting again...")

    def advance_simulation(self, steps: int = 1):
        # advance simulation (unpause pause)
        while not self.unpause_cli.wait_for_service(timeout_sec=SRV_WAIT_PERIOD):
            self.get_logger().info(f"service ({self.unpause_cli.srv_name}) not available, waiting again...")
        while not self.pause_cli.wait_for_service(timeout_sec=SRV_WAIT_PERIOD):
            self.get_logger().info(f"service ({self.pause_cli.srv_name}) not available, waiting again...")

        future = self.unpause_cli.call_async(Empty.Request())
        rclpy.spin_until_future_complete(self, future)

        for i in range(steps):
            succ = False
            while not succ:
                succ, msg = wait_for_message(
                    Clock,
                    self,
                    "/clock",
                    qos_profile=self.clock_qos_profile,
                    time_to_wait=10.0,
                    )
                if not succ:
                    self.get_logger().info("/clock wait timeout (10.0s), trying unpuase again...")

                    future = self.unpause_cli.call_async(Empty.Request())
                    rclpy.spin_until_future_complete(self, future)

                    # raise RuntimeError("Failed to get clock message")

            self.sim_time = msg.clock.sec + msg.clock.nanosec * 1e-9

        future = self.pause_cli.call_async(Empty.Request())
        rclpy.spin_until_future_complete(self, future)

    def reset(self):
        while not self.reset_cli.wait_for_service(timeout_sec=SRV_WAIT_PERIOD):
            self.get_logger().info(f"service ({self.reset_cli.srv_name}) not available, waiting again...")

        for robot in self.robots:
            robot.move(0.0, 0.0)
        # reset and pause the world
        future = self.reset_cli.call_async(Empty.Request())
        rclpy.spin_until_future_complete(self, future)

        wait_steps = random.randint(10, 30)
        self.advance_simulation(wait_steps) # wait 1sec

        for robot in self.robots:
            robot.reset()

    def step(self, actions):
        """Advance one tick with one (linear m/s, angular rad/s) per robot.

        Each result is (observation, info, terminated, done). A hard collision
        ends a run. The caller checks Agent.arrived for goal completion.
        """
        if len(actions) != self.robot_num:
            raise ValueError("Expected one velocity pair per robot")
        commands = []
        for linear, angular in actions:
            if not (math.isfinite(linear) and math.isfinite(angular)):
                raise ValueError("Velocities must be finite")
            commands.append((
                max(-MAX_LIN_SPD, min(float(linear), MAX_LIN_SPD)),
                max(-MAX_ANG_SPD, min(float(angular), MAX_ANG_SPD)),
            ))
        for robot, command in zip(self.robots, commands):
            if robot.terminated:
                robot.move(0.0, 0.0)
            elif not self.debug_mode:
                robot.move(*command)
        self.advance_simulation()
        results = []
        for robot in self.robots:
            collided = robot.detect_collision()
            if collided == 2:
                robot.terminated = True
                robot.move(0.0, 0.0)
            sensors = robot.sensor_data
            observation: Observation = {
                'sensor_lidar_front': sensors.lidar_front.copy(),
                'sensor_lidar_back': sensors.lidar_back.copy(),
                'sensor_tof_left': sensors.tof_left.copy(),
                'sensor_tof_right': sensors.tof_right.copy(),
                'sensor_camera': sensors.camera.copy(),
                'sensor_ray': sensors.ray,
                'disp_position': robot.get_disp_pos(),
                'disp_angle': robot.get_disp_angle(),
            }
            info: Info = {
                'robot_position': robot.pos,
                'robot_angle': robot.angle,
                'collided': bool(collided),
            }
            results.append((observation, info, robot.terminated, robot.terminated))
        return results

    def get_map_info(self, robot_idx=0):
        robot = self.robots[robot_idx]
        return self.fm.to_map_info(robot.pos, robot.angle)

    def close(self):
        for robot in self.robots:
            robot.move(0.0, 0.0)
        future = self.pause_cli.call_async(Empty.Request())
        rclpy.spin_until_future_complete(self, future)

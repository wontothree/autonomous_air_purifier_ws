import math
from types import SimpleNamespace
import unittest

import numpy as np

from self_drive_sim.agent.agent import Agent
from self_drive_sim.simulation.floor_map import FloorMap


def observation(dx=0., dy=0., angle=0., scan=None):
    return dict(disp_position=(dx, dy), disp_angle=angle,
                sensor_lidar_front=np.full(241, np.inf) if scan is None else scan)


class NavigationTests(unittest.TestCase):
    def setUp(self):
        self.agent = Agent()

    def test_waypoint_drive(self):
        agent = self.agent
        self.assertEqual(agent.act(observation()), (0., 0.))
        agent.set_waypoints([(1., 0.), (1., 1.)])
        x = y = yaw = 0.
        obs = observation()
        for _ in range(200):
            linear, angular = agent.act(obs)
            if agent.arrived:
                break
            dx, dy = .1*linear*math.cos(yaw), .1*linear*math.sin(yaw)
            x, y, yaw = x + dx, y + dy, yaw + .1*angular
            obs = observation(dx, dy, .1*angular)
        self.assertTrue(agent.arrived)
        self.assertLessEqual(math.dist((x, y), (1., 1.)), .05)
        self.assertEqual((linear, angular), (0., 0.))

    def test_obstacle_and_resume(self):
        self.agent.set_goal(2., 0.)
        scan = np.full(241, np.inf)
        scan[120] = .6
        self.assertEqual(self.agent.act(observation(scan=scan)), (0., 0.))
        self.assertEqual(self.agent.state, "BLOCKED")
        self.assertGreater(self.agent.act(observation())[0], 0.)

    def test_close_front_return(self):
        self.agent.set_goal(1., 0.)
        scan = np.full(241, np.inf)
        scan[120] = .07
        self.assertEqual(self.agent.act(observation(scan=scan)), (0., 0.))
        self.assertEqual(self.agent.state, "BLOCKED")

    def test_missing_scan_and_cancel(self):
        self.agent.set_goal(2., 0.)
        for scan in ([], np.full(241, np.nan)):
            self.assertEqual(self.agent.act(observation(.1, scan=scan)), (0., 0.))
        self.assertAlmostEqual(self.agent.pose[0], .2)
        self.agent.set_waypoints([])
        self.assertEqual(self.agent.act(observation()), (0., 0.))
        self.assertEqual(self.agent.state, "IDLE")

    def test_reference_route(self):
        info = FloorMap((28, 40)).to_map_info((2., 0.), 0.)
        self.agent.initialize_map(info)
        self.agent.set_reference_route(0, 2, 0)
        self.assertGreater(self.agent.act(observation())[1], 0.)
        self.agent.reset()
        self.assertFalse(self.agent.arrived)
        self.assertEqual(self.agent.act(observation()), (0., 0.))

    def test_mcl(self):
        walls = np.zeros((20, 20), dtype=bool)
        walls[[0,-1], :] = walls[:, [0,-1]] = True
        info = FloorMap(walls.shape, wall_grid=walls, grid_origin=(10,10),
                        grid_size=.2).to_map_info((0., 0.), 0.)
        self.agent.initialize_map(info, use_mcl=True)
        self.agent.set_goal(1., 0.)
        for scan in ([], np.full(241, 1.8), np.full(241, np.inf)):
            action = self.agent.act(observation(scan=scan))
            self.assertTrue(np.isfinite(action).all())
            self.assertTrue(np.isfinite(self.agent.pose).all())

    def test_env_tick(self):
        try:
            from self_drive_sim.simulation.gazebo_env import GazeboEnv, Robot, SensorData
        except ModuleNotFoundError as error:
            if error.name not in ('rclpy', 'cv_bridge'):
                raise
            self.skipTest(str(error))
        robot = Robot()
        robot.sensor_data = SensorData()
        robot.sensor_data.lidar_front = np.full(241, np.inf)
        commands = []
        robot.cmd_vel_pub = SimpleNamespace(publish=commands.append)
        env = SimpleNamespace(robot_num=1, robots=[robot], debug_mode=False,
                              advance_simulation=lambda: None)
        obs, info, terminated, done = GazeboEnv.step(env, [(0., 0.)])[0]
        self.assertFalse(terminated or done)
        self.agent.set_goal(1., 0.)
        GazeboEnv.step(env, [self.agent.act(obs)])
        self.assertAlmostEqual(commands[-1].linear.x, .3)
        self.assertEqual(commands[-1].angular.z, 0.)
        robot.vel = (0.9, 0.)
        robot.collision_lidar_data = np.array([[.1]])
        self.assertTrue(GazeboEnv.step(env, [(.1, 0.)])[0][2])
        self.assertEqual(commands[-1].linear.x, 0.)

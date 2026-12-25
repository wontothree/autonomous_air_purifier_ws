"""Exercise simulation inputs with real XML, Xacro and YAML, without a ROS graph."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import unquote, urlparse
import xml.etree.ElementTree as ET

from namuhx_a1_gazebo.agent.nav2.navigation.config import (
    build_nav_params,
    house_parameters,
    LOCALIZATION,
    PROFILES,
)
from namuhx_a1_gazebo.agent.nav2.perception.sensors import pose, SCAN_SAMPLES, SCAN_TOPICS
from namuhx_a1_gazebo.simulation.small_house.config import HOUSE
from namuhx_a1_gazebo.simulation.small_house.prepare import prepare, robot_description
import yaml


class SimulationInputs(unittest.TestCase):
    def test_mesh_and_texture_references(self):
        # Check exact casing even when the checkout uses a case-insensitive disk.
        house = HOUSE
        files = {p.relative_to(house).as_posix() for p in house.rglob('*') if p.is_file()}
        for model in (house / 'models').glob('*/model.sdf'):
            for uri in ET.parse(model).findall('.//uri'):
                mesh = house / 'models' / uri.text.removeprefix('model://')
                self.assertIn(mesh.relative_to(house).as_posix(), files)
                if mesh.suffix.lower() == '.dae':
                    for image in ET.parse(mesh).findall(
                        './/{*}library_images/{*}image/{*}init_from'
                    ):
                        texture = (mesh.parent / unquote(image.text)).resolve()
                        self.assertIn(texture.relative_to(house).as_posix(), files)

    def test_nav_sensors_and_drive(self):
        # Convert the real Xacro with gz sdf, without starting Gazebo or any ROS nodes.
        with tempfile.TemporaryDirectory(prefix='A1 house ') as directory:
            work = Path(directory)
            prepare(None, work, 'nav', 1.0, work / 'liba1_drive_guard.so', camera=True)
            world = ET.parse(work / 'small_house.sdf').find('world')
            bridge = yaml.safe_load((work / 'bridge.yaml').read_text())
            params = yaml.safe_load((work / 'nav2.yaml').read_text())

        channels = {item['ros_topic_name']: item for item in bridge}
        self.assertIsNotNone(world.find("model[@name='evaluation_camera']"))
        self.assertTrue(channels['/a1/overhead']['lazy'])
        self.assertEqual(channels['/clock']['qos_profile'], 'CLOCK')
        self.assertEqual(channels['/a1/overhead']['qos_profile'], 'SENSOR_DATA')
        contacts = [item for item in bridge if item['ros_topic_name'] == '/a1/contacts']
        self.assertTrue(contacts)
        self.assertTrue(all(item['lazy'] for item in contacts))
        self.assertEqual(world.findtext(".//sensor[@name='overhead']/always_on"), 'false')
        model = world.find("model[@name='a1']")
        self.assertEqual(SCAN_TOPICS, {'front': '/scan_front', 'back': '/scan_back'})
        for side, topic in SCAN_TOPICS.items():
            with self.subTest(side=side):
                sensor = model.find(f"link[@name='base_link']/sensor[@name='lidar_{side}']")
                self.assertEqual(sensor.get('type'), 'gpu_lidar')
                self.assertEqual(sensor.findtext('always_on'), 'true')
                self.assertFalse(channels[topic].get('lazy', False))
                self.assertEqual(sensor.findtext('gz_frame_id'), f'base_sensor_lidar_{side}')
                self.assertEqual(
                    int(sensor.findtext('lidar/scan/horizontal/samples')), SCAN_SAMPLES
                )
                self.assertEqual(channels[topic]['gz_topic_name'], sensor.findtext('topic'))
                self.assertEqual(channels[topic]['ros_type_name'], 'sensor_msgs/msg/LaserScan')
                self.assertEqual(channels[topic]['qos_profile'], 'SENSOR_DATA')

        drive = model.find("plugin[@name='gz::sim::systems::DiffDrive']")
        self.assertEqual(channels['/odom']['gz_topic_name'], drive.findtext('odom_topic'))
        self.assertEqual(channels['/tf']['gz_topic_name'], drive.findtext('tf_topic'))
        self.assertIsNotNone(model.find("plugin[@name='rtrnc::DriveGuard']"))
        self.assertEqual(channels['/cmd_vel']['gz_topic_name'], '/model/a1/cmd_vel')
        self.assertEqual(channels['/cmd_vel']['direction'], 'ROS_TO_GZ')
        self.assertEqual(drive.findtext('topic'), '/model/a1/drive_target')
        self.assertEqual(
            params['collision_monitor']['ros__parameters']['cmd_vel_out_topic'], 'cmd_vel'
        )

    def test_nav_profile_covers_the_launched_stack(self):
        params = house_parameters(HOUSE)
        self.assertEqual(
            set(params),
            {
                'map_server',
                'amcl',
                'planner_server',
                'controller_server',
                'local_costmap',
                'global_costmap',
                'smoother_server',
                'behavior_server',
                'bt_navigator',
                'velocity_smoother',
                'collision_monitor',
            },
        )

    def test_profiles_cannot_override_each_other(self):
        with patch(
            'namuhx_a1_gazebo.agent.nav2.navigation.config.PROFILES', (LOCALIZATION, LOCALIZATION)
        ):
            with self.assertRaisesRegex(ValueError, 'Duplicate Nav2 nodes.*amcl'):
                house_parameters(HOUSE)

    def test_small_house_localization(self):
        house = HOUSE
        params = house_parameters(house)
        path = Path(params['map_server']['ros__parameters']['yaml_filename'])
        self.assertEqual(path, house / 'maps/home2.yaml')
        self.assertTrue((path.parent / yaml.safe_load(path.read_text())['image']).is_file())
        amcl = params['amcl']['ros__parameters']
        self.assertEqual(amcl['scan_topic'], SCAN_TOPICS['front'])
        self.assertEqual(
            [amcl[key] for key in ('global_frame_id', 'odom_frame_id', 'base_frame_id')],
            ['map', 'odom', 'base_link'],
        )
        self.assertTrue(amcl['set_initial_pose'])
        self.assertEqual((amcl['initial_pose']['x'], amcl['initial_pose']['y']), (0.0, 0.0))
        self.assertTrue(amcl['tf_broadcast'])

    def test_obstacle_sources(self):
        params = house_parameters(HOUSE)
        monitor = params['collision_monitor']['ros__parameters']
        self.assertEqual(monitor['observation_sources'], list(SCAN_TOPICS))
        for side, topic in SCAN_TOPICS.items():
            self.assertTrue(monitor[side]['enabled'])
            self.assertEqual(monitor[side]['topic'], topic)
        for name in ('local_costmap', 'global_costmap'):
            with self.subTest(costmap=name):
                costmap = params[name][name]['ros__parameters']
                self.assertIn('obstacle_layer', costmap['plugins'])
                layer = costmap['obstacle_layer']
                self.assertTrue(layer['enabled'])
                self.assertEqual(layer['observation_sources'], ' '.join(SCAN_TOPICS))
                for side, topic in SCAN_TOPICS.items():
                    self.assertEqual(layer[side]['topic'], topic)
                    self.assertTrue(layer[side]['marking'])
                    self.assertTrue(layer[side]['clearing'])

    def test_navigation_profile(self):
        params = house_parameters(HOUSE)
        planner = params['planner_server']['ros__parameters']['GridBased']
        self.assertEqual(planner['plugin'], 'nav2_navfn_planner::NavfnPlanner')
        self.assertTrue(planner['use_astar'])
        controller = params['controller_server']['ros__parameters']
        self.assertEqual(controller['progress_checker']['movement_time_allowance'], 30.0)
        self.assertEqual(
            controller['FollowPath']['plugin'], 'nav2_mppi_controller::MPPIController'
        )
        self.assertEqual(controller['FollowPath']['motion_model'], 'DiffDrive')
        self.assertIn('CostCritic', controller['FollowPath']['critics'])

    def test_visualization_does_not_retune_control(self):
        house = HOUSE
        expected = house_parameters(house)
        follow = expected['controller_server']['ros__parameters']['FollowPath']
        self.assertFalse(follow['visualize'])
        follow.update(
            visualize=True, TrajectoryVisualizer={'trajectory_step': 100, 'time_step': 8}
        )
        with tempfile.TemporaryDirectory() as folder:
            build_nav_params(Path(folder), house, mppi_traces=True)
            self.assertEqual(yaml.safe_load((Path(folder) / 'nav2.yaml').read_text()), expected)

    def test_portable_map_and_run_overrides(self):
        baseline = {path: path.read_bytes() for path in PROFILES}
        relative = yaml.safe_load(baseline[LOCALIZATION])['map_server']['ros__parameters'][
            'yaml_filename'
        ]
        self.assertFalse(Path(relative).is_absolute())
        with tempfile.TemporaryDirectory(prefix='A1 relocation ') as directory:
            work = Path(directory)
            house = work / 'new house'
            maps = house / 'maps'
            maps.mkdir(parents=True)
            (maps / 'home2.yaml').write_bytes((HOUSE / 'maps/home2.yaml').read_bytes())
            build_nav_params(work, house, nav_server_timeout_ms=350)
            custom = yaml.safe_load((work / 'nav2.yaml').read_text())
            self.assertEqual(
                custom['map_server']['ros__parameters']['yaml_filename'],
                str((maps / 'home2.yaml').resolve()),
            )
            self.assertEqual(
                custom['bt_navigator']['ros__parameters']['default_server_timeout'], 350
            )
        self.assertEqual({path: path.read_bytes() for path in PROFILES}, baseline)
        default = house_parameters(HOUSE)
        self.assertEqual(default['bt_navigator']['ros__parameters']['default_server_timeout'], 250)

    def test_harmonic_robot_inputs(self):
        urdf, drive, sensors = robot_description()
        self.assertEqual(urdf.findall('.//plugin'), [])
        self.assertEqual(urdf.findall('gazebo'), [])
        self.assertAlmostEqual(float(drive.findtext('wheel_separation')), 0.2138)
        self.assertAlmostEqual(float(drive.findtext('wheel_diameter')), 0.1002)
        meshes = urdf.findall('.//mesh')
        self.assertEqual(len(meshes), 5)
        for mesh in meshes:
            file = Path(unquote(urlparse(mesh.get('filename')).path))
            self.assertTrue(file.is_file(), file)
        for side, sensor in zip(('front', 'back'), sensors):
            self.assertEqual(sensor.findtext('ray/scan/horizontal/samples'), '241')
            self.assertEqual(len(pose(urdf, 'base_sensor_lidar_' + side).split()), 6)


if __name__ == '__main__':
    unittest.main()

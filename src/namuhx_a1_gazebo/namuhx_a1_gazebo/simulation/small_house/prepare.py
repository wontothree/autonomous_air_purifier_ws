"""Generate a Harmonic world and ROS configuration from pinned inputs."""

from copy import deepcopy
import hashlib
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

from namuhx_a1_gazebo.agent.nav2.navigation.config import build_nav_params
from namuhx_a1_gazebo.agent.nav2.perception.sensors import (
    CAMERA_FOV,
    CAMERA_HEIGHT,
    CAMERA_SIZE,
    pose,
    SCAN_TOPICS,
)
from namuhx_a1_gazebo.simulation.small_house.config import HOUSE, RESOURCES, robot_directory
import yaml

HOUSE_PACKAGE = Path('playground_kobuki/easynav_playground_kobuki_worlds')
HOUSE_REVISION = 'e50bde2df22004f6eb231932fc6b5d4c321b8818'


def elements(parent, values):
    for name, value in values.items():
        ET.SubElement(parent, name).text = str(value)


def system(parent, filename, name, values=None):
    plugin = ET.SubElement(parent, 'plugin', filename=filename, name=name)
    elements(plugin, values or {})


def write_xml(tree, file):
    ET.indent(tree)
    tree.write(file, encoding='utf-8', xml_declaration=True)


def bridge_entry(ros, gz, ros_type, gz_type, direction='GZ_TO_ROS', qos=None, *, lazy=False):
    entry = {
        'ros_topic_name': ros,
        'gz_topic_name': gz,
        'ros_type_name': ros_type,
        'gz_type_name': f'gz.msgs.{gz_type}',
        'direction': direction,
    }
    if qos:
        entry['qos_profile'] = qos
    if lazy:
        entry['lazy'] = True
    return entry


def robot_description():
    """Read the original geometry and sensor values without loading Classic plugins."""
    import xacro

    source = robot_directory()
    urdf = ET.fromstring(xacro.process_file(str(source / 'urdf/a1.xacro')).toxml())

    drive = urdf.find("./gazebo/plugin[@name='diff_drive_controller']")
    lidar_sensors = [
        urdf.find(f"./gazebo[@reference='base_sensor_lidar_{side}']/sensor")
        for side in SCAN_TOPICS
    ]
    # Use the ROS robot description for TF and native Gazebo systems for simulation.
    for extension in urdf.findall('gazebo'):
        urdf.remove(extension)
    for mesh in urdf.findall('.//mesh'):
        mesh.set('filename', (source / 'meshes' / Path(mesh.get('filename')).name).as_uri())
    return urdf, drive, lidar_sensors


def build_robot(work, plugin_path, world):
    urdf, drive, lidar_sensors = robot_description()
    urdf_path = work / 'a1.urdf'
    write_xml(ET.ElementTree(urdf), urdf_path)
    model = ET.fromstring(subprocess.check_output(['gz', 'sdf', '-p', str(urdf_path)])).find(
        'model'
    )
    if model is None:
        raise RuntimeError('SDFormat conversion did not produce an A1 model')
    model.set('name', 'a1')
    ET.SubElement(model, 'pose').text = '0 0 0.012 0 0 0'

    system(model, str(plugin_path), 'rtrnc::DriveGuard')
    system(
        model,
        'gz-sim-diff-drive-system',
        'gz::sim::systems::DiffDrive',
        {
            'left_joint': drive.findtext('left_joint'),
            'right_joint': drive.findtext('right_joint'),
            'wheel_separation': drive.findtext('wheel_separation'),
            'wheel_radius': float(drive.findtext('wheel_diameter')) / 2,
            'topic': '/model/a1/drive_target',
            'odom_topic': '/model/a1/odometry',
            'tf_topic': '/model/a1/tf',
            'frame_id': 'odom',
            'child_frame_id': 'base_link',
            'odom_publish_frequency': 30,
            'max_linear_velocity': 0.25,
            'min_linear_velocity': -0.12,
            'max_angular_velocity': 1.0,
            'min_angular_velocity': -1.0,
        },
    )
    system(
        model,
        'gz-sim-joint-state-publisher-system',
        'gz::sim::systems::JointStatePublisher',
        {'topic': '/model/a1/joint_states'},
    )

    bridge = [
        bridge_entry(
            '/cmd_vel', '/model/a1/cmd_vel', 'geometry_msgs/msg/Twist', 'Twist', 'ROS_TO_GZ'
        ),
        bridge_entry('/odom', '/model/a1/odometry', 'nav_msgs/msg/Odometry', 'Odometry'),
        bridge_entry('/tf', '/model/a1/tf', 'tf2_msgs/msg/TFMessage', 'Pose_V'),
        bridge_entry(
            '/joint_states', '/model/a1/joint_states', 'sensor_msgs/msg/JointState', 'Model'
        ),
        bridge_entry(
            '/a1/evaluation_pose',
            '/model/a1/evaluation_pose',
            'geometry_msgs/msg/PoseStamped',
            'Pose',
        ),
    ]

    chassis = model.find("./link[@name='base_link']")
    for (side, ros_topic), original in zip(SCAN_TOPICS.items(), lidar_sensors, strict=True):
        frame = f'base_sensor_lidar_{side}'
        topic = f'/model/a1{ros_topic}'
        sensor = ET.SubElement(chassis, 'sensor', name=f'lidar_{side}', type='gpu_lidar')
        elements(
            sensor,
            {
                'pose': pose(urdf, frame),
                'update_rate': original.findtext('update_rate'),
                'topic': topic,
                'gz_frame_id': frame,
                'always_on': 'true',
            },
        )
        lidar = deepcopy(original.find('ray'))
        lidar.tag = 'lidar'
        sensor.append(lidar)
        bridge.append(
            bridge_entry(
                ros_topic, topic, 'sensor_msgs/msg/LaserScan', 'LaserScan', qos='SENSOR_DATA'
            )
        )

    for index, (link, collision) in enumerate(
        (link, collision)
        for link in model.findall('link')
        for collision in link.findall('collision')
    ):
        name = f'contact_{index}'
        sensor = ET.SubElement(link, 'sensor', name=name, type='contact')
        elements(sensor, {'always_on': 'true'})
        elements(ET.SubElement(sensor, 'contact'), {'collision': collision.get('name')})
        topic = (
            f'/world/{world.get("name")}/model/a1/link/{link.get("name")}/sensor/{name}/contact'
        )
        bridge.append(
            bridge_entry(
                '/a1/contacts',
                topic,
                'ros_gz_interfaces/msg/Contacts',
                'Contacts',
                qos='SENSOR_DATA',
                lazy=True,
            )
        )

    world.append(model)
    (work / 'robot.yaml').write_text(
        yaml.safe_dump(
            {
                'robot_state_publisher': {
                    'ros__parameters': {
                        'robot_description': urdf_path.read_text(),
                        'use_sim_time': True,
                    }
                }
            }
        ),
        encoding='utf-8',
    )
    return bridge


def add_camera(world):
    model = ET.SubElement(world, 'model', name='evaluation_camera')
    elements(model, {'static': 'true', 'pose': f'0 0 {CAMERA_HEIGHT} 0 1.57079633 -1.57079633'})
    link = ET.SubElement(model, 'link', name='camera_mount')
    sensor = ET.SubElement(link, 'sensor', name='overhead', type='camera')
    elements(sensor, {'always_on': 'false', 'update_rate': 3, 'topic': '/a1/overhead'})
    camera = ET.SubElement(sensor, 'camera')
    elements(camera, {'horizontal_fov': CAMERA_FOV})
    elements(
        ET.SubElement(camera, 'image'),
        {'width': CAMERA_SIZE[0], 'height': CAMERA_SIZE[1], 'format': 'R8G8B8'},
    )
    elements(ET.SubElement(camera, 'clip'), {'near': 0.10, 'far': 35.0})
    # Viser renders from poses. Only bridge frames while an overhead client is listening.
    return bridge_entry(
        '/a1/overhead',
        '/a1/overhead',
        'sensor_msgs/msg/Image',
        'Image',
        qos='SENSOR_DATA',
        lazy=True,
    )


def house_directory(house_repo=None):
    """Verify the provisioned export by default. Keep pinned external checkouts compatible."""
    if house_repo is not None:
        actual = subprocess.check_output(
            ['git', '-C', str(house_repo), 'rev-parse', 'HEAD'], text=True
        ).strip()
        if actual != HOUSE_REVISION:
            raise ValueError(f'Expected Small House revision {HOUSE_REVISION}, got {actual}')
        return house_repo / HOUSE_PACKAGE

    house = HOUSE
    revision, *files = (RESOURCES / 'assets/small_house.sha256').read_text().splitlines()
    if revision != f'# {HOUSE_REVISION}' or not files:
        raise ValueError('Wrong Small House asset manifest')
    for line in files:
        expected, relative = line.split('  ', 1)
        if hashlib.sha256((house / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Small House asset changed: {relative}')
    return house


def prepare(
    house_repo,
    work,
    stage,
    real_time_factor,
    plugin_path,
    camera=False,
    nav_server_timeout_ms=None,
    *,
    mppi_traces=False,
):
    house = house_directory(house_repo)
    tree = ET.parse(house / 'worlds' / 'small_house.world')
    world = tree.getroot().find('world')
    for item in {node.text.strip() for node in world.findall('.//uri')}:
        if (
            item.startswith('model://')
            and not (house / 'models' / item[8:] / 'model.config').is_file()
        ):
            raise FileNotFoundError(f'Small House model missing: {item}')
    world.find('physics/real_time_factor').text = str(real_time_factor)
    bridge = [
        bridge_entry(
            '/clock',
            f'/world/{world.get("name")}/clock',
            'rosgraph_msgs/msg/Clock',
            'Clock',
            qos='CLOCK',
        )
    ]
    if stage != 'house':
        system(world, 'gz-sim-contact-system', 'gz::sim::systems::Contact')
        bridge.extend(build_robot(work, plugin_path, world))
    if stage == 'nav':
        build_nav_params(work, house, nav_server_timeout_ms, mppi_traces=mppi_traces)
    if camera:
        bridge.append(add_camera(world))

    (work / 'bridge.yaml').write_text(yaml.safe_dump(bridge, sort_keys=False), encoding='utf-8')
    write_xml(tree, work / 'small_house.sdf')
    return house

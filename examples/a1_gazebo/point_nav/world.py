"""Generate a Harmonic world from the original robot and occupancy grid."""
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import numpy as np

from self_drive_sim.agent.map import Map, OCCUPANCY_GRID_MAP1
from self_drive_sim.simulation.floor_map import FloorMap

ROOT = Path(__file__).resolve().parents[3] / 'src'
START = (0., -2.)


def floor_map():
    cells = Map().string_to_np_array_map(OCCUPANCY_GRID_MAP1)
    return FloorMap(cells.shape, wall_grid=cells, grid_size=.2, grid_origin=(25, 25))


def tag(parent, name, value):
    ET.SubElement(parent, name).text = str(value)


def system(parent, filename, name, **options):
    plugin = ET.SubElement(parent, 'plugin', filename='gz-sim-'+filename+'-system',
                           name='gz::sim::systems::'+name)
    for key, value in options.items():
        tag(plugin, key, value)


def robot_model(folder):
    urdf = folder / 'a1.urdf'
    subprocess.run(['xacro', str(ROOT/'namuhx-a1/urdf/a1.xacro'), '-o', str(urdf)], check=True)
    sdf = subprocess.check_output(['gz', 'sdf', '-p', str(urdf)])
    robot = ET.fromstring(sdf).find('model')
    robot.set('name', 'a1')
    tag(robot, 'pose', f'{START[0]} {START[1]} 0.002 0 0 0')
    classic = robot.find("plugin[@name='diff_drive_controller']")
    system(robot, 'diff-drive', 'DiffDrive', left_joint=classic.findtext('left_joint'),
           right_joint=classic.findtext('right_joint'),
           wheel_radius=float(classic.findtext('wheel_diameter'))/2,
           wheel_separation=classic.findtext('wheel_separation'), topic='/a1/cmd_vel',
           odom_topic='/a1/wheel_odom')
    robot.remove(classic)
    # World-frame simulated localization, distinct from integrated wheel odometry.
    system(robot, 'odometry-publisher', 'OdometryPublisher',
           odom_topic='/a1/pose', odom_publish_frequency=40, dimensions=3)
    for link in robot.findall('link'):
        for sensor in link.findall('sensor'):
            if sensor.get('name') != 'base_sensor_lidar_front_sensor':
                link.remove(sensor)
                continue
            sensor.remove(sensor.find('plugin'))
            sensor.set('type', 'gpu_lidar')
            sensor.find('ray').tag = 'lidar'
            tag(sensor, 'topic', '/a1/scan')
            tag(sensor, 'always_on', 'true')
        for visual in link.findall('visual'):
            mesh = visual.find('geometry/mesh/uri')
            if mesh is not None:
                mesh.text = (ROOT/'namuhx-a1/meshes'/Path(mesh.text).name).as_uri()
            old = visual.find('material')
            if old is not None:
                visual.remove(old)
            material = ET.SubElement(visual, 'material')
            color = '.09 .13 .16' if mesh is None or mesh.text.endswith(('face.stl','grill.stl')) else '.76 .83 .86'
            tag(material, 'ambient', color+' 1')
            tag(material, 'diffuse', color+' 1')
    return robot


def box(link, name, position, size, color):
    for kind in ['visual', 'collision']:
        item = ET.SubElement(link, kind, name=name+'_'+kind)
        tag(item, 'pose', ' '.join(map(str, position))+' 0 0 0')
        tag(ET.SubElement(ET.SubElement(item, 'geometry'), 'box'), 'size', ' '.join(map(str, size)))
        if kind == 'visual':
            material = ET.SubElement(item, 'material')
            tag(material, 'ambient', color+' 1')
            tag(material, 'diffuse', color+' 1')


def rectangles(grid):
    cells = grid.copy()
    while cells.any():
        x, y = np.argwhere(cells)[0]
        i, j = x+1, y+1
        while i < cells.shape[0] and cells[i, y]:
            i += 1
        while j < cells.shape[1] and cells[x:i, j].all():
            j += 1
        cells[x:i, y:j] = False
        yield x, y, i-x, j-y


def make_world(folder):
    root = ET.Element('sdf', version='1.10')
    world = ET.SubElement(root, 'world', name='indoor')
    physics = ET.SubElement(world, 'physics', name='physics', type='ignored')
    tag(physics, 'max_step_size', .002)
    tag(physics, 'real_time_factor', 1)
    for filename, name in [('physics','Physics'), ('user-commands','UserCommands'),
                           ('scene-broadcaster','SceneBroadcaster')]:
        system(world, filename, name)
    system(world, 'sensors', 'Sensors', render_engine='ogre')
    scene = ET.SubElement(world, 'scene')
    tag(scene, 'grid', 'false')
    tag(scene, 'ambient', '.47 .51 .56 1')
    tag(scene, 'background', '.09 .12 .17 1')
    light = ET.SubElement(world, 'light', type='directional', name='sun')
    tag(light, 'pose', '0 0 10 0 0 0')
    tag(light, 'direction', '.25 -.35 -1')
    tag(light, 'diffuse', '.8 .78 .75 1')
    tag(light, 'cast_shadows', 'true')
    model = ET.SubElement(world, 'model', name='rooms')
    tag(model, 'static', 'true')
    link = ET.SubElement(model, 'link', name='building')
    fm = floor_map()
    box(link, 'floor', (-.1,-.1,-.05), (10,10,.1), '.56 .62 .67')
    for n, (x,y,w,h) in enumerate(rectangles(fm.wall_grid)):
        xy = fm.grid2pos((x+(w-1)/2, y+(h-1)/2))
        box(link, f'wall_{n}', (*xy,.24), (w*fm.grid_size,h*fm.grid_size,.48), '.15 .24 .34')
    target = ET.SubElement(world, 'model', name='destination')
    tag(target, 'static', 'true')
    tag(target, 'pose', '0 0 -2 0 0 0')
    visual = ET.SubElement(ET.SubElement(target,'link',name='pin'),'visual',name='goal')
    cylinder = ET.SubElement(ET.SubElement(visual,'geometry'),'cylinder')
    tag(cylinder, 'radius', .14)
    tag(cylinder, 'length', .008)
    mat = ET.SubElement(visual,'material')
    tag(mat,'diffuse','1 .22 .03 1')
    tag(mat,'emissive','.95 .14 .01 1')
    world.append(robot_model(folder))
    out = folder / 'indoor.sdf'
    ET.indent(root)
    ET.ElementTree(root).write(out, encoding='utf-8')
    return out

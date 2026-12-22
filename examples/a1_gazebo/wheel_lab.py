"""A1 differential drive lab. Run python3 wheel_lab.py [left_rad_s right_rad_s]."""
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from queue import Queue, Empty

from point_nav.world import make_world, system


def experiment(folder, trials):
    # Direct joint commands avoid using DiffDrive's own kinematic equations.
    path = make_world(folder)
    sdf = ET.parse(path)
    world = sdf.find('world')
    world.remove(world.find("plugin[@name='gz::sim::systems::Sensors']"))
    link = world.find("model[@name='rooms']/link")
    for item in list(link):
        if item.get('name', '').startswith('wall_'):
            link.remove(item)
    robot = world.find("model[@name='a1']")
    base = robot.find("link[@name='base_link']")
    base.remove(base.find('sensor'))
    drive = robot.find("plugin[@name='gz::sim::systems::DiffDrive']")
    r = float(drive.findtext('wheel_radius'))
    track = float(drive.findtext('wheel_separation'))
    robot.remove(drive)
    for side in ('left', 'right'):
        system(robot, 'joint-controller', 'JointController',
               joint_name=drive.findtext(side+'_joint'), topic='/wheel/'+side)
    sdf.write(path)
    env = dict(os.environ, GZ_PARTITION=f'a1-lab-{os.getpid()}', GZ_IP='127.0.0.1')
    os.environ['GZ_PARTITION'] = env['GZ_PARTITION']
    os.environ['GZ_IP'] = env['GZ_IP']
    from gz.transport13 import Node
    from gz.msgs10.double_pb2 import Double
    from gz.msgs10.odometry_pb2 import Odometry
    sim = subprocess.Popen(['gz','sim','-s','-r',str(path)], env=env, start_new_session=True)
    try:
        node = Node()
        samples = Queue()
        node.subscribe(Odometry, '/a1/pose', samples.put)
        pubs = [node.advertise('/wheel/'+s, Double) for s in ('left','right')]
        print('wheel rad/s  | theory v, yaw rate | Gazebo v, yaw rate')
        for left, right in trials:
            data = []
            deadline = time.monotonic()+15
            while not data or data[-1][0]-data[0][0] < 3:
                if time.monotonic()>deadline or sim.poll() is not None:
                    raise RuntimeError('No Gazebo pose updates')
                for pub, speed in zip(pubs, (left,right)):
                    pub.publish(Double(data=float(speed)))
                try:
                    msg = samples.get(timeout=.2)
                except Empty:
                    continue
                stamp = msg.header.stamp
                p, q = msg.pose.position, msg.pose.orientation
                yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
                data.append((stamp.sec+stamp.nsec*1e-9, p.x, p.y, yaw))
            # Ignore the first second. Project arc increments onto the local forward axis.
            steady = [row for row in data if row[0]-data[0][0] >= 1]
            dt = steady[-1][0]-steady[0][0]
            distance = angle = 0.
            for (_,x,y,a),(_,xx,yy,b) in zip(steady,steady[1:]):
                da = math.remainder(b-a, 2*math.pi)
                angle += da
                distance += (xx-x)*math.cos(a+da/2)+(yy-y)*math.sin(a+da/2)
            v = r*(right+left)/2
            w = r*(right-left)/track
            print(f'{left:4g} {right:4g}    | {v:8.5f} {w:8.5f}  | {distance/dt:8.5f} {angle/dt:8.5f}',flush=True)
    finally:
        if sim.poll() is None:
            os.killpg(sim.pid,signal.SIGINT)
            sim.wait(timeout=8)


if __name__ == '__main__':
    cases = [(4,4),(2,4),(-2,2)]
    if len(sys.argv)>1:
        left,right = map(float,sys.argv[1:])
        if not all(abs(w)<=6 for w in (left,right)):
            raise SystemExit('Use wheel speeds from -6 to 6 rad/s')
        cases = [(left,right)]
    with tempfile.TemporaryDirectory() as directory:
        experiment(Path(directory),cases)

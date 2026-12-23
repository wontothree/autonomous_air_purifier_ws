"""Camera geometry, scan conventions and fixed sensor transforms."""

CAMERA_HEIGHT = 17.
CAMERA_FOV = 1.10
CAMERA_SIZE = (960, 600)
SCAN_TOPICS = {'front': '/scan_front', 'back': '/scan_back'}
SCAN_SAMPLES = 241
MAX_SAMPLE_SKEW_NS = 300_000_000


def stamp_ns(stamp):
    """ROS simulation time. Zero means the source provided no usable timestamp."""
    if stamp is None or stamp.sec < 0 or not 0 <= stamp.nanosec < 1_000_000_000:
        return None
    return stamp.sec * 1_000_000_000 + stamp.nanosec or None


def pose(urdf, frame):
    """Compose the A1 sensor's fixed joint chain, whose rotations are about Z."""
    from math import cos, sin

    fixed = {joint.find('child').get('link'): joint for joint in urdf.findall('joint')}
    chain = []
    while frame != 'base_link':
        if len(chain) >= len(fixed):
            raise ValueError(f'Cyclic scan frame hierarchy at {frame}')
        joint = fixed[frame]
        if joint.get('type') != 'fixed':
            raise ValueError(f'Scan frame has a moving joint: {frame}')
        origin = joint.find('origin')
        x, y, z = map(float, origin.get('xyz').split())
        roll, pitch, yaw = map(float, origin.get('rpy').split())
        if abs(roll) + abs(pitch) > 1e-9:
            raise ValueError(f'Scan frame has a nonplanar joint: {frame}')
        chain.append((x, y, z, yaw))
        frame = joint.find('parent').get('link')

    x = y = z = yaw = 0.0
    for dx, dy, dz, turn in reversed(chain):
        x += cos(yaw) * dx - sin(yaw) * dy
        y += sin(yaw) * dx + cos(yaw) * dy
        z += dz
        yaw += turn
    return f'{x:.8f} {y:.8f} {z:.8f} 0 0 {yaw:.8f}'

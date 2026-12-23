"""Illustrative articulated gait driven by Gazebo displacement, never by wall time."""

from math import cos, dist, pi, sin

import trimesh


class WalkingFigure:
    def __init__(self, scene):
        self.root = scene.add_frame('/pedestrian', show_axes=False, visible=False)
        self.previous = None
        self.phase = self.stride = 0.0
        self.limbs = []
        scene.add_label('/pedestrian/name', '보행자', position=(0.0, 0.0, 1.86))

        shape = trimesh.creation.icosphere(subdivisions=2)

        def part(path, center, radii, color):
            scene.add_mesh_simple(
                '/pedestrian/' + path,
                vertices=shape.vertices * radii,
                faces=shape.faces,
                color=color,
                position=center,
            )

        def joint(side, name, xyz):
            return scene.add_frame(f'/pedestrian/{side}/{name}', position=xyz, show_axes=False)

        skin, shirt, pants = (235, 172, 122), (252, 116, 40), (48, 65, 94)
        part('torso', (0, 0, 1.155), (0.147, 0.193, 0.35), shirt)
        part('waist', (0, 0, 0.89), (0.14, 0.165, 0.135), pants)
        part('neck', (0, 0, 1.475), (0.072, 0.072, 0.1), skin)
        part('head', (0.008, 0, 1.6), (0.108, 0.10, 0.14), skin)
        part('hair', (-0.013, 0, 1.67), (0.11, 0.105, 0.085), (58, 40, 33))
        part('nose', (0.109, 0, 1.59), (0.026, 0.02, 0.025), skin)
        for side, sign in [('left', 1), ('right', -1)]:
            hip = joint(side, 'hip', (0, 0.084 * sign, 0.89))
            knee = joint(side, 'hip/knee', (0, 0, -0.415))
            shoulder = joint(side, 'arm', (0, 0.197 * sign, 1.39))
            elbow = joint(side, 'arm/elbow', (0, 0, -0.29))
            self.limbs.append((sign, hip, knee, shoulder, elbow))
            part(side + '/hip/thigh', (0, 0, -0.20), (0.09, 0.082, 0.24), pants)
            part(side + '/hip/knee/shin', (0, 0, -0.19), (0.068, 0.065, 0.23), pants)
            part(side + '/hip/knee/shoe', (0.045, 0, -0.405), (0.132, 0.062, 0.06), (32, 36, 46))
            part(side + '/arm/sleeve', (0, 0, -0.135), (0.066, 0.066, 0.19), shirt)
            part(side + '/arm/elbow/forearm', (0, 0, -0.13), (0.046, 0.045, 0.157), skin)
            part(side + '/arm/elbow/hand', (0, 0, -0.286), (0.045, 0.042, 0.07), skin)

    def update(self, sample):
        self.root.visible = sample is not None
        if sample is None:
            self.previous = None
            return
        pos, quat = sample
        self.root.position, self.root.wxyz = pos, quat
        delta = dist(pos, self.previous) if self.previous else 0.0
        self.previous = pos
        if 0 < delta < 0.3:
            self.phase += 2 * pi * delta / 1.12
            self.stride = min(1.0, self.stride + 0.28)
        else:
            self.stride *= 0.82

        def pitch(angle):
            return (cos(angle / 2), 0.0, sin(angle / 2), 0.0)

        for sign, hip, knee, shoulder, elbow in self.limbs:
            swing = sign * self.stride * sin(self.phase)
            lift = self.stride * max(0, sign * cos(self.phase))
            hip.wxyz = pitch(-0.31 * swing - 0.31 * lift)
            knee.wxyz = pitch(0.10 + 0.65 * lift)
            shoulder.wxyz = pitch(0.27 * swing)
            elbow.wxyz = pitch(-0.24 - 0.09 * swing)

#!/usr/bin/env python3
"""Capture the Gazebo overhead camera as numbered images in simulation time."""

import argparse
from pathlib import Path
from time import monotonic

from PIL import Image
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image as ROSImage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--frames', type=int, default=1)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error('--frames must be positive')
    args.directory.mkdir(parents=True, exist_ok=False)
    rclpy.init()
    node = Node('a1_camera_capture')
    count = 0
    last_frame = monotonic()

    def capture(msg):
        nonlocal count, last_frame
        encoding = {'rgb8': 'RGB', 'bgr8': 'BGR', 'rgba8': 'RGBA', 'bgra8': 'BGRA'}.get(
            msg.encoding
        )
        if encoding is None:
            raise RuntimeError(f'Unsupported camera encoding: {msg.encoding}')
        mode = 'RGBA' if len(encoding) == 4 else 'RGB'
        image = Image.frombytes(
            mode, (msg.width, msg.height), bytes(msg.data), 'raw', encoding, msg.step
        )
        target = args.directory / f'{count:06d}.jpg'
        partial = target.with_suffix('.tmp')
        if mode == 'RGBA':
            image = image.convert('RGB')
        try:
            image.save(partial, format='JPEG', quality=88)
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
        count += 1
        last_frame = monotonic()

    try:
        node.create_subscription(ROSImage, '/a1/overhead', capture, qos_profile_sensor_data)
        while count < args.frames:
            rclpy.spin_once(node, timeout_sec=0.25)
            if monotonic() - last_frame >= 20.0:
                raise RuntimeError(f'Camera timed out after writing {count} frames')
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

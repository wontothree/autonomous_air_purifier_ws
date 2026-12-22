from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from point_nav.world import floor_map, make_world, rectangles


class GazeboTests(unittest.TestCase):
    def test_walls_match_planner(self):
        walls = floor_map().wall_grid
        coverage = np.zeros(walls.shape, dtype=int)
        for x, y, w, h in rectangles(walls):
            coverage[x:x+w, y:y+h] += 1
        np.testing.assert_array_equal(coverage, walls)

    @unittest.skipUnless(shutil.which("gz") and shutil.which("xacro"), "Gazebo and xacro required")
    def test_harmonic_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = make_world(Path(tmp))
            subprocess.run(['gz', 'sdf', '-k', str(path)], check=True, capture_output=True)
            model = ET.parse(path).find("world/model[@name='a1']")
            self.assertEqual(len(model.findall('.//mesh/uri')), 5)
            drive = model.find("plugin[@name='gz::sim::systems::DiffDrive']")
            self.assertAlmostEqual(float(drive.findtext('wheel_radius')), .0501)
            self.assertAlmostEqual(float(drive.findtext('wheel_separation')), .2138)
            self.assertEqual(drive.findtext('topic'), '/a1/cmd_vel')
            lidar = model.find("link/sensor[@type='gpu_lidar']")
            self.assertEqual(lidar.findtext("topic"), "/a1/scan")
            self.assertEqual(lidar.findtext('lidar/scan/horizontal/samples'), '241')

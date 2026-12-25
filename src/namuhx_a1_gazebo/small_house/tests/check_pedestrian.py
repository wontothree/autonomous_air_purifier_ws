"""Exercise the native LightSFM controller on the real Small House map without ROS."""

import math
import unittest

import numpy as np
from PIL import Image
from namuhx_a1_gazebo.simulation.small_house.config import HOUSE
from namuhx_a1_gazebo.simulation.small_house.pedestrian import Floor, Pedestrian, ROOMS, YIELD
import yaml


class WalkingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        maps = HOUSE / 'maps'
        info = yaml.safe_load((maps / 'home2.yaml').read_text())
        with Image.open(maps / info['image']) as pgm:
            free = np.flipud(np.asarray(pgm)) > 255 * (1 - info['free_thresh'])
        cls.floor = Floor(free, info['origin'][:2], info['resolution'])

    def test_house_tour(self):
        robot = (2.97, -0.91)
        person = Pedestrian(self.floor, (7.2, -2.84))
        visited = []
        for _ in range(1600):
            goal, before = person.room, person.pos.copy()
            person.step(0.05, robot)
            self.assertLessEqual(math.dist(before, person.pos), 0.05 * 0.75 + 1e-8)
            self.assertGreaterEqual(math.dist(person.pos, robot), YIELD)
            self.assertGreaterEqual(self.floor.clear[self.floor.cell(person.pos)], 0.285)
            if person.activity == '도착':
                self.assertLess(math.dist(person.pos, ROOMS[goal]), 0.23)
                self.assertTrue(1.5 <= person.rest <= 4.0)
                if visited:
                    self.assertNotEqual(goal, visited[-1])
                visited.append(goal)
        self.assertEqual(person.visits, len(visited))
        self.assertGreaterEqual(person.visits, 3)

    def test_yield_and_resume(self):
        person = Pedestrian(self.floor, ROOMS['주방'])
        start = person.pos.copy()
        person.step(0.05, start + (0.5, 0.0))
        self.assertEqual(person.activity, 'A1 양보')
        np.testing.assert_array_equal(person.pos, start)
        for _ in range(40):
            person.step(0.05, (2.97, -0.91))
        self.assertGreater(math.dist(start, person.pos), 0.5)

    def test_occupied_destination(self):
        person = Pedestrian(self.floor, ROOMS['주방'])
        person.room = '침실'
        person.plan(ROOMS['침실'])
        self.assertEqual(person.room, '거실')
        self.assertTrue(person.route)


if __name__ == '__main__':
    unittest.main()

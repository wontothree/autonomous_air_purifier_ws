import math
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from navigate import NavigationWindow


class ClickNavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = NavigationWindow()
        self.window.timer.stop()
        self.window.resize(800, 720)
        self.window.show()
        self.addCleanup(self.window.close)
        self.agent = self.window.drive.agent

    def click(self, xy):
        pos = self.window.screen(xy).toPoint()
        QTest.mouseClick(self.window, Qt.LeftButton, pos=pos)
        self.app.processEvents()
        self.assertLess(math.dist(self.window.drive.last_request, xy), .02)
        return self.window.drive.last_request

    def test_click_across_wall(self):
        target = self.click((-3., 2.))
        self.assertGreater(len(self.agent.navigator.waypoints), 1)
        for _ in range(600):
            self.window.advance()
            self.assertTrue(self.agent.planner.valid(self.agent.planner.cell(self.agent.pose[:2])))
            if self.agent.arrived:
                break
        self.assertTrue(self.agent.arrived)
        self.assertLessEqual(math.dist(self.agent.pose[:2], target), .05)
        stopped = self.agent.pose
        self.window.advance()
        self.assertEqual(self.agent.pose, stopped)

    def test_change_goal_and_reject_wall(self):
        self.click((2., -2.))
        for _ in range(12):
            self.window.advance()
        pose = self.agent.pose
        self.assertGreater(pose[0], 0)
        new = self.click((-3., 2.))
        self.assertEqual(self.agent.pose, pose)
        self.assertEqual(self.agent.navigator.waypoints[-1], new)
        self.click((-5., -5.))
        self.assertEqual(self.agent.state, "UNREACHABLE")
        self.window.advance()
        self.assertEqual(self.agent.pose, pose)
        self.click((1., -2.))
        self.assertEqual(self.agent.state, "NAVIGATING")

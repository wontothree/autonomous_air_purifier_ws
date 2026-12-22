"""Run with python3 navigate.py. Click anywhere on the light floor."""
import math
import sys

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import QApplication, QWidget

from self_drive_sim.simulation.indoor import IndoorDrive


class NavigationWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.drive = IndoorDrive()
        self.setWindowTitle("A1  ·  실내 자율주행")
        self.resize(740, 840)
        self.setMinimumSize(430, 540)
        self.setMouseTracking(True)
        self.hover = None
        # Render the actual planning mask. Only the light floor is selectable.
        planner = self.drive.agent.planner
        self.lower = planner.lower
        self.span = planner.step * planner.free.shape[0]
        floor = self.drive.floor.wall_grid
        ratio = planner.free.shape[0] // floor.shape[0]
        walls = floor.repeat(ratio, axis=0).repeat(ratio, axis=1)
        pixels = np.where(walls, 0xff293c50, np.where(planner.free, 0xfff9fbfc, 0xffdbe4eb))
        rgb = np.ascontiguousarray(pixels.T[::-1], dtype=np.uint32)
        self.image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], QImage.Format_RGB32).copy()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.advance)
        self.timer.start(33)

    @property
    def area(self):
        size = min(self.width()-48, self.height()-156)
        return QRectF((self.width()-size)/2, (self.height()-size)/2 + 12, size, size)

    def screen(self, xy):
        u, v = (np.asarray(xy) - self.lower) / self.span
        box = self.area
        return QPointF(box.left()+u*box.width(), box.bottom()-v*box.height())

    def world(self, pos):
        box = self.area
        uv = np.array([pos.x()-box.left(), box.bottom()-pos.y()]) / box.width()
        return tuple(self.lower + self.span * uv)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self.area.contains(event.localPos()):
            self.drive.click(self.world(event.localPos()))
            self.update()

    def mouseMoveEvent(self, event):
        self.hover = event.localPos() if self.area.contains(event.localPos()) else None
        self.setCursor(Qt.CrossCursor if self.hover else Qt.ArrowCursor)
        self.update()

    def leaveEvent(self, event):
        self.hover = None
        self.update()

    def advance(self):
        if self.drive.agent.navigator.waypoints:
            self.drive.tick()
            self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor('#f0f4f7'))
        box = self.area
        left, top = box.left(), box.top()
        agent = self.drive.agent
        state = agent.state
        status, color = {
            'IDLE': ('대기 중', '#356183'),
            'NAVIGATING': ('주행 중', '#1564d5'),
            'ARRIVED': ('도착', '#00816b'),
            'UNREACHABLE': ('이동 불가', '#c34829'),
            'BLOCKED': ('장애물 감지', '#c34829'),
            'WAITING_FOR_SCAN': ('센서 대기', '#c34829'),
        }[state]

        def label(rect, message, size, ink, bold=False, align=Qt.AlignLeft):
            font = QFont('Noto Sans CJK KR')
            font.setPixelSize(size)
            font.setBold(bold)
            p.setFont(font)
            p.setPen(QColor(ink))
            p.drawText(rect, align | Qt.AlignVCenter, message)

        label(QRectF(left, top-83, 280, 38), 'A1  실내 자율주행', 23, '#172f45', True)
        hint = ('벽에서 떨어진 흰색 바닥을 다시 클릭하세요.' if state == 'UNREACHABLE'
                else '흰색 바닥을 클릭하면 해당 위치로 이동합니다.')
        label(QRectF(left, top-45, box.width(), 26), hint, 14, '#536a7c')
        label(QRectF(box.right()-130, top-79, 130, 34), '●  '+status, 15, color, True, Qt.AlignRight)
        p.drawImage(box, self.image)
        p.setPen(QPen(QColor(82, 109, 134, 30), 1))
        for i in range(1, 10):
            offset = i * box.width()/10
            p.drawLine(QPointF(left+offset, top), QPointF(left+offset, box.bottom()))
            p.drawLine(QPointF(left, top+offset), QPointF(box.right(), top+offset))

        robot = self.screen(agent.pose[:2])
        if agent.navigator.waypoints:
            route = QPolygonF([robot] + [self.screen(pt) for pt in agent.navigator.waypoints])
            for ink, width in [('#ffffff', 7), ('#236ded', 3.5)]:
                p.setPen(QPen(QColor(ink), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.drawPolyline(route)
        if self.drive.last_request:
            mark = self.screen(self.drive.last_request)
            p.setPen(QPen(QColor('white'), 2))
            p.setBrush(QColor('#fa693e'))
            p.drawEllipse(mark, 10, 10)
            if state == 'UNREACHABLE':
                p.drawLine(mark + QPointF(-4, -4), mark + QPointF(4, 4))
                p.drawLine(mark + QPointF(4, -4), mark + QPointF(-4, 4))
            else:
                p.setBrush(QColor('white'))
                p.drawEllipse(mark, 3, 3)
        p.save()
        p.translate(robot)
        p.rotate(-math.degrees(agent.pose[2]))
        radius = max(10, box.width() * .0188)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 167, 141, 42))
        p.drawEllipse(QPointF(), radius+6, radius+6)
        p.setPen(QPen(QColor('white'), 2))
        p.setBrush(QColor('#008875'))
        p.drawEllipse(QPointF(), radius, radius)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor('white'))
        p.drawPolygon(QPolygonF([QPointF(radius*.66, 0), QPointF(-radius*.46, -radius*.5),
                                QPointF(-radius*.22, 0), QPointF(-radius*.46, radius*.5)]))
        p.restore()
        y = box.bottom()+11
        label(QRectF(left, y, 92, 30), '●  A1', 13, '#008875', True)
        label(QRectF(left+69, y, 90, 30), '●  목적지', 13, '#d7522a', True)
        label(QRectF(left+159, y, 90, 30), '━  경로', 13, '#236ded', True)
        label(QRectF(box.right()-140, y, 140, 30), '시뮬레이션  ×3', 13, '#536a7c', False, Qt.AlignRight)
        p.end()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    view = NavigationWindow()
    view.show()
    sys.exit(app.exec_())

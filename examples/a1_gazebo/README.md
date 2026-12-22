# A1 · Gazebo에서 클릭으로 이동하기

저장소 루트에서 그래픽 데스크톱을 사용해 아래 명령을 실행한다. 첫 실행 시 클릭 입력 플러그인을 자동으로 빌드한다.

```bash
cd examples/a1_gazebo
./run_gazebo.sh
```

Gazebo 3D 화면의 밝은 바닥을 왼쪽 버튼으로 한 번 클릭한다. 주황색 원은 목적지이고, 왼쪽 위에 주행 상태와 목표까지의 직선거리가 표시된다. 이동 중 다시 클릭하면 현재 위치에서 경로를 다시 계산한다. 벽 또는 여유 공간이 부족한 지점은 기존 주행을 취소하고 정지한다. 창을 닫거나 터미널에서 Ctrl+C를 누르면 종료한다.

![Gazebo에서 출입구를 통과하는 A1](docs/gazebo-navigation.png)

## 실행 환경

Ubuntu 24.04, ROS 2 Jazzy의 Gazebo Harmonic 8, gz-transport13 및 gz-msgs10 Python 바인딩, xacro, CMake, C++17 컴파일러, Qt5 Quick 및 Gazebo GUI 개발 패키지, Python 3, NumPy, SciPy로 검증했다. 실행 스크립트는 Jazzy 환경을 로드하고 실행마다 별도 Gazebo Transport 파티션을 사용한다. 소프트웨어 렌더링이 필요하면 환경 변수 `LIBGL_ALWAYS_SOFTWARE=1`을 지정한다.

## 동작 원리

- `point_nav/world.py`가 원본 `src/namuhx-a1/urdf/a1.xacro`를 URDF와 SDF로 변환한다. 원본 STL 5개와 조인트, 충돌 형상, 구동 치수를 사용한다. 실행용 SDF에서 기존 Classic 플러그인을 Harmonic의 DiffDrive와 전방 라이다로 교체한다. 그 외 센서는 비활성화한다.
- Gazebo 월드의 벽과 A* 경로 계획은 동일한 10 × 10 m 점유 지도를 사용한다. 위치는 시뮬레이터 월드 좌표 피드백을 사용한다. 실물 로봇용 위치 추정은 포함하지 않는다.
- `point_nav/gui`의 플러그인이 3D 클릭을 `/a1/goal`에 발행한다. `point_nav/control.py`는 `/a1/pose`와 `/a1/scan`을 받고 `/a1/cmd_vel`로 바퀴를 구동한다. 도착 기준은 5 cm이다. 전방 장애물이 경로를 막거나 센서 수신이 끊기면 정지한다. 지도에 없는 동적 장애물은 사라질 때까지 기다린다.
- `navigate.py`는 별도 2D 검증 도구다. Gazebo 실행에는 필요하지 않다.

## 테스트

```bash
cd examples/a1_gazebo
source /opt/ros/jazzy/setup.bash
python3 -B -m unittest discover -s tests -v
```

2D 클릭 테스트에는 PyQt5가 필요하다. Gazebo에서 직접 확인하려면 시작점 위쪽의 왼쪽 방을 클릭해 출입구 통과와 도착 표시를 확인한다.

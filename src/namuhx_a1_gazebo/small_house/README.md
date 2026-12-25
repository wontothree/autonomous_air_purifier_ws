# Small House 주행

ROS 2 Jazzy와 Gazebo Harmonic에서 A1의 목표를 웹 화면으로 지정한다.
현재 목표를 바꾸거나 주행 중 정지를 요청할 수 있다.
`train`, `test`, `debug`와 map0–3은 기존 명령으로 실행한다.
이 모드는 별도의 주행 시나리오이며 기존 학습 및 채점 루프를 호출하지 않는다.

## 최초 설정

Ubuntu 24.04, 시스템 Python 3.12, ROS 2 Jazzy 환경에서 작업 공간 루트로 이동한다.
추가 의존성은 이 모드를 사용할 때만 설치한다. 기본 렌더러는 Xvfb와 Mesa를 사용한다.

```bash
source /opt/ros/jazzy/setup.bash
sudo apt-get update
sudo xargs -a src/namuhx_a1_gazebo/small_house/deploy/apt-packages.txt apt-get install -y
colcon build
source install/setup.bash
ros2 run namuhx_a1_gazebo nav2 setup
```

`setup`은 [목록](assets/small_house.sha256)에 고정된 월드 파일 352개를
공개 원본에서 내려받아 검증한다. 다운로드는 약 64 MB이며 최초 설정에 수 분이 걸릴 수 있다.
목록의 모든 SHA-256 값이 일치한 뒤에만 파일을 사용한다.
기존 Small House 파일이 있다면 아래 명령으로 먼저 준비할 수 있다.

```bash
export A1_HOUSE_DIR="$HOME/.cache/namuhx/small_house"
python3 src/namuhx_a1_gazebo/small_house/deploy/fetch_house.py --source /path/to/small_house
```

별도 경로를 지정한 경우 실행할 터미널에서도 같은 환경 변수를 설정한다.
기본적으로 설치 경로별로 `~/.cache/namuhx_a1_gazebo/` 아래에 가상환경, CMake 출력,
월드, 로그와 압축 파일을 보관한다. 전용 디렉터리를 지정하려면 설정 전부터
`A1_STATE_DIR`에 절대 경로를 사용한다. 설치 폴더에 쓰기 권한이 없어도 된다.
C++ 노드와 플러그인은 이 모드의 `setup` 또는 `build`에서만 빌드한다.

## 주행

새 터미널에서는 작업 공간 루트에서 `source install/setup.bash`를 실행한다.

```bash
ros2 launch namuhx_a1_gazebo nav2_launch_small_house.py
```

`Dashboard ready`가 나타나면 [주행 화면](http://127.0.0.1:8810/mission)을 연다.
서버에서 실행할 때는 SSH 포트 포워딩을 사용한다. 빈 바닥을 클릭하면 이동하고,
새 위치를 선택하면 기존 목표의 종료가 확인된 뒤 새 목표를 실행한다.
정지 요청 직후에는 `stopping`이 표시된다. 목표 해제 후 0.3초 동안 정지 상태가
관측되면 `stopped`와 `busy=false`를 보고한다. 브라우저를 닫아도 주행은 계속된다.
시뮬레이션 종료는 실행 터미널에서 Ctrl+C를 누른다.

| launch 인자 | 기본값 | 용도 |
| --- | --- | --- |
| `domain` | `ROS_DOMAIN_ID` 또는 93 | 별도 ROS 그래프에 사용할 번호 0–101 |
| `port` | 8810 | 로컬 대시보드 포트 |
| `renderer` | `software` | GPU를 사용할 때 `egl` |
| `viewer` | `true` | 대시보드와 상부 카메라 없이 주행하려면 `false` |
| `run_dir` | 실행마다 새 경로 | 아직 존재하지 않는 로그 디렉터리 |

이미 다른 A1이 실행 중이면 다른 도메인과 포트를 선택하고 Gazebo 파티션을 분리한다.

```bash
export ROS_DOMAIN_ID=98 GZ_PARTITION=nav2-house-98
ros2 launch namuhx_a1_gazebo nav2_launch_small_house.py port:=18810
```

## 검증과 개발

```bash
ros2 run namuhx_a1_gazebo nav2 doctor
ros2 run namuhx_a1_gazebo nav2 test
ros2 run namuhx_a1_gazebo nav2 test-ros
node --test src/namuhx_a1_gazebo/small_house/tests/check_camera.cjs
```

`test-ros`는 비어 있는 도메인 101에서 모의 Nav2 서버를 사용한다.
카메라 화면 검사는 Node.js 18 이상에서 실행한다. 다음 검증은 새로 시작한 시뮬레이션에
실제 이동 및 정지 명령을 전송한다. 두 번째 터미널에서 같은 도메인과 파티션을 지정한다.

```bash
source install/setup.bash
export ROS_DOMAIN_ID=98 GZ_PARTITION=nav2-house-98
ros2 run namuhx_a1_gazebo nav2 status
ros2 run namuhx_a1_gazebo nav2 acceptance --output "$PWD/acceptance-$(date +%s).json"
```

출력에는 정지 시 속도, 주행 중 목표 변경, Gazebo 기준 도착 오차와 장애물 접촉 기록이 포함된다.
`tests/fixtures`는 과거 검증에서 회귀 검사에 필요한 값과 일부 시점의 관측만 추린 데이터다.

작업 공간 루트의 `./a1 setup`은 두 ROS 패키지 빌드와 선택 모드 설정을 수행한다.
코드를 수정한 뒤에는 `./a1 build`로 ROS 설치본과 C++ 빌드를 갱신한다.
`./a1 help`에서 상부 카메라, 보행자 브리지와 검증 명령을 확인할 수 있다.
`./a1 package`는 지도, 월드, 로봇 모델을 포함한 독립 배포본을 만든다.
압축을 푼 후 `a1-small-house-amcl/small_house/`에서 `./a1 setup`과 `./a1 run`을 실행한다.

## 구현 위치

- `namuhx_a1_gazebo/nav2.py`는 설치한 리소스와 작업 디렉터리를 연결한다.
- `namuhx_a1_gazebo/agent/nav2/`에 AMCL, Nav2 설정과 C++ 목표 관리기가 있다.
- `namuhx_a1_gazebo/simulation/small_house/`는 설치된 `namuhx-a1`의 Xacro 및 메시를 읽고
  실행 디렉터리에 Harmonic용 SDF를 생성한다. 원본 로봇 파일은 변경하지 않는다.
- `namuhx_a1_gazebo/visualization/`과 `namuhx_a1_gazebo/evaluation/`은 표시와 독립 검증을 담당한다.
- 정적 리소스나 배포 파일을 추가하면 `deploy/source-files.txt`에도 패키지 기준 경로를 기록한다.

[외부 자료 및 라이선스](THIRD_PARTY.md)

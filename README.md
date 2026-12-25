<div align="center">

  # NAMUH X A1
  
  Indoor Autonomous Navigation of Air Purifier Agent

  [![ROS2 Jazzy](https://img.shields.io/badge/ROS2-Jazzy-blue.svg)](https://docs.ros.org/en/jazzy/)
  [![Gazebo Harmonic](https://img.shields.io/badge/Gazebo-Harmonic-orange.svg)](https://gazebosim.org/)
  [![Ubuntu 24.04](https://img.shields.io/badge/Ubuntu-24.04-E95420.svg)](https://ubuntu.com/)
  [![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)

</div>

--- 

## 🚀 Quick Start

1. Install `Dev Containers` in Vscode Extentions
2. Click `Dev Containers: Rebuild and Reopen Containers`
3. Install Dependencies


```bash
source /opt/ros/jazzy/setup.bash
sudo apt-get update
sudo xargs -a src/namuhx_a1_gazebo/small_house/deploy/apt-packages.txt apt-get install -y
```

4. Build

```bash
colcon build
source install/setup.bash
ros2 run namuhx_a1_gazebo nav2 setup
```

5. Run

```bash
unset A1_HOUSE_DIR
source install/setup.bash
ros2 launch namuhx_a1_gazebo nav2_launch_small_house.py
```

6. Simulation

[http://127.0.0.1:8810/mission](http://127.0.0.1:8810/mission)

## Optional Small House navigation

[Run A1 with Nav2](src/namuhx_a1_gazebo/small_house/README.md) on ROS 2 Jazzy and Gazebo Harmonic.
This mode provides a browser dashboard for setting, replacing and stopping a goal.

---







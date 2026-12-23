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
3. Build


```bash
source /opt/ros/jazzy/setup.bash
sudo apt-get update
sudo xargs -a src/self_drive_sim/small_house/deploy/apt-packages.txt apt-get install -y
colcon build
source install/setup.bash
ros2 run self_drive_sim nav2 setup
```

```bash
export A1_HOUSE_DIR="$HOME/.cache/namuhx/small_house"
python3 src/self_drive_sim/small_house/deploy/fetch_house.py --source /path/to/small_house
```

```bash
ros2 launch self_drive_sim nav2_launch_small_house.py
```


## Optional Small House navigation

[Run A1 with Nav2](src/self_drive_sim/small_house/README.md) on ROS 2 Jazzy and Gazebo Harmonic.
This mode provides a browser dashboard for setting, replacing and stopping a goal.

---







<div align="center">

  # Air Purifier Agent
  
  Indoor Autonomous Navigation of Mobile Robot with 2D LiDAR and Odometry

  [![ROS2 Humble](https://img.shields.io/badge/ROS2-Humble-blue.svg)](https://docs.ros.org/en/humble/)
  [![Gazebo](https://img.shields.io/badge/Gazebo-11-orange.svg)](http://gazebosim.org/)

</div>

https://github.com/user-attachments/assets/5952e121-6102-4518-a836-806de1cbf719

--- 

## 🚀 Quick Start

1. Install `Dev Containers` in Vscode Extentions
2. Click `Dev Containers: Rebuild and Reopen Containers`
3. Build


```bash
# ~/namuhx_a1_ws 
colcon build
source /opt/ros/jazzy/setup.bash
source install/setup.bash
```

4. Run

```bash
ros2 launch self_drive_sim train_launch_map3.py
# or
ros2 launch self_drive_sim test_launch_map3.py
```

5. Simulation

[http://localhost:8080/vnc.html](http://localhost:8080/vnc.html)

---

## Optional Small House navigation

[Run A1 with Nav2](src/self_drive_sim/small_house/README.md) on ROS 2 Jazzy and Gazebo Harmonic.
This mode provides a browser dashboard for setting, replacing and stopping a goal.

## TO-DO

[] 

---







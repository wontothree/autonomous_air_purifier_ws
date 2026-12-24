# Docker Base Image
FROM ros:jazzy-ros-base

# Set environment
ENV DEBIAN_FRONTEND=noninteractive
ENV ROS_DISTRO=jazzy
ENV ROS_DOMAIN_ID=0

# # noVNC
# ENV QT_X11_NO_MITSHM=1
# ENV LIBGL_ALWAYS_SOFTWARE=1
# ENV DISPLAY=:1

# Create workspace
RUN mkdir -p /root/namuhx_a1_ws/src
WORKDIR /root/namuhx_a1_ws

# Update & install Gazebo ROS packages
RUN apt-get update && \
    apt-get install -y \
        ros-jazzy-desktop-full \
        ros-jazzy-ros-gz \
        ros-jazzy-joint-state-publisher && \
    rm -rf /var/lib/apt/lists/*

# Source ROS setup
RUN echo "source /opt/ros/jazzy/setup.bash" >> ~/.bashrc
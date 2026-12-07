FROM ros:jazzy-ros-base

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-venv python3-pip python3-dev git ffmpeg \
        libgl1 libglib2.0-0 \
        ros-jazzy-rmw-fastrtps-cpp \
        ros-jazzy-rmw-cyclonedds-cpp \
        ros-jazzy-cv-bridge \
        ros-jazzy-sensor-msgs ros-jazzy-std-msgs \
    && rm -rf /var/lib/apt/lists/*

# Create venv that inherits ROS 2 Jazzy's Python 3.12 packages (rclpy, sensor_msgs, std_msgs)
RUN python3 -m venv --system-site-packages /opt/vla_venv
ENV PATH=/opt/vla_venv/bin:$PATH \
    VIRTUAL_ENV=/opt/vla_venv \
    HF_HOME=/root/.cache/huggingface \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
 && pip install --no-cache-dir "lerobot[smolvla]" pyrealsense2

# Install ROS 2 Jazzy MoveIt 2, ros2_control, compilers, RViz2, and RealSense packages for FR3 ROS 2 nodes
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake python3-colcon-common-extensions \
        v4l-utils usbutils \
        ros-jazzy-moveit \
        ros-jazzy-moveit-planners-chomp \
        ros-jazzy-moveit-planners-stomp \
        ros-jazzy-trac-ik-kinematics-plugin \
        ros-jazzy-ros2-control \
        ros-jazzy-ros2-controllers \
        ros-jazzy-xacro \
        ros-jazzy-rviz2 \
        ros-jazzy-rqt-image-view \
        ros-jazzy-joint-state-publisher \
        ros-jazzy-joint-state-publisher-gui \
        ros-jazzy-example-interfaces \
        ros-jazzy-angles \
        ros-jazzy-realsense2-camera \
        ros-jazzy-realsense2-description \
        ros-jazzy-rosbridge-suite \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -g 990 render 2>/dev/null || true \
 && python3 -c 'p="/opt/ros/jazzy/lib/librmw_fastrtps_cpp.so"; d=open(p,"rb").read().replace(b"ros_discovery_info\x00",b"ros_discovery_jazy\x00",1); open(p,"wb").write(d)' \
 && echo 'source /opt/ros/jazzy/setup.bash' >> /root/.bashrc \
 && echo 'export PATH=/opt/vla_venv/bin:$PATH' >> /root/.bashrc

# Install dataset & visualization extras (datasets, rerun-sdk, etc.) for LeRobot learning & lerobot-dataset-viz
RUN pip install --no-cache-dir "lerobot[dataset-viz]==0.6.1"

# lerobot 0.6.1 declares transformers>=5.4.0,<5.6.0; without this pin pip leaves a newer one (5.22) and SmolVLA fails at
# `past_key_values.crop(prefix_len)`. Until the image is rebuilt, start-vla.sh overlays transformers 5.5.x from .pylib/.
RUN pip install --no-cache-dir "transformers>=5.4.0,<5.6.0" "tokenizers>=0.22.0,<=0.23.0" "peft>=0.17"

WORKDIR /root/fr3_vla_ws
CMD ["bash"]

FROM ros:jazzy-ros-base

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-venv python3-pip python3-dev git ffmpeg \
        libgl1 libglib2.0-0 v4l-utils usbutils \
        ros-jazzy-rmw-fastrtps-cpp ros-jazzy-rmw-cyclonedds-cpp \
        ros-jazzy-sensor-msgs ros-jazzy-std-msgs ros-jazzy-trajectory-msgs ros-jazzy-control-msgs \
        ros-jazzy-realsense2-camera ros-jazzy-realsense2-description \
        ros-jazzy-rosbridge-suite ros-jazzy-rviz2 ros-jazzy-rqt-image-view \
    && rm -rf /var/lib/apt/lists/*
# (MoveIt, CHOMP/STOMP, ros2_control, xacro, joint_state_publisher were installed before but nothing in this
#  repository uses them; the CRISP stack runs in its own container.)

# venv that sees ROS 2 Jazzy's Python 3.12 packages (rclpy, message types)
RUN python3 -m venv --system-site-packages /opt/vla_venv
ENV PATH=/opt/vla_venv/bin:$PATH \
    VIRTUAL_ENV=/opt/vla_venv \
    HF_HOME=/root/.cache/huggingface \
    PYTHONUNBUFFERED=1

# Target GPUs: RTX 4070 (sm_89, 8 GB) locally, AWS g5 (A10G), g6 (L4), g6e (L40S), p4d/p5 (A100/H100).
# PyTorch comes with the version LeRobot pins (standard PyPI CUDA wheels cover all of them). The host driver must be new
# enough for that wheel's CUDA version (check `nvidia-smi` "CUDA Version" >= torch.version.cuda).
ARG LEROBOT_VERSION=0.6.1
RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
 && pip install --no-cache-dir "lerobot[smolvla,dataset-viz]==${LEROBOT_VERSION}" pytest \
 && python3 -c "import torch; print('torch', torch.__version__, torch.cuda.get_arch_list() if torch.cuda.is_available() else 'archs: (no GPU at build)')"
# One pinned LeRobot install (before: unpinned lerobot[smolvla] followed by lerobot[dataset-viz]==0.6.1, i.e. whatever
# the resolver picked). pyrealsense2 is not installed: the ROS realsense2_camera driver is the only camera path.

# Fast DDS binary patch kept from the original image, reason undocumented (likely: Isaac Sim's bundled ROS 2 bridge
# publishes ros_discovery_info with an incompatible type). Side effect: nodes in this container are invisible to
# `ros2 node list` elsewhere (topics still work). Build with --build-arg PATCH_DISCOVERY=0 to test without it.
ARG PATCH_DISCOVERY=1
RUN groupadd -g 990 render 2>/dev/null || true \
 && if [ "$PATCH_DISCOVERY" = "1" ]; then python3 -c 'p="/opt/ros/jazzy/lib/librmw_fastrtps_cpp.so"; d=open(p,"rb").read(); assert b"ros_discovery_info\x00" in d; open(p,"wb").write(d.replace(b"ros_discovery_info\x00",b"ros_discovery_jazy\x00",1))'; fi \
 && echo 'source /opt/ros/jazzy/setup.bash' >> /root/.bashrc \
 && echo 'export PATH=/opt/vla_venv/bin:$PATH' >> /root/.bashrc

WORKDIR /root/fr3_vla_ws
CMD ["bash"]

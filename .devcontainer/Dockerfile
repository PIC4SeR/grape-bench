# This Dockerfile builds the VS Code development container.
FROM osrf/ros:jazzy-desktop-full

# Keep a single Python version value used by both the container and GTSAM.
ARG PYTHON_VERSION=3.12

# Shell and Python packaging defaults used throughout the container.
ENV SHELL=/bin/bash
ENV PIP_BREAK_SYSTEM_PACKAGES=1
ENV PYTHON_VERSION=${PYTHON_VERSION}

# RUN instructions need bash (not the default dash) to source ROS's setup.bash.
SHELL ["/bin/bash", "-c"]

# Core development packages required for Python tooling and general work.
RUN apt-get update \
	&& apt-get install -y --no-install-recommends \
		build-essential \
		clang \
		git \
		graphviz \
		libceres-dev \
		libeigen3-dev \
		python3-dev \
		python3-pip \
		python3-venv \
		cmake \
		libboost-all-dev \
		tmux \
	&& rm -rf /var/lib/apt/lists/*



# Extra system packages can be added here when new native dependencies are needed.
# Example: numpy system dependencies, ROS tools, compilers, or libraries.
# RUN apt-get update \
# 	&& apt-get install -y --no-install-recommends \
# 		package-name \
# 		another-package \
# 	&& rm -rf /var/lib/apt/lists/*




# Extra Python packages can be added here for project-specific dependencies.
# Example: numpy, scipy, pandas, ultralytics, or other pip packages.
# RUN python3 -m pip install --no-cache-dir \
# 		numpy \
# 		matplotlib

# Source-based installs can be added here for dependencies that must be cloned

## GTSAM
# RUN git clone https://github.com/borglab/gtsam.git\
# 	&& cd gtsam \
# 	&& python3 -m pip install -r python/dev_requirements.txt \
# 	&& mkdir build \
# 	&& cd build \
# 	&& cmake .. \
# 		-DCMAKE_BUILD_TYPE=Release \
# 		-DGTSAM_USE_SYSTEM_EIGEN=ON \
# 		-DGTSAM_BUILD_UNSTABLE=ON \
# 		-DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF \
# 		-DGTSAM_BUILD_PYTHON=ON \
# 		-DGTSAM_PYTHON_VERSION=${PYTHON_VERSION} \
# 		-DPython_EXECUTABLE=/usr/bin/python3 \
# 	&& cmake --build . --parallel "$(nproc)" \
# 	&& cmake --install . \
# 	&& python3 -m pip install --no-cache-dir /gtsam/build/python


	
RUN python3 -m pip install --no-cache-dir --ignore-installed \
		gtbook \
		graphviz \
		pandas \
		plotly \
		pillow \
		nbformat \
		ipython

## OpenVINS (ROS2, ov_core + ov_init + ov_msckf + ov_eval)
# NOT built here. devcontainer.json bind-mounts the local project over
# /home/pt_loc at container start, which hides anything a `RUN` in this
# Dockerfile writes under /home/pt_loc/ros2_ws during `docker build`. It is
# instead built by scripts/build_openvins_ws.sh, wired up as
# devcontainer.json's postCreateCommand so it runs after the mount is live.
# Workspace path matches what scripts/setup_ros2_env.sh already sources.


USER root
CMD ["/bin/bash"]

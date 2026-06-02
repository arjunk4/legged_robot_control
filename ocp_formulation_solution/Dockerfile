# Use Ubuntu 22.04 as the base operating system image.
FROM ubuntu:22.04

# Prevent apt from asking interactive questions during package installation.
ENV DEBIAN_FRONTEND=noninteractive

# Install base Linux tools, Python tools, build tools, X11 GUI tools, MuJoCo/OpenGL runtime dependencies, and XML/model parsing dependencies.
RUN apt update && apt install -y \
    lsb-release \
    curl \
    gnupg \
    ca-certificates \
    git \
    nano \
    python3 \
    python3-dev \
    python3-pip \
    ipython3 \
    build-essential \
    cmake \
    pkg-config \
    x11-apps \
    libtinyxml2-dev \
    liburdfdom-dev \
    libglfw3 \
    libglfw3-dev \
    libglew-dev \
    libosmesa6-dev \
    libgl1-mesa-glx \
    libgl1-mesa-dev \
    libegl1 \
    libxrender1 \
    libxext6 \
    libx11-6 \
    libxi6 \
    libxinerama1 \
    libxcursor1 \
    libxrandr2 \
    libxxf86vm1 \
    && rm -rf /var/lib/apt/lists/*

# Create the directory where the robotpkg signing key will be stored.
RUN mkdir -p /etc/apt/keyrings && \
    curl http://robotpkg.openrobots.org/packages/debian/robotpkg.asc \
    | tee /etc/apt/keyrings/robotpkg.asc

# Add the robotpkg apt repository for Ubuntu 22.04 Jammy packages.
RUN echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/robotpkg.asc] http://robotpkg.openrobots.org/packages/debian/pub jammy robotpkg" \
    > /etc/apt/sources.list.d/robotpkg.list

# Install Pinocchio, Gepetto Viewer, and Gepetto Viewer CORBA Python 3.10 packages from robotpkg.
RUN apt update && apt install -y \
    robotpkg-py310-pinocchio \
    robotpkg-py310-qt5-gepetto-viewer \
    robotpkg-py310-qt5-gepetto-viewer-corba \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip so Python wheels install more reliably.
RUN python3 -m pip install --no-cache-dir --upgrade pip

# Install Python numerical, plotting, optimization, and MuJoCo packages.
RUN pip3 install --no-cache-dir \
    numpy \
    scipy \
    matplotlib \
    casadi \
    mujoco

# Add OpenRobots executable programs to the shell command path.
ENV PATH=/opt/openrobots/bin:$PATH

# Add OpenRobots pkg-config files so CMake/build tools can find installed robotics libraries.
ENV PKG_CONFIG_PATH=/opt/openrobots/lib/pkgconfig:$PKG_CONFIG_PATH

# Add OpenRobots shared libraries so runtime linking can find Pinocchio/Gepetto dependencies.
ENV LD_LIBRARY_PATH=/opt/openrobots/lib:$LD_LIBRARY_PATH

# Add OpenRobots CMake package paths so CMake can locate robotics packages.
ENV CMAKE_PREFIX_PATH=/opt/openrobots:$CMAKE_PREFIX_PATH

# Set MuJoCo to use GLFW by default so GUI viewer windows can open through X11/WSLg.
ENV MUJOCO_GL=glfw

# Set the default project working directory inside the container.
WORKDIR /workspace

# Add the workspace, traj_opt module folder, and OpenRobots Python 3.10 packages to Python's module search path.
ENV PYTHONPATH=/workspace:/workspace/traj_opt:/opt/openrobots/lib/python3.10/site-packages:$PYTHONPATH

# Start an interactive bash shell when the container runs.
CMD ["/bin/bash"]
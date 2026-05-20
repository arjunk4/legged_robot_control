FROM ubuntu:22.04 

ENV DEBIAN_FRONTEND=noninteractive 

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
    x11-apps \
    && rm -rf /var/lib/apt/lists/* 

RUN mkdir -p /etc/apt/keyrings && \
    curl http://robotpkg.openrobots.org/packages/debian/robotpkg.asc \
    | tee /etc/apt/keyrings/robotpkg.asc 

RUN echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/robotpkg.asc] http://robotpkg.openrobots.org/packages/debian/pub jammy robotpkg" \
    > /etc/apt/sources.list.d/robotpkg.list 

RUN apt update && apt install -y \
    robotpkg-py310-pinocchio \
    robotpkg-py310-qt5-gepetto-viewer \
    robotpkg-py310-qt5-gepetto-viewer-corba \
    && rm -rf /var/lib/apt/lists/* 

RUN pip3 install \
    numpy \
    scipy \
    matplotlib \
    casadi 

ENV PATH=/opt/openrobots/bin:$PATH 
ENV PKG_CONFIG_PATH=/opt/openrobots/lib/pkgconfig:$PKG_CONFIG_PATH 
ENV LD_LIBRARY_PATH=/opt/openrobots/lib:$LD_LIBRARY_PATH 
ENV CMAKE_PREFIX_PATH=/opt/openrobots:$CMAKE_PREFIX_PATH 

# 1. Set the working directory
WORKDIR /workspace 

# 2. Combine your /workspace directory with the openrobots python paths
ENV PYTHONPATH=/workspace:/opt/openrobots/lib/python3.10/site-packages:$PYTHONPATH 

CMD ["/bin/bash"]

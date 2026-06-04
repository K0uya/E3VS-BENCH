# Base image: NVIDIA PyTorch container (provides CUDA 12.8 toolchain + nvcc,
# which is needed to build the CUDA extensions of gsplat / flash-attn below).
FROM nvcr.io/nvidia/pytorch:25.02-py3

ENV DEBIAN_FRONTEND=noninteractive
ENV MUJOCO_GL="egl"
# CUDA arch for building CUDA extensions (gsplat, flash-attn). Match your GPU.
ENV TORCH_CUDA_ARCH_LIST="12.0"

# ---------------------------------------------------------------------------
# System dependencies
#   - build tools (gsplat / flash-attn compile CUDA extensions)
#   - OpenGL / EGL / OSMesa (offscreen rendering for open3d / pyrender)
#   - ffmpeg + libav* (torchcodec / imageio video IO)
# ---------------------------------------------------------------------------
RUN apt-get update && apt-get install -y \
    git git-lfs ffmpeg wget curl vim htop tmux screen \
    build-essential cmake pkg-config unzip \
    libsm6 libxext6 libjpeg-dev libpng-dev libopenexr-dev libtiff-dev \
    libavcodec-dev libavformat-dev libswscale-dev libv4l-dev \
    libxvidcore-dev libx264-dev \
    libavutil-dev libavdevice-dev libswresample-dev libpostproc-dev \
    libgl1 libglx0 libx11-6 libxrender1 libxi6 libxcursor1 libxrandr2 \
    libxinerama1 libxxf86vm1 libopengl0 libosmesa6 libegl1 libglu1-mesa \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# uv + the locked Python environment
# ---------------------------------------------------------------------------
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"

# Build the environment at /opt/venv (kept for backwards compatibility).
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:$PATH"
# Do not auto-sync on `uv run`: gsplat / flash-attn are installed outside the
# lockfile (below) and a plain `uv sync`/`uv run` would otherwise remove them.
ENV UV_NO_SYNC=1

WORKDIR /workspace/e3vs-bench

# Copy only the dependency manifests first for better layer caching.
COPY pyproject.toml uv.lock README.md ./

# Install everything pinned in uv.lock. --no-install-project: the source tree is
# bind-mounted at runtime (see RUN-DOCKER-CONTAINER.sh), so we install only deps.
# --inexact: keep packages that are not in the lock (none yet here, but future
# `uv sync` calls must not wipe the gsplat / flash-attn installed below).
RUN uv sync --frozen --no-install-project --inexact

# Two packages build a CUDA extension against the just-installed torch and so
# cannot be resolved in the lockfile; install them after sync (torch present).
# This is the only manual step that remains outside uv.lock.
RUN uv pip install setuptools wheel packaging psutil
RUN uv pip install gsplat==1.5.3
RUN uv pip install flash-attn==2.5.8 --no-build-isolation

WORKDIR /workspace

LABEL Author="Koya Sakamoto"
LABEL Version="2.0"
LABEL Description="Container for 3D visual search (uv-managed environment)"

CMD ["/bin/bash"]

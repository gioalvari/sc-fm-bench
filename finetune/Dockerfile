FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04
RUN apt-get update && apt-get install -y --no-install-recommends curl git && rm -rf /var/lib/apt/lists/*
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}" UV_NO_CONFIG=1 UV_NATIVE_TLS=1 UV_PYTHON=3.11
WORKDIR /workspace/finetune
COPY pyproject.toml uv.lock* ./
RUN uv sync --extra dev
COPY . .
ENTRYPOINT ["uv", "run", "scfm-finetune"]

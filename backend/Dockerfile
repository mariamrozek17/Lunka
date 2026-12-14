# FastAPI Inference & Grad-CAM++ Backend (CPU & NVIDIA CUDA compatible)
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NO_ALBUMENTATIONS_UPDATE=1

# Copy uv workspace metadata and installable local packages first for layer caching.
# Model weights in ml/artifacts/ are intentionally NOT baked in; mount them read-only at runtime.
COPY pyproject.toml uv.lock ./
COPY ml/pyproject.toml ml/__init__.py ./ml/
COPY ml/src ./ml/src
COPY backend/pyproject.toml backend/__init__.py ./backend/
COPY backend/app ./backend/app

RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=45s --retries=3 \
    CMD curl -fsS http://localhost:8000/api/v1/health || exit 1

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]

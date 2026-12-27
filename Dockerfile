ARG PACKAGE_SOURCE=online
FROM python:3.11-slim-bookworm AS online
WORKDIR /build
RUN --mount=type=cache,target=/root/.cache/pip pip install uv==0.14.0
COPY pyproject.toml uv.lock deploy/cpu_requirements.py ./
RUN --mount=type=cache,target=/root/.cache/uv python cpu_requirements.py

# The optional WSL build supplies the same dependency tree as a named context.
FROM ${PACKAGE_SOURCE} AS deps
FROM python:3.11-slim-bookworm
ENV PYTHONPATH=/packages PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 GRADIO_ANALYTICS_ENABLED=False HOME=/tmp
WORKDIR /srv
COPY --from=deps /packages /packages
RUN python -c "import torch, gradio, pymilvus, transformers; assert torch.__version__ == '2.8.0+cpu'"
COPY app/ app/
COPY ui/ ui/
COPY configs/transfer_colleges.json configs/
USER 1000:1000
CMD ["python", "-m", "uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]

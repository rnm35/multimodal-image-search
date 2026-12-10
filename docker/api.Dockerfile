# API image for AWS Lambda (container image) and for local runs.
# The AWS Lambda Web Adapter forwards Lambda invocations to the ASGI server as plain
# HTTP, so the same image runs on Lambda, in `docker run`, or on any container host.
#
# Build context is the repository root:  docker build -f docker/api.Dockerfile .
# The corpus is not in the image: mount it at /app/data, or add it as a layer
# (scripts/corpus_layer.py + `crane append`) before deploying.

FROM public.ecr.aws/docker/library/python:3.12-slim-bookworm AS base
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./

# Export the model to ONNX. This stage needs PyTorch; the final image does not.
FROM base AS models
RUN uv sync --frozen --no-default-groups --group models --no-install-project
COPY src ./src
COPY apps ./apps
RUN uv sync --frozen --no-default-groups --group models --no-editable \
    && /app/.venv/bin/imgsearch export-onnx --models-dir /opt/models

FROM base AS build
RUN uv sync --frozen --no-default-groups --no-install-project
COPY src ./src
COPY apps ./apps
RUN uv sync --frozen --no-default-groups --no-editable

FROM public.ecr.aws/docker/library/python:3.12-slim-bookworm
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:0.9.1 /lambda-adapter /opt/extensions/lambda-adapter
RUN useradd --system --uid 10001 app
COPY --from=build /app/.venv /app/.venv
# The ONNX exporter writes some files as 0600; Lambda runs as an arbitrary user.
COPY --from=models --chmod=a+rX /opt/models/siglip2-vit-b-16-vocab8 /opt/models/siglip2-vit-b-16-vocab8
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 IMGSEARCH_MODELS_DIR=/opt/models \
    IMGSEARCH_DATA_DIR=/app/data \
    # Lambda caps request bodies at 6 MB; leave room for multipart overhead.
    IMGSEARCH_MAX_UPLOAD_BYTES=5000000 \
    PORT=8080 AWS_LWA_READINESS_CHECK_PATH=/healthz \
    # Loading can outlast Lambda's 10 s init phase; without this it restarts from scratch.
    AWS_LWA_ASYNC_INIT=true
USER app
WORKDIR /app
EXPOSE 8080
CMD ["uvicorn", "apps.api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]

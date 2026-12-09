# API image for AWS Lambda (container image) and for local runs.
# The AWS Lambda Web Adapter forwards Lambda invocations to the ASGI server as plain
# HTTP, so the same image runs on Lambda, in `docker run`, or on any container host.
#
# Build context is the repository root, with the corpus already in ./data
# (CI syncs it from S3 first):  docker build -f docker/api.Dockerfile .

FROM public.ecr.aws/docker/library/python:3.12-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY apps ./apps
RUN uv sync --frozen --no-dev --no-editable

# Bake the model weights into the image: Lambda has no writable disk outside /tmp and
# downloading ~450 MB on every cold start would dominate start-up time.
ENV TORCH_HOME=/opt/models/torch HF_HOME=/opt/models/hf
RUN /app/.venv/bin/python -c "from imgsearch.encoders.resnet import ResNet50Encoder; \
from imgsearch.encoders.clip import ClipEncoder; ResNet50Encoder(); ClipEncoder()"

FROM public.ecr.aws/docker/library/python:3.12-slim-bookworm
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:0.9.1 /lambda-adapter /opt/extensions/lambda-adapter
RUN useradd --system --uid 10001 app
COPY --from=build /app/.venv /app/.venv
COPY --from=build /opt/models /opt/models
COPY data /app/data
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    TORCH_HOME=/opt/models/torch HF_HOME=/opt/models/hf HF_HUB_OFFLINE=1 \
    IMGSEARCH_DATA_DIR=/app/data \
    # Lambda caps request bodies at 6 MB; leave room for multipart overhead.
    IMGSEARCH_MAX_UPLOAD_BYTES=5000000 \
    PORT=8080 AWS_LWA_READINESS_CHECK_PATH=/healthz
USER app
WORKDIR /app
EXPOSE 8080
CMD ["uvicorn", "apps.api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]

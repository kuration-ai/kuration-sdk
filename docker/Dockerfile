# Build from the repository root:  docker build -t kuration -f docker/Dockerfile .
FROM python:3.13-slim AS wheel
COPY pyproject.toml README.md LICENSE MANIFEST.in /sdk/
COPY src /sdk/src
RUN pip wheel --no-cache-dir --no-deps --wheel-dir /wheels /sdk

FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY --from=wheel /wheels /wheels
RUN pip install --no-cache-dir "$(ls /wheels/*.whl)[parquet,video]" "pillow>=13.0"
WORKDIR /app
COPY examples/quickstart.py docker/app/ ./
# The server drops from root to whoever owns /data; without a mount that is user 1000.
RUN python demo.py /demo && mkdir /data && chown 1000:1000 /data
EXPOSE 7333
CMD ["python", "server.py"]

# Compass: one image per device. `docker build --target cpu .` (default) or `--target cuda`. llama.cpp's own server images give llama-server and its libraries; Compass adds its Go gateway, a small
# Python worker for the ONNX model (SigLIP2), the voice program (Pocket TTS) and the audio encoders.
#
# Reproducible inputs: base images by digest (the tag is for people), Go at an exact version, the worker's Python
# packages from hashed locks (worker/requirements-*.lock, made from worker/requirements.txt by scripts/lock-worker.sh), the
# audio encoders at exact versions. python3-venv and ca-certificates follow the base's security updates.
ARG LLAMA_BUILD=b13235
ARG LLAMA_CPU_DIGEST=sha256:5fc51507788384a3ff965ce5a9e970a26e6d2d8a869c10447834c320018f5f2a
ARG LLAMA_CUDA_DIGEST=sha256:e36af9f4b2da432c19593c89b6f2dae927e031752a4adb4febc401a0631e0390

FROM golang:1.27.5@sha256:69a66737734b5ce5a8fd0d5f4a6f2cfa052d4c5771d9617947b0603680551deb AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=0 go build -trimpath -ldflags "-s -w -X main.version=$(cat VERSION)" -o /out/compass ./cmd/compass

# Pocket TTS, the voice: Kyutai's own standalone program, which needs no Python. It needs a processor with AVX2.
FROM scratch AS voice
ADD --checksum=sha256:9abff0aa138a804e44052952d8c3bdaae247fb267ca8f4b83fe178897d1a0559 \
    https://github.com/kyutai-labs/pocket-tts/releases/download/v4.0.1/pocket-tts-3.3.0-x86_64-unknown-linux-gnu.tar.gz /pocket-tts.tar.gz

# Ubuntu 26.04, Python 3.14.
FROM ghcr.io/ggml-org/llama.cpp:server-${LLAMA_BUILD}@${LLAMA_CPU_DIGEST} AS cpu-base
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv ca-certificates \
    opus-tools=0.2-1build5 lame=3.101~svn6525+dfsg-2ubuntu0.1 \
 && rm -rf /var/lib/apt/lists/*
COPY worker/requirements-cpu.lock /opt/compass/worker/requirements.lock
# --no-deps: the lock lists every package.
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir --require-hashes --no-deps \
    -r /opt/compass/worker/requirements.lock \
 && find /opt/venv -name '__pycache__' -prune -exec rm -rf {} +

FROM cpu-base AS cpu
ARG VERSION=dev
ARG REVISION=unknown
ARG CREATED=unknown
LABEL org.opencontainers.image.title="Compass" \
      org.opencontainers.image.description="The suite's local AI companion service (text tasks, embeddings, faces, voice)." \
      org.opencontainers.image.source="https://github.com/jessevl/compass" \
      org.opencontainers.image.url="https://github.com/jessevl/compass" \
      org.opencontainers.image.licenses="AGPL-3.0-only AND MIT AND Apache-2.0" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}" \
      org.opencontainers.image.created="${CREATED}"
# Runs as compass (10001:10001); /data belongs to it (see docs/running.md for volumes whose files belong to root).
RUN groupadd --system --gid 10001 compass \
 && useradd --system --uid 10001 --gid 10001 --home-dir /home/compass --create-home --shell /usr/sbin/nologin compass \
 && mkdir -p /data && chown compass:compass /data
COPY LICENSE THIRD_PARTY_NOTICES.md /usr/share/doc/compass/
COPY worker/compass_worker.py /opt/compass/worker/
COPY --from=build /out/compass /usr/local/bin/compass
RUN --mount=from=voice,target=/voice mkdir -p /usr/share/doc/pocket-tts \
 && tar -xzf /voice/pocket-tts.tar.gz -C /usr/local/bin --strip-components=1 --no-same-owner --wildcards '*/pocket-tts' \
 && tar -xzf /voice/pocket-tts.tar.gz -C /usr/share/doc/pocket-tts --strip-components=1 --no-same-owner --wildcards '*/LICENSE'
ENV COMPASS_LLAMA_SERVER=/app/llama-server COMPASS_PYTHON=/opt/venv/bin/python \
    COMPASS_WORKER=/opt/compass/worker/compass_worker.py COMPASS_DATA=/data COMPASS_DEVICE=cpu
USER 10001:10001
VOLUME /data
EXPOSE 8040
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD ["compass", "health"]
ENTRYPOINT ["compass"]
CMD ["serve"]

# CUDA: the same layout on llama.cpp's CUDA 12 server image (Ubuntu 24.04, Python
# 3.12), with onnxruntime-gpu and the CUDA/cuDNN wheels it loads (the worker calls onnxruntime.preload_dlls()). The
# lock has onnxruntime-gpu in place of onnxruntime. Run with `--gpus all`. Faces stay on the CPU (the pure-Go
# engine, about 0.3 s a photo).
FROM ghcr.io/ggml-org/llama.cpp:server-cuda12-${LLAMA_BUILD}@${LLAMA_CUDA_DIGEST} AS cuda
ARG VERSION=dev
ARG REVISION=unknown
ARG CREATED=unknown
LABEL org.opencontainers.image.title="Compass (CUDA)" \
      org.opencontainers.image.description="The suite's local AI companion service (text tasks, embeddings, faces, voice), NVIDIA GPU build." \
      org.opencontainers.image.source="https://github.com/jessevl/compass" \
      org.opencontainers.image.url="https://github.com/jessevl/compass" \
      org.opencontainers.image.licenses="AGPL-3.0-only AND MIT AND Apache-2.0" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}" \
      org.opencontainers.image.created="${CREATED}"
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv ca-certificates \
    opus-tools=0.2-1build3 lame=3.100-6build1 \
 && rm -rf /var/lib/apt/lists/*
COPY worker/requirements-cuda.lock /opt/compass/worker/requirements.lock
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir --require-hashes --no-deps \
    -r /opt/compass/worker/requirements.lock \
 && find /opt/venv -name '__pycache__' -prune -exec rm -rf {} +
RUN groupadd --system --gid 10001 compass \
 && useradd --system --uid 10001 --gid 10001 --home-dir /home/compass --create-home --shell /usr/sbin/nologin compass \
 && mkdir -p /data && chown compass:compass /data
COPY LICENSE THIRD_PARTY_NOTICES.md /usr/share/doc/compass/
COPY worker/compass_worker.py /opt/compass/worker/
COPY --from=build /out/compass /usr/local/bin/compass
RUN --mount=from=voice,target=/voice mkdir -p /usr/share/doc/pocket-tts \
 && tar -xzf /voice/pocket-tts.tar.gz -C /usr/local/bin --strip-components=1 --no-same-owner --wildcards '*/pocket-tts' \
 && tar -xzf /voice/pocket-tts.tar.gz -C /usr/share/doc/pocket-tts --strip-components=1 --no-same-owner --wildcards '*/LICENSE'
ENV COMPASS_LLAMA_SERVER=/app/llama-server COMPASS_PYTHON=/opt/venv/bin/python \
    COMPASS_WORKER=/opt/compass/worker/compass_worker.py COMPASS_DATA=/data COMPASS_DEVICE=auto
USER 10001:10001
VOLUME /data
EXPOSE 8040
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD ["compass", "health"]
ENTRYPOINT ["compass"]
CMD ["serve"]

FROM cpu

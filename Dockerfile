# Compass: one image per device. `docker build --target cpu .` (default) or `--target cuda`. Both are plain Ubuntu with
# only llama.cpp's own files from its server image (that image carries every CUDA library, ffmpeg and graphics drivers,
# none of which Compass uses), plus Compass's Go gateway, a small Python worker for the ONNX model (SigLIP2), the voice
# program (Pocket TTS) and the audio encoders.
#
# Reproducible inputs: base images by digest (the tag is for people), Go at an exact version, the worker's Python
# packages from hashed locks (worker/requirements-*.lock, made from worker/requirements.txt by scripts/lock-worker.sh), the
# audio encoders at exact versions. The other Ubuntu packages follow its security updates.
ARG LLAMA_BUILD=b13235
ARG LLAMA_CPU_DIGEST=sha256:5fc51507788384a3ff965ce5a9e970a26e6d2d8a869c10447834c320018f5f2a
ARG LLAMA_CUDA_DIGEST=sha256:161f5b266bc4968d4d538e06c9944330cc2b9e11a6cea67b45516ab4df27fb1f
# The Ubuntu each llama.cpp image is built on: its programs need that C library.
ARG UBUNTU_CPU_DIGEST=sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd
ARG UBUNTU_CUDA_DIGEST=sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18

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

FROM ghcr.io/ggml-org/llama.cpp:server-${LLAMA_BUILD}@${LLAMA_CPU_DIGEST} AS llama-cpu
FROM ghcr.io/ggml-org/llama.cpp:server-cuda13-${LLAMA_BUILD}@${LLAMA_CUDA_DIGEST} AS llama-cuda

# Python 3.14.
FROM ubuntu:26.04@${UBUNTU_CPU_DIGEST} AS cpu-base
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv ca-certificates libgomp1 libssl3t64 \
    opus-tools=0.2-1build5 lame=3.101~svn6525+dfsg-2ubuntu0.1 \
 && rm -rf /var/lib/apt/lists/*
COPY worker/requirements-cpu.lock /opt/compass/worker/requirements.lock
# --no-deps: the lock lists every package.
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir --require-hashes --no-deps \
    -r /opt/compass/worker/requirements.lock \
 && find /opt/venv -name '__pycache__' -prune -exec rm -rf {} +
COPY --from=llama-cpu /app /app
RUN echo /app > /etc/ld.so.conf.d/llama.conf && ldconfig && /app/llama-server --version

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

# CUDA: the same layout, Python 3.12, with onnxruntime-gpu and the CUDA 13 and cuDNN wheels it loads (the worker calls
# onnxruntime.preload_dlls()). llama.cpp's CUDA 13 build uses the same wheels, so there is one set of them. The lock has
# onnxruntime-gpu in place of onnxruntime. Run with `--gpus all`. Faces and voices stay on the processor.
FROM ubuntu:24.04@${UBUNTU_CUDA_DIGEST} AS cuda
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
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv ca-certificates libgomp1 libssl3t64 \
    opus-tools=0.2-1build3 lame=3.100-6build1 \
 && rm -rf /var/lib/apt/lists/*
COPY worker/requirements-cuda.lock /opt/compass/worker/requirements.lock
RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir --require-hashes --no-deps \
    -r /opt/compass/worker/requirements.lock \
 && find /opt/venv -name '__pycache__' -prune -exec rm -rf {} + \
 && rm -f /opt/venv/lib/python3.12/site-packages/nvidia/cu13/lib/*.a /opt/venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcufft*
# llama.cpp links to NCCL, NVIDIA's library for several cards, which has no wheel here.
COPY --from=llama-cuda /usr/lib/x86_64-linux-gnu/libnccl.so.2 /usr/local/lib/
COPY --from=llama-cuda /usr/share/doc/libnccl2/copyright /usr/share/doc/libnccl2/
COPY --from=llama-cuda /app /app
RUN printf '/app\n/opt/venv/lib/python3.12/site-packages/nvidia/cu13/lib\n' > /etc/ld.so.conf.d/llama.conf && ldconfig \
 && /app/llama-server --version \
 && ! ldd /app/libggml-cuda.so | grep 'not found' | grep -v libcuda.so.1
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
    COMPASS_WORKER=/opt/compass/worker/compass_worker.py COMPASS_DATA=/data COMPASS_DEVICE=auto \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
USER 10001:10001
VOLUME /data
EXPOSE 8040
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD ["compass", "health"]
ENTRYPOINT ["compass"]
CMD ["serve"]

FROM cpu

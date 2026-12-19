#!/bin/sh
# Writes worker/requirements-cpu.lock and worker/requirements-cuda.lock: every Python package the worker needs, at an
# exact version with its SHA-256, resolved inside throwaway containers of the two base images (their Python versions
# differ: 3.14 in the cpu image, 3.12 in the cuda one). The Dockerfile installs them with --require-hashes --no-deps.
# Usage: scripts/lock-worker.sh [cpu] [cuda] (both by default).
set -e
cd "$(dirname "$0")/.."
ORT_VERSION=1.32.0
KOKORO_VERSION=0.6.1
digest() { sed -n "s/^ARG $1=//p" Dockerfile; }
inner='
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null && apt-get install -y -qq --no-install-recommends python3-venv >/dev/null
python3 -m venv /v
mkdir -p /w
if [ "$TARGET" = cuda ]; then ORT="onnxruntime-gpu[cuda,cudnn]==$ORT_VERSION"; else ORT="onnxruntime==$ORT_VERSION"; fi
/v/bin/pip download -q -d /w --only-binary=:all: "$ORT" -r /in/worker/requirements.txt
/v/bin/pip download -q -d /w --only-binary=:all: --ignore-requires-python "kokoro-onnx==$KOKORO_VERSION"
# kokoro-onnx asks for onnxruntime (cpu); the cuda image has onnxruntime-gpu in its place.
if [ "$TARGET" = cuda ]; then rm -f /w/onnxruntime-[0-9]*.whl; fi
cd /w
for f in *; do
  name=$(echo "$f" | sed -E "s/^([A-Za-z0-9_.]+)-([0-9][^-]*)-.*/\1==\2/" | tr "A-Z_" "a-z-")
  echo "$name --hash=sha256:$(sha256sum "$f" | cut -d" " -f1)"
done | sort > /out/requirements-$TARGET.lock
'
for target in ${*:-cpu cuda}; do
	if [ $target = cpu ]; then image=ghcr.io/ggml-org/llama.cpp@$(digest LLAMA_CPU_DIGEST)
	else image=ghcr.io/ggml-org/llama.cpp@$(digest LLAMA_CUDA_DIGEST); fi
	docker run --rm -e TARGET=$target -e ORT_VERSION=$ORT_VERSION -e KOKORO_VERSION=$KOKORO_VERSION \
		-v "$PWD:/in:ro" -v "$PWD/worker:/out" --entrypoint sh "$image" -c "$inner"
	echo "wrote worker/requirements-$target.lock"
done

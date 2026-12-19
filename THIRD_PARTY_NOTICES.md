# Third-party notices

Compass's own code is licensed under the GNU Affero General Public License v3.0 (see `LICENSE`). The image
`ghcr.io/jessevl/compass` also carries, or downloads on first start, the third-party software and models below, each
under its own licence. The image keeps this file and `LICENSE` in `/usr/share/doc/compass/`; the licence texts of the
Python packages are in their `*.dist-info` folders under `/opt/venv/lib/python3.*/site-packages/`, those of the Ubuntu
packages in `/usr/share/doc/<package>/copyright`.

## Models (downloaded on first start, pinned by URL and SHA-256 in `internal/models/models.go`)

| Model | Files | Licence | Source |
|---|---|---|---|
| Qwen3.5-4B (GGUF, IQ4_XS default or Q4_K_M) | `Qwen3.5-4B-*.gguf` | Apache-2.0 | Qwen (Alibaba); GGUF by Unsloth, huggingface.co/unsloth/Qwen3.5-4B-GGUF |
| Qwen3.5-4B vision projector, F16 | `Qwen3.5-4B-mmproj-F16.gguf` | Apache-2.0 | same |
| multilingual-e5-small, Q8_0 GGUF | `multilingual-e5-small-q8_0.gguf` | MIT | intfloat/multilingual-e5-small; GGUF from huggingface.co/TwinSunsLLC/multilingual-e5-small-gguf |
| SigLIP2 base patch16-224 (vision fp32, text fp16, tokenizer) | `siglip2-*` | Apache-2.0 | Google; ONNX from huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX |
| Kokoro-82M v1.0 and its voices | `kokoro-v1.0.onnx`, `kokoro-voices-v1.0.bin` | Apache-2.0 | hexgrad/Kokoro-82M; ONNX from github.com/thewh1teagle/kokoro-onnx (model-files-v1.1) |
| YuNet 2023mar (face detection) | `face_detection_yunet_2023mar.onnx` | MIT | OpenCV Zoo, github.com/opencv/opencv_zoo |
| SFace 2021dec (face recognition) | `face_recognition_sface_2021dec.onnx` | Apache-2.0 | OpenCV Zoo, github.com/opencv/opencv_zoo |

## Programs and libraries in the image

| Component | Version | Licence | Source |
|---|---|---|---|
| llama.cpp (`llama-server`) and ggml, from the base image | b13235 | MIT | github.com/ggml-org/llama.cpp |
| Ubuntu base (26.04 in the cpu image, 24.04 in the cuda image) | | various, per package | ubuntu.com; `/usr/share/doc/*/copyright` |
| NVIDIA CUDA runtime libraries (cuda image only, from the base image and the `nvidia-*` wheels) | 12 / 13 | NVIDIA CUDA EULA, cuDNN SLA (redistributable parts) | developer.nvidia.com |
| opus-tools (`opusenc`) | Ubuntu package | BSD-2-Clause | opus-codec.org |
| LAME (`lame`) | Ubuntu package | LGPL-2.0-or-later | lame.sourceforge.io |
| Python 3 (`python3-venv`) | Ubuntu package | PSF-2.0 | python.org |
| **eSpeak NG** (`libespeak-ng.so` and `espeak-ng-data`, bundled in the `espeakng-loader` wheel) | 1.52.0 | **GPL-3.0-or-later** | github.com/espeak-ng/espeak-ng |
| **phonemizer** | 3.6.0 | **GPL-3.0-or-later** | github.com/bootphon/phonemizer |
| espeakng-loader | 0.2.4 | MIT (the loader; the eSpeak NG it bundles is GPL-3.0-or-later) | github.com/thewh1teagle/espeakng-loader |
| kokoro-onnx | 0.6.1 | MIT | github.com/thewh1teagle/kokoro-onnx |
| onnxruntime (cpu) / onnxruntime-gpu (cuda) | 1.32.0 | MIT | github.com/microsoft/onnxruntime |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | numpy.org |
| pillow | 13.0.0 | MIT-CMU | python-pillow.org |
| tokenizers | 0.23.3 | Apache-2.0 | github.com/huggingface/tokenizers |
| huggingface-hub, hf-xet | 2.7.0, 1.8.2 | Apache-2.0 | github.com/huggingface |
| protobuf | 7.37.0 | BSD-3-Clause | github.com/protocolbuffers/protobuf |
| flatbuffers | 26.12.11 | Apache-2.0 | github.com/google/flatbuffers |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause | github.com/pypa/packaging |
| anyio, attrs, dlinfo, filelock, h11, PyYAML, truststore | see `worker/requirements-*.lock` | MIT | PyPI |
| click, cloudpickle, fsspec, httpcore2, httpx2, idna, joblib | see `worker/requirements-*.lock` | BSD-3-Clause | PyPI |
| tqdm | 4.70.1 | MPL-2.0 AND MIT | github.com/tqdm/tqdm |
| typing-extensions | 4.16.0 | PSF-2.0 | github.com/python/typing_extensions |

Exact versions and SHA-256 digests of every Python package: `worker/requirements-cpu.lock`,
`worker/requirements-cuda.lock`.

### Go modules compiled into `compass`

| Module | Licence |
|---|---|
| Go standard library | BSD-3-Clause |
| golang.org/x/image, golang.org/x/sys | BSD-3-Clause |
| modernc.org/sqlite, modernc.org/libc, modernc.org/mathutil, modernc.org/memory (SQLite, transpiled; SQLite itself is public domain) | BSD-3-Clause |
| github.com/google/uuid, github.com/remyoudompheng/bigfft | BSD-3-Clause |
| github.com/dustin/go-humanize | MIT |
| Drift's face engine (`internal/faces`), copied from github.com/jessevl/drift | AGPL-3.0 (same author) |

## GPL-3.0 components: source

eSpeak NG and phonemizer are licensed under the GNU General Public License, version 3 or later. They run inside the
Python worker process, which turns English text into phonemes for the Kokoro voice. Their licence text is in
`/opt/venv/lib/python3.*/site-packages/phonemizer-3.6.0.dist-info/` and at https://www.gnu.org/licenses/gpl-3.0.html.

- phonemizer is pure Python: its complete source is the installed package itself, in
  `/opt/venv/lib/python3.*/site-packages/phonemizer/`, and at https://github.com/bootphon/phonemizer (tag v3.6.0).
- eSpeak NG 1.52.0 is a compiled library: its source is at https://github.com/espeak-ng/espeak-ng (tag 1.52.0), and
  the build that `espeakng-loader` 0.2.4 ships is made from it at https://github.com/thewh1teagle/espeakng-loader.

**Written offer.** For at least three years after the last time a given version of the Compass image is published,
the Compass project will give anyone who receives that image, on request, the complete corresponding source code of
the GPL-3.0 components it contains (eSpeak NG and phonemizer, in the versions above, with their build scripts), on a
medium customarily used for software interchange or as a download, for no more than the cost of providing it. Ask by
opening an issue at https://github.com/jessevl/compass.

"""Compass ONNX worker: SigLIP2 image-space embeddings and Kokoro speech, on one onnxruntime.

Started and supervised by `compass serve`; listens on 127.0.0.1 only. Never logs input text.

  GET  /health                    200 when the models are loaded
  POST /embed/image {"images": [base64, ...]}     -> {"vectors": [[...]]}   (L2-normalised)
  POST /embed/text  {"texts": ["...", ...]}       -> {"vectors": [[...]]}   (SigLIP2 text tower, image space)
  POST /tts {"text", "voice", "speed"}            -> s16le mono PCM at 24 kHz, header X-Sample-Rate
"""
import argparse, base64, io, json, logging, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import onnxruntime as ort
from PIL import Image

log = logging.getLogger("worker")


def providers(device):
    if device == "cuda" and hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()  # the CUDA and cuDNN libraries from the nvidia-* wheels
        except Exception as e:  # noqa: BLE001
            log.warning("preload_dlls: %s", e)
    if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
        # Grow graphics memory by what is asked for, not by doubling: the text model shares the card.
        return [("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}), "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class CudaSession(ort.InferenceSession):
    """Gives the graphics memory of a run back when it ends. onnxruntime keeps it otherwise, and on a 6 GB card one
    long text read aloud then leaves too little for pictures and for the text model."""

    def run(self, output_names, input_feed, run_options=None):
        o = run_options or ort.RunOptions()
        o.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
        return super().run(output_names, input_feed, o)


def session(path, threads, device):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    # Sleep rather than spin between ops: spinning threads steal cores from the text model on a shared CPU.
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Keep memory flat between calls: no arena growth that is never returned.
    so.enable_cpu_mem_arena = False
    p = providers(device)
    cls = CudaSession if len(p) > 1 else ort.InferenceSession
    return cls(path, so, providers=p)


class Siglip:
    """The image tower stays loaded; the text tower (fp16, about 1 GB in memory) loads on the first text query and
    is dropped after TEXT_IDLE seconds without one, since searches come in bursts. It always runs on the CPU: a query
    takes about 0.1 s there, and a small card has no gigabyte to spare beside the text model."""
    SIZE = 224
    MAXLEN = 64
    TEXT_IDLE = 300

    def __init__(self, vision, text, tokenizer, threads, device):
        self.vision = session(vision, threads, device)
        self.vin = self.vision.get_inputs()[0].name
        self.vout = self._out(self.vision)
        self.text_path, self.tok_path, self.threads = text, tokenizer, threads
        self.text = None
        self.text_used = 0.0
        self.text_lock = threading.Lock()
        threading.Thread(target=self._reaper, daemon=True).start()

    def _load_text(self):
        from tokenizers import Tokenizer
        t0 = time.time()
        self.tok = Tokenizer.from_file(self.tok_path)
        self.pad = self.tok.token_to_id("<pad>")
        self.eos = self.tok.token_to_id("<eos>")
        self.text = session(self.text_path, self.threads, "cpu")
        self.tin = self.text.get_inputs()[0].name
        self.tout = self._out(self.text)
        log.info("siglip text tower loaded in %.1f s", time.time() - t0)

    def _reaper(self):
        while True:
            time.sleep(30)
            with self.text_lock:
                if self.text is not None and time.time() - self.text_used > self.TEXT_IDLE:
                    self.text = self.tok = None
                    trim()
                    log.info("siglip text tower unloaded (idle)")

    @staticmethod
    def _out(s):
        names = [o.name for o in s.get_outputs()]
        for want in ("pooler_output", "image_embeds", "text_embeds"):
            if want in names:
                return want
        return names[-1]

    def images(self, blobs):
        arr = []
        for b in blobs:
            im = Image.open(io.BytesIO(b))
            im.draft("RGB", (self.SIZE * 2, self.SIZE * 2))  # fast JPEG downscale on decode
            im = im.convert("RGB").resize((self.SIZE, self.SIZE), Image.Resampling.BILINEAR)
            x = np.asarray(im, dtype=np.float32) / 255.0
            arr.append(((x - 0.5) / 0.5).transpose(2, 0, 1))
        out = self.vision.run([self.vout], {self.vin: np.stack(arr)})[0]
        return norm(out)

    def texts(self, texts):
        with self.text_lock:
            if self.text is None:
                self._load_text()
            self.text_used = time.time()
            return self._texts(texts)

    def _texts(self, texts):
        ids = np.full((len(texts), self.MAXLEN), self.pad, dtype=np.int64)
        for i, t in enumerate(texts):
            # SigLIP2 was trained on lower-cased text: Gemma tokens, an <eos>, padded to 64.
            e = self.tok.encode(t.lower(), add_special_tokens=False).ids[: self.MAXLEN - 1] + [self.eos]
            ids[i, : len(e)] = e
        out = self.text.run([self.tout], {self.tin: ids})[0]
        return norm(out)


def trim():
    """Hands freed memory back to the system (glibc keeps it otherwise)."""
    import ctypes, gc
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def norm(v):
    v = v.astype(np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


class Voice:
    RATE = 24000

    def __init__(self, model, voices, threads, device):
        from kokoro_onnx import Kokoro
        self.k = Kokoro.from_session(session(model, threads, device), voices)
        self.lock = threading.Lock()

    def say(self, text, voice, speed):
        lang = "en-gb" if voice[:1] == "b" else "en-us"
        with self.lock:
            samples, rate = self.k.create(text, voice=voice, speed=speed, lang=lang)
        pcm = np.clip(np.asarray(samples, dtype=np.float32), -1, 1)
        return (pcm * 32767).astype("<i2").tobytes(), rate


STATE = {}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def reply(self, code, body, ctype="application/json", headers=None):
        if not isinstance(body, (bytes, bytearray)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            ok = "siglip" in STATE and "voice" in STATE
            return self.reply(200 if ok else 503, {"image": "siglip" in STATE, "voice": "voice" in STATE})
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
            t0 = time.time()
            if self.path == "/embed/image":
                v = STATE["siglip"].images([base64.b64decode(x) for x in req["images"]])
                log.info("embed image n=%d %.0f ms", len(v), (time.time() - t0) * 1000)
                return self.reply(200, {"vectors": v.tolist()})
            if self.path == "/embed/text":
                v = STATE["siglip"].texts(req["texts"])
                log.info("embed text n=%d %.0f ms", len(v), (time.time() - t0) * 1000)
                return self.reply(200, {"vectors": v.tolist()})
            if self.path == "/tts":
                pcm, rate = STATE["voice"].say(req["text"], req.get("voice", "af_heart"), float(req.get("speed", 1.0)))
                log.info("tts chars=%d samples=%d %.0f ms", len(req["text"]), len(pcm) // 2, (time.time() - t0) * 1000)
                return self.reply(200, pcm, "application/octet-stream", {"X-Sample-Rate": str(rate)})
            self.reply(404, {"error": "not found"})
        except Exception as e:  # noqa: BLE001 — answer the gateway instead of dropping the connection
            log.warning("%s failed: %s", self.path, type(e).__name__)
            self.reply(500, {"error": f"{type(e).__name__}: {e}"[:300]})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8043)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--siglip-vision")
    p.add_argument("--siglip-text")
    p.add_argument("--siglip-tokenizer")
    p.add_argument("--kokoro-model")
    p.add_argument("--kokoro-voices")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    t0 = time.time()
    STATE["siglip"] = Siglip(a.siglip_vision, a.siglip_text, a.siglip_tokenizer, a.threads, a.device)
    log.info("siglip loaded in %.1f s", time.time() - t0)
    t0 = time.time()
    STATE["voice"] = Voice(a.kokoro_model, a.kokoro_voices, a.threads, a.device)
    log.info("kokoro loaded in %.1f s", time.time() - t0)
    threading.Event().wait()


if __name__ == "__main__":
    main()

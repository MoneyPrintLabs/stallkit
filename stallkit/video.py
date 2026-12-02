"""Listing videos: a short room-tour clip made from a listing's own mockup photos.

Each photo gets a depth map from Depth Anything V2 Small (Apache-2.0; the q4f16 ONNX
export that antfu/img-auto-parallax bundles, downloaded once and checked by SHA-256).
The clip then plays each photo as a slow dolly-in with depth parallax: near furniture
grows and drifts faster than the wall behind it, as it would for a real camera moving
into the room. Shots are joined by crossfades and the clip fades in and out.

Nothing is invented: every frame is a remap of the seller's own photo. Etsy takes one
5-15 second video per listing; three shots of 4.2 s make an 11 s clip.

Needs the optional extra: ``pip install "stallkit[video]"`` (onnxruntime, numpy,
opencv-python-headless, imageio-ffmpeg).
"""
from __future__ import annotations

import hashlib
import subprocess
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .errors import ValidationError

MODEL_URL = (
    "https://raw.githubusercontent.com/antfu/img-auto-parallax/main/"
    "packages/img-auto-parallax/models/depth-anything-v2-small-q4f16.onnx"
)
MODEL_SHA256 = "eca72971aea64216d767c70c534160de53b5435b588d362bac6dbd5a73f9bf1e"
MODEL_NAME = "depth-anything-v2-small-q4f16.onnx"
DEPTH_SIZE = 518                      # the model's input side
FPS = 30
XFADE = 0.7                           # seconds of crossfade between shots
ETSY_MIN_S, ETSY_MAX_S = 5.0, 15.0


def _deps() -> tuple[Any, Any]:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:  # pragma: no cover - depends on the extra being installed
        raise ValidationError('Listing videos need the video extra: pip install "stallkit[video]"') from exc
    return np, cv2


def model_path(cache_dir: Path | None = None) -> Path:
    """The depth model on disk, downloaded and hash-checked on first use."""
    cache = cache_dir or Path.home() / ".stallkit" / "models"
    path = cache / MODEL_NAME
    if path.exists() and _sha256(path) == MODEL_SHA256:
        return path
    cache.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, tmp)  # noqa: S310 - fixed https URL, checked below
    if _sha256(tmp) != MODEL_SHA256:
        tmp.unlink(missing_ok=True)
        raise ValidationError("The depth model download did not match its SHA-256; nothing was saved.")
    tmp.replace(path)
    return path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def onnx_depth(model: Path) -> Callable[[Any], Any]:
    """A function RGB uint8 HxWx3 -> relative inverse depth (bigger = nearer), model size."""
    np, cv2 = _deps()
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover
        raise ValidationError('Listing videos need the video extra: pip install "stallkit[video]"') from exc
    sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    def run(rgb: Any) -> Any:
        x = cv2.resize(rgb, (DEPTH_SIZE, DEPTH_SIZE), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
        x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)
        return sess.run(None, {name: x})[0].squeeze().astype(np.float32)

    return run


def ease(t: float) -> float:
    """Smoothstep: starts and stops gently."""
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def frame_count(shots: int, shot_s: float, fps: int = FPS, xfade_s: float = XFADE) -> int:
    ns, nx = int(shot_s * fps), int(xfade_s * fps)
    return shots * ns - (shots - 1) * nx


def _guided(np: Any, cv2: Any, guide: Any, src: Any, r: int = 24, eps: float = 1e-3) -> Any:
    """Guided filter: snaps the coarse depth map to the photo's own edges."""
    m = lambda a: cv2.boxFilter(a, -1, (r, r))  # noqa: E731
    mi, mp = m(guide), m(src)
    a = (m(guide * src) - mi * mp) / (m(guide * guide) - mi * mi + eps)
    b = mp - a * mi
    return m(a) * guide + m(b)


def prepare(path: Path, width: int, height: int, depth_fn: Callable[[Any], Any]) -> tuple[Any, Any]:
    """Load, cover-crop to width x height (keeping the upper part, where the wall is) and
    return (BGR image, depth 0..1 with 1 = nearest)."""
    np, cv2 = _deps()
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValidationError(f"{path.name}: not an image stallkit can read")
    h0, w0 = img.shape[:2]
    s = max(width / w0, height / h0)
    img = cv2.resize(img, (int(w0 * s + 0.5), int(h0 * s + 0.5)), interpolation=cv2.INTER_AREA)
    y0, x0 = int((img.shape[0] - height) * 0.25), (img.shape[1] - width) // 2
    img = img[y0:y0 + height, x0:x0 + width]
    d = cv2.resize(depth_fn(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), (width, height), interpolation=cv2.INTER_CUBIC)
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    d = np.clip((d - lo) / (hi - lo + 1e-6), 0, 1).astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    d = cv2.GaussianBlur(np.clip(_guided(np, cv2, gray, d), 0, 1), (0, 0), 1.2)
    return img, d.astype(np.float32)


def render_frame(img: Any, depth: Any, t: float, direction: int) -> Any:
    """One frame of a shot at progress t (0..1): dolly-in plus lateral parallax."""
    np, cv2 = _deps()
    h, w = depth.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2, h * 0.45
    e = ease(t)
    scale = (1.04 + 0.07 * e) * (1 + 0.035 * e * (depth - 0.4))     # near things grow faster than the wall
    ox = direction * (e - 0.5) * 0.028 * w * (depth - 0.35)            # near things drift further sideways
    mx = cx + (xx - cx) / scale - ox
    my = cy + (yy - cy) / scale - 0.004 * h * e * (depth - 0.35)
    return cv2.remap(img, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REFLECT)


def _ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:  # pragma: no cover - fall back to one on PATH
        return "ffmpeg"


def make_reel(images: Sequence[Path], out: Path, *, shot_s: float = 4.2, width: int = 1920,
              depth_fn: Callable[[Any], Any] | None = None, model_dir: Path | None = None) -> dict[str, Any]:
    """Write a room-tour MP4 (H.264, yuv420p, faststart) from 1-4 mockup photos."""
    np, _ = _deps()
    if not 1 <= len(images) <= 4:
        raise ValidationError("Give 1 to 4 mockup photos (Etsy videos run 5-15 seconds).")
    seconds = frame_count(len(images), shot_s) / FPS
    if not ETSY_MIN_S <= seconds <= ETSY_MAX_S:
        raise ValidationError(f"That makes a {seconds:.1f} s clip; Etsy takes 5-15 s. Change --shot.")
    width -= width % 2
    height = int(round(width * 2 / 3 / 2) * 2)
    fn = depth_fn or onnx_depth(model_path(model_dir))
    shots = [prepare(Path(p), width, height, fn) for p in images]
    ns, nx = int(shot_s * FPS), int(XFADE * FPS)
    total = frame_count(len(shots), shot_s)
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "slow",
         "-profile:v", "high", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE,
    )
    written = 0
    try:
        for k, (img, d) in enumerate(shots):
            direction = 1 if k % 2 == 0 else -1
            for i in range(ns):
                if k < len(shots) - 1 and i >= ns - nx:
                    continue                                   # drawn inside the next shot's crossfade
                f = render_frame(img, d, i / (ns - 1), direction).astype(np.float32)
                if k > 0 and i < nx:
                    a = ease(i / nx)
                    pimg, pd = shots[k - 1]
                    prev = render_frame(pimg, pd, (ns - nx + i) / (ns - 1), -direction).astype(np.float32)
                    f = f * a + prev * (1 - a)
                f *= min(1.0, written / 12, (total - 1 - written) / 15)   # fade in / fade out
                proc.stdin.write(np.clip(f, 0, 255).astype(np.uint8).tobytes())
                written += 1
    finally:
        proc.stdin.close()
        code = proc.wait()
    if code != 0:
        raise ValidationError(f"ffmpeg stopped with exit code {code}; no video was written.")
    return {"path": str(out), "width": width, "height": height, "frames": written, "seconds": round(written / FPS, 1)}

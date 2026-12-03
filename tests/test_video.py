"""stallkit video: frame maths, the parallax warp and the Etsy upload checks (no model, no network)."""
from __future__ import annotations

from pathlib import Path

import pytest

from stallkit import video
from stallkit.client import EtsyClient
from stallkit.errors import ValidationError


def test_ease_is_smooth_and_clamped():
    assert video.ease(-1) == 0 and video.ease(0) == 0 and video.ease(1) == 1 and video.ease(2) == 1
    assert video.ease(0.5) == pytest.approx(0.5)
    assert video.ease(0.1) < 0.1 and video.ease(0.9) > 0.9           # slow start, slow stop


def test_three_shots_fit_etsy_window():
    n = video.frame_count(3, 4.2)
    assert n == 3 * 126 - 2 * 21
    assert video.ETSY_MIN_S <= n / video.FPS <= video.ETSY_MAX_S


def test_render_moves_near_pixels_more_than_far():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    h, w = 120, 180
    img = np.zeros((h, w, 3), np.uint8)
    img[:, ::6] = 255                                                  # vertical stripes show any shift
    near = np.ones((h, w), np.float32)
    far = np.zeros((h, w), np.float32)
    a0, a1 = video.render_frame(img, near, 0.0, 1), video.render_frame(img, near, 1.0, 1)
    b0, b1 = video.render_frame(img, far, 0.0, 1), video.render_frame(img, far, 1.0, 1)
    assert a0.shape == img.shape
    move_near = np.abs(a1.astype(int) - a0.astype(int)).mean()
    move_far = np.abs(b1.astype(int) - b0.astype(int)).mean()
    assert move_near > move_far > 0


def test_make_reel_with_stub_depth(tmp_path: Path):
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")
    import shutil
    if shutil.which("ffmpeg") is None:
        pytest.importorskip("imageio_ffmpeg")
    paths = []
    for k in range(2):
        img = np.full((300, 400, 3), 40 + 80 * k, np.uint8)
        cv2.circle(img, (200, 200), 60, (200, 180, 90), -1)
        p = tmp_path / f"{k}.png"
        cv2.imwrite(str(p), img)
        paths.append(p)
    stub = lambda rgb: np.linspace(0, 1, rgb.shape[0] * rgb.shape[1], dtype=np.float32).reshape(rgb.shape[:2])  # noqa: E731
    info = video.make_reel(paths, tmp_path / "out.mp4", shot_s=3.0, width=320, depth_fn=stub)
    assert (tmp_path / "out.mp4").stat().st_size > 1000
    assert info["width"] == 320 and info["height"] == 214
    assert info["frames"] == video.frame_count(2, 3.0)


def test_reel_refuses_clip_outside_etsy_window(tmp_path: Path):
    with pytest.raises(ValidationError):
        video.make_reel([tmp_path / "a.jpg"], tmp_path / "o.mp4", shot_s=2.0, depth_fn=lambda x: x)


def test_upload_video_checks_type_and_size(tmp_path: Path, monkeypatch):
    client = EtsyClient.__new__(EtsyClient)
    bad = tmp_path / "clip.gif"
    bad.write_bytes(b"x")
    with pytest.raises(ValidationError):
        client.upload_listing_video(1, bad)
    sent = {}
    monkeypatch.setattr(EtsyClient, "shop_id", lambda self: 7)
    monkeypatch.setattr(EtsyClient, "request", lambda self, m, path, **kw: sent.update(m=m, path=path, kw=kw) or {"video_id": 1})
    ok = tmp_path / "clip.mp4"
    ok.write_bytes(b"\0" * 2000)
    assert client.upload_listing_video(5, ok, name="Tour")["video_id"] == 1
    assert sent["m"] == "POST" and sent["path"] == "/shops/7/listings/5/videos"
    assert sent["kw"]["files"]["video"][2] == "video/mp4" and sent["kw"]["files"]["name"] == (None, "Tour")

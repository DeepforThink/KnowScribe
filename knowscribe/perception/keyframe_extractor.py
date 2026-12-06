"""
Semantic Anchor Video Keyframe Extractor
----------------------------------------
Extracts high-clarity video frames around concept/demonstration timestamps
(essential for fitness form comparisons, sheet music, live coding, K-line charts,
and handwritten blackboard derivations) using bundled imageio-ffmpeg.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from PIL import Image, ImageFilter, ImageStat

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None  # type: ignore


def get_ffmpeg_binary() -> str:
    if imageio_ffmpeg is not None:
        return imageio_ffmpeg.get_ffmpeg_exe()
    return "ffmpeg"


def _sharpness_score(img_path: Path) -> float:
    """Compute edge variance as a lightweight sharpness metric to reject motion-blurred frames."""
    with Image.open(img_path) as im:
        edges = im.convert("L").filter(ImageFilter.FIND_EDGES)
        return float(ImageStat.Stat(edges).var[0])


def extract_best_frame_at(
    video_path: Path,
    timestamp_sec: float,
    out_png: Path,
    window_sec: float = 2.0,
    samples: int = 5,
) -> Path:
    """
    Sample `samples` candidate frames in [t - window, t + window], pick the sharpest
    (least motion blur) frame, and save it to `out_png`.
    """
    ffmpeg = get_ffmpeg_binary()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_png.parent / f".tmp_{out_png.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    start = max(0.0, timestamp_sec - window_sec)
    step = (2.0 * window_sec) / max(1, samples - 1) if samples > 1 else 0.0
    candidates: list[Path] = []

    for i in range(samples):
        ts = start + i * step
        cand = tmp_dir / f"cand_{i}.png"
        cmd = [
            ffmpeg,
            "-y",
            "-ss",
            f"{ts:.2f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(cand),
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        if cand.exists():
            candidates.append(cand)

    if not candidates:
        raise RuntimeError(f"Failed to extract any frame around {timestamp_sec}s from {video_path}")

    best = max(candidates, key=_sharpness_score)
    best.replace(out_png)
    for c in candidates:
        if c.exists():
            c.unlink()
    if tmp_dir.exists():
        tmp_dir.rmdir()
    return out_png

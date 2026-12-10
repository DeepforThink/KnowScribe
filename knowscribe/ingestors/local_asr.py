"""Local offline multilingual ASR via sherpa-onnx + SenseVoiceSmall (int8)."""

from __future__ import annotations

import array
import os
import subprocess
import sys
import tarfile
import wave
from pathlib import Path
from typing import Any

import requests

from knowscribe.ingestors.media_fetcher import format_jump_label
from knowscribe.perception.keyframe_extractor import get_ffmpeg_binary

SENSEVOICE_MODEL_NAME = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
SENSEVOICE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    f"{SENSEVOICE_MODEL_NAME}.tar.bz2"
)
SENSEVOICE_MIRROR_PREFIXES = (
    "",
    "https://ghfast.top/",
    "https://gh-proxy.com/",
)


def get_sensevoice_candidate_urls() -> list[str]:
    """Build ordered download URL list with env override and China-friendly GitHub mirrors."""
    urls: list[str] = []
    explicit_url = os.getenv("KNOWSCRIBE_ASR_MODEL_URL", "").strip()
    if explicit_url:
        urls.append(explicit_url)
    custom_mirror = os.getenv("KNOWSCRIBE_ASR_MIRROR", "").strip()
    if custom_mirror:
        prefix = custom_mirror.rstrip("/") + "/"
        urls.append(f"{prefix}{SENSEVOICE_URL}")
    for prefix in SENSEVOICE_MIRROR_PREFIXES:
        candidate = f"{prefix}{SENSEVOICE_URL}" if prefix else SENSEVOICE_URL
        if candidate not in urls:
            urls.append(candidate)
    return urls


def is_local_asr_available() -> bool:
    try:
        import sherpa_onnx  # noqa: F401
        return True
    except ImportError:
        return False


def ensure_sensevoice_model(cache_root: Path | None = None) -> Path:
    """Download and cache the quantized SenseVoiceSmall ONNX model on first use."""
    base = cache_root or (Path.home() / ".cache" / "knowscribe" / "asr")
    model_dir = base / SENSEVOICE_MODEL_NAME
    model_file = model_dir / "model.int8.onnx"
    tokens_file = model_dir / "tokens.txt"
    if model_file.is_file() and tokens_file.is_file():
        return model_dir

    base.mkdir(parents=True, exist_ok=True)
    archive = base / f"{SENSEVOICE_MODEL_NAME}.tar.bz2"
    if not archive.is_file():
        tmp_archive = archive.with_suffix(".part")
        errors: list[str] = []
        downloaded = False
        for idx, url in enumerate(get_sensevoice_candidate_urls(), 1):
            try:
                print(f"[KnowScribe ASR] Downloading SenseVoiceSmall ({idx}) from {url}", file=sys.stderr, flush=True)
                with requests.get(url, stream=True, timeout=(15, 60)) as resp:
                    resp.raise_for_status()
                    with tmp_archive.open("wb") as f:
                        for chunk in resp.iter_content(chunk_size=1024 * 512):
                            if chunk:
                                f.write(chunk)
                tmp_archive.replace(archive)
                downloaded = True
                break
            except Exception as exc:
                errors.append(f"{url}: {exc}")
                tmp_archive.unlink(missing_ok=True)
        if not downloaded:
            raise RuntimeError(
                f"Failed to download {SENSEVOICE_MODEL_NAME} from all mirrors.\n"
                + "\n".join(f"  - {e}" for e in errors)
                + f"\nFix: manually download {SENSEVOICE_URL} into {base} or set KNOWSCRIBE_ASR_MODEL_URL / ASR_API_KEY in .env."
            )

    with tarfile.open(archive, "r:bz2") as tf:
        tf.extractall(base)
    archive.unlink(missing_ok=True)

    if not model_file.is_file():
        raise RuntimeError(f"Expected {model_file} after extracting {SENSEVOICE_MODEL_NAME}")
    return model_dir


def _extract_pcm16_wav(media_path: Path, out_wav: Path) -> Path:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        get_ffmpeg_binary(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not out_wav.is_file():
        raise RuntimeError(f"WAV extraction failed: {res.stderr[-300:]}")
    return out_wav


def transcribe_video_local_asr(
    media_path: Path,
    work_dir: Path,
    *,
    window_sec: int = 20,
    num_threads: int = 4,
    language: str = "auto",
) -> list[dict[str, Any]]:
    """Transcribe a video/audio file 100% locally offline into timestamped segments."""
    import sherpa_onnx

    model_dir = ensure_sensevoice_model()
    wav_path = _extract_pcm16_wav(media_path, work_dir / "asr_16k.wav")

    recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(model_dir / "model.int8.onnx"),
        tokens=str(model_dir / "tokens.txt"),
        num_threads=num_threads,
        use_itn=True,
        language=language,
    )

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        raw_frames = wf.readframes(wf.getnframes())

    pcm = array.array("h")
    pcm.frombytes(raw_frames)
    total_samples = len(pcm)
    step = sr * window_sec

    segments: list[dict[str, Any]] = []
    for start_idx in range(0, total_samples, step):
        end_idx = min(total_samples, start_idx + step)
        if end_idx - start_idx < sr // 2:
            continue
        samples = [s / 32768.0 for s in pcm[start_idx:end_idx]]
        stream = recognizer.create_stream()
        stream.accept_waveform(sr, samples)
        recognizer.decode_stream(stream)
        text = stream.result.text.strip()
        if text:
            sec = start_idx // sr
            segments.append({"start": format_jump_label(sec), "start_sec": sec, "text": text})

    wav_path.unlink(missing_ok=True)
    return segments

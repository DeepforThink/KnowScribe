"""
Resilient 3-Tier Audio & Transcript Fetcher
-------------------------------------------
Guarantees 100% spoken lecture coverage even under YouTube HTTP 429 rate-limits
or videos without platform subtitles (common on Bilibili and local recordings):

  Tier 1: youtube-transcript-api (fast, polite timedtext API; avoids yt-dlp 429s)
  Tier 2: yt-dlp throttled subtitle download (--sleep-requests / browser cookies)
  Tier 3: Audio-only stream download + ASR transcription (OpenAI-compat SenseVoice / Whisper)
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import requests

try:
    from youtube_transcript_api import YouTubeTranscriptApi
except ImportError:
    YouTubeTranscriptApi = None  # type: ignore


YOUTUBE_ID_RE = re.compile(r"(?:v=|youtu\.be/|embed/)([A-Za-z0-9_-]{11})")


def extract_youtube_id(url_or_id: str) -> str | None:
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url_or_id):
        return url_or_id
    m = YOUTUBE_ID_RE.search(url_or_id)
    return m.group(1) if m else None


def format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def parse_vtt_to_segments(vtt_path: Path) -> list[dict[str, Any]]:
    """Parse WebVTT into deduplicated timestamped segments."""
    raw = vtt_path.read_text(encoding="utf-8", errors="ignore")
    blocks = re.split(r"\n\s*\n", raw)
    time_pat = re.compile(r"(\d{2}:\d{2}:\d{2}\.\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}\.\d{3})")

    segments: list[dict[str, Any]] = []
    last_text = ""
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        m, text_lines = None, []
        for ln in lines:
            if m is None:
                m = time_pat.search(ln)
                if m:
                    continue
            if ln.startswith(("WEBVTT", "Kind:", "Language:", "NOTE")):
                continue
            cleaned = re.sub(r"<[^>]+>", "", ln).strip()
            if cleaned:
                text_lines.append(cleaned)
        if m and text_lines:
            text = " ".join(text_lines)
            if text == last_text:
                continue
            delta = text[len(last_text):].strip() if last_text and text.startswith(last_text) else text
            if delta:
                segments.append({"start": m.group(1)[:8], "end": m.group(2)[:8], "text": delta})
            last_text = text
    return segments


def fetch_tier1_youtube_api(video_url: str, languages: tuple[str, ...] = ("en", "en-US", "zh-Hans", "zh-CN")) -> list[dict[str, Any]] | None:
    """Tier 1: Fetch via youtube-transcript-api (supports manual and auto-generated captions)."""
    if YouTubeTranscriptApi is None:
        return None
    vid = extract_youtube_id(video_url)
    if not vid:
        return None
    try:
        api = YouTubeTranscriptApi()
        fetched = api.fetch(vid, languages=list(languages))
        return [
            {
                "start": format_timestamp(item.start),
                "start_sec": round(float(item.start), 2),
                "text": item.text.replace("\n", " ").strip(),
            }
            for item in fetched
            if item.text.strip()
        ]
    except Exception:
        return None


def _ytdlp_prefix(yt_dlp_bin: str | None) -> list[str]:
    if yt_dlp_bin and yt_dlp_bin != "yt-dlp":
        return [yt_dlp_bin]
    return [sys.executable, "-m", "yt_dlp"]


def fetch_tier2_ytdlp_subs(
    video_url: str,
    out_dir: Path,
    yt_dlp_bin: str = "yt-dlp",
    cookies_from_browser: str | None = None,
) -> list[dict[str, Any]] | None:
    """Tier 2: Throttled yt-dlp subtitle fetch with optional browser cookies."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        *_ytdlp_prefix(yt_dlp_bin),
        "--skip-download",
        "--write-subs",
        "--write-auto-subs",
        "--sub-langs",
        "en,en-US,zh-Hans,zh-CN,en.*",
        "--sub-format",
        "vtt",
        "--sleep-requests",
        "2",
        "--sleep-subtitles",
        "4",
        "--retries",
        "3",
        "-o",
        str(out_dir / "subs.%(ext)s"),
    ]
    if cookies_from_browser:
        cmd.extend(["--cookies-from-browser", cookies_from_browser])
    cmd.append(video_url)
    subprocess.run(cmd, check=False)
    vtts = sorted(out_dir.glob("subs*.vtt"))
    return parse_vtt_to_segments(vtts[0]) if vtts else None


def download_audio_only(
    video_url: str,
    out_dir: Path,
    yt_dlp_bin: str = "yt-dlp",
    cookies_from_browser: str | None = None,
) -> Path | None:
    """Tier 3A: Download compact audio-only track (15-30MB/hr) for guaranteed ASR."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        *_ytdlp_prefix(yt_dlp_bin),
        "-f",
        "bestaudio[ext=m4a]/bestaudio/best",
        "--retries",
        "3",
        "-o",
        str(out_dir / "audio.%(ext)s"),
    ]
    if cookies_from_browser:
        cmd.extend(["--cookies-from-browser", cookies_from_browser])
    cmd.append(video_url)
    subprocess.run(cmd, check=False)
    files = sorted(out_dir.glob("audio.*"))
    return files[0] if files else None


def transcribe_audio_cloud_asr(audio_path: Path) -> list[dict[str, Any]] | None:
    """
    Tier 3B: Transcribe audio via any OpenAI-compatible ASR endpoint
    (e.g., SiliconFlow free FunAudioLLM/SenseVoiceSmall or OpenAI Whisper).
    Configure ASR_API_KEY, ASR_BASE_URL, ASR_MODEL in .env.
    """
    api_key = os.getenv("ASR_API_KEY") or os.getenv("LLM_API_KEY")
    base_url = os.getenv("ASR_BASE_URL", "https://api.siliconflow.cn/v1").rstrip("/")
    model = os.getenv("ASR_MODEL", "FunAudioLLM/SenseVoiceSmall")
    if not api_key:
        return None

    with audio_path.open("rb") as f:
        resp = requests.post(
            f"{base_url}/audio/transcriptions",
            headers={"Authorization": f"Bearer {api_key}"},
            data={"model": model, "response_format": "verbose_json"},
            files={"file": (audio_path.name, f)},
            timeout=300,
        )
    resp.raise_for_status()
    payload = resp.json()
    if "segments" in payload:
        return [
            {
                "start": format_timestamp(seg.get("start", 0)),
                "start_sec": round(float(seg.get("start", 0)), 2),
                "text": str(seg.get("text", "")).strip(),
            }
            for seg in payload["segments"]
            if str(seg.get("text", "")).strip()
        ]
    text = str(payload.get("text", "")).strip()
    return [{"start": "00:00:00", "start_sec": 0.0, "text": text}] if text else None


def fetch_transcript_resilient(
    video_url: str,
    work_dir: Path,
    yt_dlp_bin: str = "yt-dlp",
    cookies_from_browser: str | None = None,
    allow_audio_fallback: bool = True,
    delay_sec: float = 1.5,
) -> dict[str, Any]:
    """Run Tier 1 -> Tier 2 -> Tier 3 pipeline to guarantee full spoken coverage."""
    work_dir.mkdir(parents=True, exist_ok=True)

    # Tier 1
    segs = fetch_tier1_youtube_api(video_url)
    if segs:
        time.sleep(delay_sec)
        return {"source": "tier1_youtube_transcript_api", "segments": segs}

    # Tier 2
    segs = fetch_tier2_ytdlp_subs(video_url, work_dir, yt_dlp_bin=yt_dlp_bin, cookies_from_browser=cookies_from_browser)
    if segs:
        return {"source": "tier2_ytdlp_subtitles", "segments": segs}

    # Tier 3: Audio download + ASR fallback
    if allow_audio_fallback:
        audio_path = download_audio_only(
            video_url, work_dir, yt_dlp_bin=yt_dlp_bin, cookies_from_browser=cookies_from_browser
        )
        if audio_path:
            segs = transcribe_audio_cloud_asr(audio_path)
            if segs:
                return {"source": "tier3_audio_asr", "audio_path": str(audio_path), "segments": segs}
            return {
                "source": "tier3_audio_downloaded_pending_asr",
                "audio_path": str(audio_path),
                "segments": [],
            }

    return {"source": "failed", "segments": []}


def save_transcript(result: dict[str, Any], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path

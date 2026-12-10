"""Environment diagnostics (`knowscribe doctor`) and actionable 1-line error guidance."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any


def _load_dotenv_file(path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not path.is_file():
        return vals
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def format_actionable_error(error: str | Exception) -> str:
    """Turn raw yt-dlp / network / API errors into a clear message with a 1-line fix."""
    msg = str(error).strip()
    low = msg.lower()
    hints: list[str] = []

    if any(k in low for k in ("sign in to confirm", "not a bot", "cookies", "login", "412", "age-restricted", "members-only")):
        hints.append("Fix: log in to Bilibili/YouTube in Chrome or Edge, then re-run with `--cookies-from-browser chrome` (or `edge` / `safari`).")
    elif "429" in low or "too many requests" in low or "rate limit" in low:
        hints.append("Fix: rate-limited by platform/API. Wait 1-2 minutes or pass `--cookies-from-browser chrome` (for YouTube) / switch LLM_BASE_URL.")
    elif "llm_api_key" in low or "api_key" in low or "401" in low or "unauthorized" in low or "invalid_api_key" in low:
        hints.append("Fix: copy `.env.example` to `.env` and set a valid `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL`.")
    elif "sherpa_onnx" in low or "sherpa-onnx" in low:
        hints.append('Fix: install offline ASR with `pip install -e ".[asr]"` (or configure `ASR_API_KEY` in `.env` for cloud ASR).')
    elif any(k in low for k in ("timed out", "timeout", "connectionerror", "could not resolve", "max retries exceeded", "ssl")):
        hints.append("Fix: network/mirror timeout. Set `KNOWSCRIBE_ASR_MIRROR=https://ghfast.top/` or check proxy settings, then re-run (checkpoints auto-resume).")
    elif "yt-dlp" in low or "yt_dlp" in low:
        hints.append("Fix: upgrade yt-dlp via `pip install -U yt-dlp`, or pass `--local-video path/to/video.mp4`.")

    if not hints:
        return msg
    return f"{msg}\n" + "\n".join(hints)


def run_doctor(repo_root: Path | None = None) -> dict[str, Any]:
    """Inspect local KnowScribe runtime readiness and return exact fixes for any gap."""
    root = repo_root or Path.cwd()
    pkg_root = Path(__file__).resolve().parent.parent
    dotenv_path = next((p for p in (root / ".env", pkg_root / ".env") if p.is_file()), root / ".env")
    dotenv_vals = _load_dotenv_file(dotenv_path)

    def _env(key: str) -> str:
        return os.getenv(key) or dotenv_vals.get(key, "")

    checks: list[dict[str, Any]] = []

    # 1. Python
    py_ok = sys.version_info >= (3, 10)
    checks.append({
        "name": "python",
        "ok": py_ok,
        "detail": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "fix": "" if py_ok else "Install Python 3.10+",
    })

    # 2. Core packages
    for mod, pkg in (("yt_dlp", "yt-dlp"), ("pypdfium2", "pypdfium2"), ("openai", "openai"), ("yaml", "pyyaml")):
        ok = importlib.util.find_spec(mod) is not None
        checks.append({
            "name": pkg,
            "ok": ok,
            "detail": "installed" if ok else "missing",
            "fix": "" if ok else f"pip install {pkg}",
        })

    # 3. Bundled ffmpeg
    try:
        from knowscribe.perception.keyframe_extractor import get_ffmpeg_binary
        ff = get_ffmpeg_binary()
        checks.append({"name": "ffmpeg", "ok": bool(ff), "detail": ff, "fix": ""})
    except Exception as exc:
        checks.append({"name": "ffmpeg", "ok": False, "detail": str(exc), "fix": "pip install imageio-ffmpeg"})

    # 4. Offline ASR (optional but recommended for Bilibili / no-subtitle videos)
    asr_installed = importlib.util.find_spec("sherpa_onnx") is not None
    asr_model_file = (
        Path.home()
        / ".cache"
        / "knowscribe"
        / "asr"
        / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
        / "model.int8.onnx"
    )
    checks.append({
        "name": "offline_asr",
        "ok": asr_installed,
        "optional": True,
        "detail": (
            f"sherpa-onnx installed ({'SenseVoiceSmall cached' if asr_model_file.is_file() else 'model downloads on first run'})"
            if asr_installed
            else "not installed (required only for no-subtitle videos without cloud ASR)"
        ),
        "fix": "" if asr_installed else 'pip install -e ".[asr]"',
    })

    # 5. LLM API key
    api_key = _env("LLM_API_KEY") or _env("OPENAI_API_KEY")
    has_key = bool(api_key and not api_key.startswith("sk-your") and "replace" not in api_key.lower())
    model_name = _env("LLM_MODEL") or "deepseek-chat (default)"
    base_url = _env("LLM_BASE_URL") or "https://api.deepseek.com/v1 (default)"
    checks.append({
        "name": "llm_config",
        "ok": has_key,
        "detail": f"configured ({model_name} @ {base_url})" if has_key else "LLM_API_KEY not set in environment or .env",
        "fix": "" if has_key else "cp .env.example .env  # then set LLM_API_KEY, LLM_BASE_URL, LLM_MODEL",
    })

    required_ok = all(c["ok"] for c in checks if not c.get("optional"))
    return {
        "ready": required_ok,
        "env_file": str(dotenv_path) if dotenv_path.is_file() else None,
        "checks": checks,
    }

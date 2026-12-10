"""Shared low-level utilities (bundled ffmpeg lookup, `.env` loader, and HTML template reader)."""

from __future__ import annotations

import os
from pathlib import Path

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None  # type: ignore

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def get_ffmpeg_binary() -> str:
    """Return the bundled imageio-ffmpeg executable path, falling back to system `ffmpeg`."""
    if imageio_ffmpeg is not None:
        return imageio_ffmpeg.get_ffmpeg_exe()
    return "ffmpeg"


def read_dotenv_file(path: Path) -> dict[str, str]:
    """Parse a `.env` file into a plain dictionary without mutating `os.environ`."""
    vals: dict[str, str] = {}
    if not path.is_file():
        return vals
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        key, val = s.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            vals[key] = val
    return vals


def find_dotenv_file(env_path: Path | None = None, repo_root: Path | None = None) -> Path | None:
    """Locate the nearest `.env` file across explicit path, working dir, and package root."""
    pkg_root = Path(__file__).resolve().parent.parent
    candidates = [env_path] if env_path else [
        (repo_root or Path.cwd()) / ".env",
        pkg_root / ".env",
    ]
    return next((c for c in candidates if c and c.is_file()), None)


def load_dotenv_file(env_path: Path | None = None) -> Path | None:
    """Populate missing `os.environ` keys from `.env` (never overwrites existing env vars)."""
    candidate = find_dotenv_file(env_path)
    if candidate is None:
        return None
    for key, val in read_dotenv_file(candidate).items():
        if val and key not in os.environ:
            os.environ[key] = val
    return candidate


def load_template(name: str) -> str:
    """Read a packaged HTML template from `knowscribe/templates/`."""
    return (TEMPLATES_DIR / name).read_text(encoding="utf-8")

"""Dual-host active-review podcast generator (`knowscribe podcast`)."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from openai import OpenAI

from knowscribe.diagnostics import format_actionable_error
from knowscribe.exporters.converters import collect_markdown_files, parse_frontmatter
from knowscribe.utils import get_ffmpeg_binary, load_dotenv_file

VOICE_PAIRS: dict[str, tuple[str, str]] = {
    "zh": ("zh-CN-YunxiNeural", "zh-CN-XiaoxiaoNeural"),
    "en": ("en-US-AndrewNeural", "en-US-AvaNeural"),
}
OPENAI_TTS_VOICES: tuple[str, str] = ("onyx", "nova")
MACOS_SAY_VOICES: dict[str, tuple[str, str]] = {
    "zh": ("Tingting", "Meijia"),
    "en": ("Ralph", "Samantha"),
}


def generate_podcast_script(
    source: Path,
    *,
    client: OpenAI,
    model: str,
    language: str = "zh",
    duration_min: int = 5,
) -> dict[str, Any]:
    """Turn one note or a folder of study notes into a lively dual-host review dialogue script."""
    mds = [p for p in collect_markdown_files(source) if not p.stem.startswith("00_")] or collect_markdown_files(source)
    if not mds:
        raise ValueError(f"No Markdown notes found at {source}")

    chunks: list[str] = []
    titles: list[str] = []
    for md in mds[:8]:
        meta, body = parse_frontmatter(md.read_text(encoding="utf-8"))
        t = str(meta.get("title") or md.stem)
        titles.append(t)
        chunks.append(f"=== NOTE: {t} ===\n{body[:6000]}")

    target_turns = max(10, min(28, duration_min * 3))
    lang_desc = "natural, conversational Chinese (keep technical terms in English where standard)" if language == "zh" else "natural, conversational English"
    prompt = f"""Create a {duration_min}-minute dual-host study review podcast script ({target_turns} short dialogue turns) in {lang_desc} based ONLY on the notes below.

STYLE RULES:
- Host A (curious practitioner) asks sharp "why does naive X fail?", "what's the counterexample?", and "how do I actually apply this?" questions.
- Host B (deep domain explainer) answers with crystal-clear intuition, concrete numbers, analogies, and common mistakes — NEVER read bullet points robotically.
- End the final 2 turns with a quick 2-question active-recall quiz so the listener tests themselves.
- NO markdown formatting, NO stage directions like [laughs], NO speaker prefixes inside `text` — pure speakable sentences ready for TTS.

Output STRICT JSON:
{{
  "title": "Concise episode title",
  "turns": [
    {{"speaker": "A", "text": "..."}},
    {{"speaker": "B", "text": "..."}}
  ]
}}

{chr(10).join(chunks)[:26000]}
"""
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.5,
    )
    data = json.loads(resp.choices[0].message.content or "{}")
    turns = [
        {
            "speaker": "B" if str(t.get("speaker", "A")).strip().upper().startswith("B") else "A",
            "text": str(t.get("text", "")).strip(),
        }
        for t in (data.get("turns") or [])
        if str(t.get("text", "")).strip()
    ]
    if not turns:
        raise RuntimeError("LLM returned an empty podcast dialogue script.")
    return {
        "title": str(data.get("title") or titles[0]),
        "language": language,
        "source_notes": titles,
        "turns": turns,
    }


def render_podcast_script_markdown(script: dict[str, Any]) -> str:
    """Render the generated dialogue script into a clean readable Markdown transcript."""
    lines = [
        "---",
        f'title: "{script["title"]} — Audio Review Script"',
        f'language: "{script.get("language", "zh")}"',
        "tags:",
        "  - knowscribe",
        "  - podcast-review",
        "---",
        "",
        f"# {script['title']} (Dual-Host Review Script)",
        "",
    ]
    for turn in script.get("turns", []):
        role = "**Host A**" if turn["speaker"] == "A" else "**Host B**"
        lines.append(f"{role}: {turn['text']}\n")
    return "\n".join(lines)


async def _render_edge_tts_clips(turns: list[dict[str, str]], tmp_dir: Path, voices: tuple[str, str]) -> list[Path]:
    import edge_tts

    clips: list[Path] = []
    for idx, turn in enumerate(turns):
        voice = voices[0] if turn["speaker"] == "A" else voices[1]
        clip_path = tmp_dir / f"turn_{idx:03d}.mp3"
        comm = edge_tts.Communicate(turn["text"], voice=voice)
        await comm.save(str(clip_path))
        clips.append(clip_path)
    return clips


def _render_openai_tts_clips(turns: list[dict[str, str]], tmp_dir: Path) -> list[Path]:
    api_key = os.getenv("TTS_API_KEY") or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("No TTS_API_KEY or LLM_API_KEY configured.")
    base_url = os.getenv("TTS_BASE_URL") or os.getenv("LLM_BASE_URL") or "https://api.openai.com/v1"
    model = os.getenv("TTS_MODEL") or "tts-1"
    client = OpenAI(api_key=api_key, base_url=base_url)

    clips: list[Path] = []
    for idx, turn in enumerate(turns):
        voice = OPENAI_TTS_VOICES[0] if turn["speaker"] == "A" else OPENAI_TTS_VOICES[1]
        clip_path = tmp_dir / f"turn_{idx:03d}.mp3"
        resp = client.audio.speech.create(model=model, voice=voice, input=turn["text"], response_format="mp3")
        clip_path.write_bytes(resp.read())
        if clip_path.stat().st_size < 200:
            raise RuntimeError("OpenAI-compatible TTS returned empty audio.")
        clips.append(clip_path)
    return clips


def _render_macos_say_clips(turns: list[dict[str, str]], tmp_dir: Path, language: str) -> list[Path]:
    if not shutil.which("say"):
        raise RuntimeError("macOS `say` binary not available on this OS.")
    voices = MACOS_SAY_VOICES.get(language, MACOS_SAY_VOICES["en"])
    ffmpeg = get_ffmpeg_binary()
    clips: list[Path] = []
    for idx, turn in enumerate(turns):
        voice = voices[0] if turn["speaker"] == "A" else voices[1]
        aiff_path = tmp_dir / f"turn_{idx:03d}.aiff"
        mp3_path = tmp_dir / f"turn_{idx:03d}.mp3"
        r1 = subprocess.run(["say", "-v", voice, "-o", str(aiff_path), turn["text"]], capture_output=True, text=True, check=False)
        if r1.returncode != 0 or not aiff_path.is_file():
            # Fallback to default system voice if secondary voice isn't installed
            r1 = subprocess.run(["say", "-o", str(aiff_path), turn["text"]], capture_output=True, text=True, check=False)
        if r1.returncode != 0 or not aiff_path.is_file():
            raise RuntimeError(f"macOS say failed: {r1.stderr[-200:]}")
        r2 = subprocess.run(
            [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(aiff_path), "-ar", "24000", "-ac", "1", "-b:a", "128k", str(mp3_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if r2.returncode != 0 or not mp3_path.is_file() or mp3_path.stat().st_size < 200:
            raise RuntimeError(f"FFmpeg convert failed: {r2.stderr[-200:]}")
        clips.append(mp3_path)
    return clips


def synthesize_podcast_audio(script: dict[str, Any], out_mp3: Path, *, language: str = "zh") -> tuple[Path, str]:
    """Synthesize a dual-host MP3 audio review with 3-tier TTS fallback (edge-tts -> OpenAI TTS -> macOS say)."""
    load_dotenv_file()
    voices = VOICE_PAIRS.get(language, VOICE_PAIRS["en"])
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    backend_used = ""

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        clips: list[Path] = []
        errors: list[str] = []

        # Tier 1: edge-tts (if installed)
        try:
            import edge_tts  # noqa: F401
            clips = asyncio.run(_render_edge_tts_clips(script["turns"], tmp, voices))
            backend_used = "edge-tts"
        except Exception as exc:
            errors.append(f"edge-tts: {exc}")

        # Tier 2: OpenAI-compatible Cloud TTS API
        if not clips:
            try:
                clips = _render_openai_tts_clips(script["turns"], tmp)
                backend_used = f"openai-tts ({os.getenv('TTS_MODEL') or 'tts-1'})"
            except Exception as exc:
                errors.append(f"openai-tts: {exc}")

        # Tier 3: macOS native offline `say`
        if not clips:
            try:
                clips = _render_macos_say_clips(script["turns"], tmp, language)
                backend_used = "macos-say (offline)"
            except Exception as exc:
                errors.append(f"macos-say: {exc}")

        if not clips:
            raise RuntimeError(
                "No TTS backend succeeded:\n"
                + "\n".join(f"  - {e}" for e in errors)
                + '\nFix: install `pip install -e ".[podcast]"` (Python 3.10-3.14), set `TTS_API_KEY`/`TTS_MODEL` in `.env`, or use `--script-only`.'
            )

        concat_list = tmp / "concat.txt"
        concat_list.write_text("\n".join(f"file '{c.as_posix()}'" for c in clips) + "\n", encoding="utf-8")
        cmd = [
            get_ffmpeg_binary(),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c:a",
            "libmp3lame",
            "-b:a",
            "128k",
            str(out_mp3),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not out_mp3.is_file():
            raise RuntimeError(f"Podcast MP3 merge failed: {res.stderr[-300:]}")
    return out_mp3, backend_used


def export_to_podcast(
    source: Path,
    out_dir: Path,
    *,
    language: str = "zh",
    duration_min: int = 5,
    script_only: bool = False,
    llm_client: OpenAI | None = None,
    llm_model: str | None = None,
) -> dict[str, Any]:
    """Generate a dual-host review script (.md + .json) and optional synthesized MP3 podcast."""
    load_dotenv_file()
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
    model = llm_model or os.getenv("LLM_MODEL", "deepseek-chat")
    if llm_client is None:
        if not api_key:
            raise RuntimeError(format_actionable_error("Missing LLM_API_KEY."))
        llm_client = OpenAI(api_key=api_key, base_url=base_url)

    out_dir.mkdir(parents=True, exist_ok=True)
    slug = source.stem if source.is_file() else source.name
    script = generate_podcast_script(
        source,
        client=llm_client,
        model=model,
        language=language,
        duration_min=duration_min,
    )

    md_path = out_dir / f"{slug}_podcast_script.md"
    json_path = out_dir / f"{slug}_podcast_script.json"
    md_path.write_text(render_podcast_script_markdown(script), encoding="utf-8")
    json_path.write_text(json.dumps(script, ensure_ascii=False, indent=2), encoding="utf-8")

    audio_path: str | None = None
    tts_backend: str | None = None
    if not script_only:
        mp3, tts_backend = synthesize_podcast_audio(script, out_dir / f"{slug}_podcast.mp3", language=language)
        audio_path = str(mp3)

    return {
        "title": script["title"],
        "turns_count": len(script["turns"]),
        "script_markdown": str(md_path),
        "script_json": str(json_path),
        "audio_mp3": audio_path,
        "tts_backend": tts_backend,
    }

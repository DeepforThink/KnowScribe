"""Dual-host active-review podcast generator (`knowscribe podcast`)."""

from __future__ import annotations

import array
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import wave
from pathlib import Path
from typing import Any

import requests
from openai import OpenAI

from knowscribe.diagnostics import format_actionable_error
from knowscribe.exporters.converters import collect_markdown_files, parse_frontmatter
from knowscribe.utils import get_ffmpeg_binary, load_dotenv_file

VOICE_PAIRS: dict[str, tuple[str, str]] = {
    "zh": ("zh-CN-YunxiNeural", "zh-CN-XiaoxiaoNeural"),
    "en": ("en-US-AndrewNeural", "en-US-AvaNeural"),
}
OPENAI_TTS_VOICES: tuple[str, str] = ("onyx", "nova")
SILICONFLOW_TTS_VOICES: tuple[str, str] = ("alex", "anna")
MINIMAX_TTS_VOICES: dict[str, tuple[str, str]] = {
    "zh": ("male-qn-qingse", "female-shaonv"),
    "en": ("Deep_Voice_Man", "Wise_Woman"),
}
MACOS_SAY_VOICES: dict[str, tuple[str, str]] = {
    "zh": ("Tingting", "Meijia"),
    "en": ("Ralph", "Samantha"),
}
KOKORO_MODEL_NAME = "kokoro-int8-multi-lang-v1_1"
KOKORO_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
    f"{KOKORO_MODEL_NAME}.tar.bz2"
)
KOKORO_MIRROR_PREFIXES = ("", "https://ghfast.top/", "https://gh-proxy.com/")
# Kokoro v1.1 multi-lang speaker IDs: 0-2 English, 3-57 Chinese female (zf_*), 58-102 Chinese male (zm_*)
KOKORO_SPEAKER_IDS: dict[str, tuple[int, int]] = {
    "zh": (58, 3),  # Host A: Chinese male, Host B: Chinese female
    "en": (2, 0),   # Host A: English voice 1, Host B: English voice 2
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


def _ensure_kokoro_model(cache_root: Path | None = None) -> Path:
    """Download and cache the quantized Kokoro v1.1 multi-language neural TTS model."""
    base = cache_root or (Path.home() / ".cache" / "knowscribe" / "tts")
    model_dir = base / KOKORO_MODEL_NAME
    if (model_dir / "model.int8.onnx").is_file() and (model_dir / "voices.bin").is_file():
        return model_dir

    base.mkdir(parents=True, exist_ok=True)
    archive = base / f"{KOKORO_MODEL_NAME}.tar.bz2"
    if not archive.is_file():
        urls: list[str] = []
        explicit = os.getenv("KNOWSCRIBE_TTS_MODEL_URL", "").strip()
        if explicit:
            urls.append(explicit)
        mirror = os.getenv("KNOWSCRIBE_ASR_MIRROR", "").strip()
        if mirror:
            urls.append(f"{mirror.rstrip('/')}/{KOKORO_URL}")
        for pfx in KOKORO_MIRROR_PREFIXES:
            cand = f"{pfx}{KOKORO_URL}" if pfx else KOKORO_URL
            if cand not in urls:
                urls.append(cand)

        tmp_archive = archive.with_suffix(".part")
        errors: list[str] = []
        downloaded = False
        for idx, url in enumerate(urls, 1):
            try:
                print(f"[KnowScribe TTS] Downloading Kokoro neural model ({idx}) from {url}", file=sys.stderr, flush=True)
                with requests.get(url, stream=True, timeout=(15, 90)) as resp:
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
            raise RuntimeError("Kokoro download failed: " + "; ".join(errors))

    with tarfile.open(archive, "r:bz2") as tf:
        tf.extractall(base)
    archive.unlink(missing_ok=True)
    return model_dir


def _write_pcm16_wav(samples: list[float], sample_rate: int, out_wav: Path, pad_tail_sec: float = 0.35) -> Path:
    pcm = array.array("h", (max(-32767, min(32767, int(s * 32767.0))) for s in samples))
    if pad_tail_sec > 0:
        pcm.extend([0] * int(sample_rate * pad_tail_sec))
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return out_wav


def _render_kokoro_tts_clips(turns: list[dict[str, str]], tmp_dir: Path, language: str) -> list[Path]:
    import sherpa_onnx

    model_dir = _ensure_kokoro_model()
    model_file = model_dir / "model.int8.onnx"
    if not model_file.is_file():
        model_file = model_dir / "model.onnx"
    lexicons = [str(p) for p in (model_dir / "lexicon-zh.txt", model_dir / "lexicon-us-en.txt") if p.is_file()]
    kokoro_kwargs: dict[str, Any] = {
        "model": str(model_file),
        "voices": str(model_dir / "voices.bin"),
        "tokens": str(model_dir / "tokens.txt"),
        "lexicon": ",".join(lexicons),
    }

    tts_config = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(**kokoro_kwargs),
            num_threads=4,
            provider="cpu",
        ),
        max_num_sentences=1,
    )
    if not tts_config.validate():
        raise RuntimeError(f"Invalid Kokoro TTS config in {model_dir}")
    tts = sherpa_onnx.OfflineTts(tts_config)

    sid_a, sid_b = KOKORO_SPEAKER_IDS.get(language, KOKORO_SPEAKER_IDS["en"])
    ffmpeg = get_ffmpeg_binary()
    clips: list[Path] = []
    for idx, turn in enumerate(turns):
        sid = sid_a if turn["speaker"] == "A" else sid_b
        audio = tts.generate(turn["text"], sid=sid, speed=1.05)
        wav_path = _write_pcm16_wav(audio.samples, audio.sample_rate, tmp_dir / f"turn_{idx:03d}.wav")
        mp3_path = tmp_dir / f"turn_{idx:03d}.mp3"
        r = subprocess.run(
            [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(wav_path), "-ar", "24000", "-ac", "1", "-b:a", "128k", str(mp3_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if r.returncode != 0 or not mp3_path.is_file() or mp3_path.stat().st_size < 200:
            raise RuntimeError(f"Kokoro FFmpeg encode failed: {r.stderr[-200:]}")
        clips.append(mp3_path)
    return clips


def _resolve_openai_tts_voices(model: str, base_url: str) -> tuple[str, str]:
    """Select natural dual-host voices, auto-prefixing SiliconFlow `model:voice` format."""
    env_a = os.getenv("TTS_VOICE_A", "").strip()
    env_b = os.getenv("TTS_VOICE_B", "").strip()
    is_sf = "siliconflow" in base_url.lower() or any(k in model.lower() for k in ("cosyvoice", "fish-speech", "indextts"))
    if env_a and env_b:
        if is_sf:
            return (
                env_a if ":" in env_a else f"{model}:{env_a}",
                env_b if ":" in env_b else f"{model}:{env_b}",
            )
        return env_a, env_b
    if is_sf:
        return f"{model}:{SILICONFLOW_TTS_VOICES[0]}", f"{model}:{SILICONFLOW_TTS_VOICES[1]}"
    return OPENAI_TTS_VOICES


def _render_minimax_tts_clips(turns: list[dict[str, str]], tmp_dir: Path, language: str) -> list[Path]:
    """Synthesize studio-grade Chinese/bilingual podcast turns via MiniMax `t2a_v2` (`speech-02-hd`)."""
    api_key = os.getenv("MINIMAX_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("MINIMAX_API_KEY not configured.")
    group_id = os.getenv("MINIMAX_GROUP_ID", "").strip()
    url = os.getenv("MINIMAX_TTS_URL", "https://api.minimaxi.chat/v1/t2a_v2").strip()
    model = os.getenv("MINIMAX_TTS_MODEL", "speech-02-hd").strip()
    def_a, def_b = MINIMAX_TTS_VOICES.get(language, MINIMAX_TTS_VOICES["en"])
    voice_a = os.getenv("TTS_VOICE_A", "").strip() or def_a
    voice_b = os.getenv("TTS_VOICE_B", "").strip() or def_b

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if group_id:
        headers["Groupid"] = group_id

    clips: list[Path] = []
    for idx, turn in enumerate(turns):
        voice_id = voice_a if turn["speaker"] == "A" else voice_b
        payload = {
            "model": model,
            "text": turn["text"],
            "stream": False,
            "output_format": "hex",
            "language_boost": "Chinese" if language == "zh" else "auto",
            "voice_setting": {"voice_id": voice_id, "speed": 1.0, "vol": 1.0, "pitch": 0},
            "audio_setting": {"sample_rate": 32000, "bitrate": 128000, "format": "mp3", "channel": 1},
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=45)
        resp.raise_for_status()
        body = resp.json()
        base_resp = body.get("base_resp") or {}
        if base_resp.get("status_code", 0) != 0:
            raise RuntimeError(f"MiniMax TTS error: {base_resp.get('status_msg') or body}")
        audio_hex = (body.get("data") or {}).get("audio")
        if not audio_hex:
            raise RuntimeError(f"MiniMax TTS returned no audio payload: {str(body)[:200]}")
        clip_path = tmp_dir / f"turn_{idx:03d}.mp3"
        clip_path.write_bytes(bytes.fromhex(audio_hex))
        clips.append(clip_path)
    return clips


def _render_openai_tts_clips(turns: list[dict[str, str]], tmp_dir: Path) -> list[Path]:
    if not (os.getenv("TTS_API_KEY") or os.getenv("TTS_MODEL")):
        raise RuntimeError("TTS_API_KEY / TTS_MODEL not explicitly configured.")
    api_key = os.getenv("TTS_API_KEY") or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("No TTS_API_KEY configured.")
    base_url = os.getenv("TTS_BASE_URL") or os.getenv("LLM_BASE_URL") or "https://api.siliconflow.cn/v1"
    model = os.getenv("TTS_MODEL") or ("FunAudioLLM/CosyVoice2-0.5B" if "siliconflow" in base_url.lower() else "gpt-4o-mini-tts")
    voice_a, voice_b = _resolve_openai_tts_voices(model, base_url)
    client = OpenAI(api_key=api_key, base_url=base_url)

    clips: list[Path] = []
    for idx, turn in enumerate(turns):
        voice = voice_a if turn["speaker"] == "A" else voice_b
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


def synthesize_podcast_audio(
    script: dict[str, Any],
    out_mp3: Path,
    *,
    language: str = "zh",
    provider: str = "auto",
) -> tuple[Path, str]:
    """Synthesize a dual-host MP3 audio review with 5-tier TTS priority:
    MiniMax speech-02-hd -> SiliconFlow CosyVoice2 / OpenAI TTS -> edge-tts -> Kokoro v1.1 offline -> macOS say.
    """
    load_dotenv_file()
    voices = VOICE_PAIRS.get(language, VOICE_PAIRS["en"])
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    backend_used = ""
    chosen = (provider or os.getenv("TTS_PROVIDER") or "auto").strip().lower()

    def _allowed(name: str) -> bool:
        return chosen == "auto" or chosen == name or (chosen in ("siliconflow", "openai") and name == "openai")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        clips: list[Path] = []
        errors: list[str] = []

        # Tier 1: MiniMax Speech-02-HD (studio-grade Chinese/bilingual podcast quality)
        if not clips and _allowed("minimax"):
            try:
                clips = _render_minimax_tts_clips(script["turns"], tmp, language)
                backend_used = f"minimax ({os.getenv('MINIMAX_TTS_MODEL', 'speech-02-hd')})"
            except Exception as exc:
                errors.append(f"minimax: {exc}")

        # Tier 2: SiliconFlow CosyVoice2 / Fish Speech or OpenAI gpt-4o-mini-tts
        if not clips and _allowed("openai"):
            try:
                clips = _render_openai_tts_clips(script["turns"], tmp)
                backend_used = f"cloud-tts ({os.getenv('TTS_MODEL') or 'CosyVoice2'})"
            except Exception as exc:
                errors.append(f"cloud-tts: {exc}")

        # Tier 3: edge-tts (Microsoft free neural voices, Python 3.10-3.14)
        if not clips and _allowed("edge"):
            try:
                import edge_tts  # noqa: F401
                clips = asyncio.run(_render_edge_tts_clips(script["turns"], tmp, voices))
                backend_used = "edge-tts"
            except Exception as exc:
                errors.append(f"edge-tts: {exc}")

        # Tier 4: sherpa-onnx Kokoro v1.1 offline neural TTS (103 natural voices, Python 3.10-3.15)
        if not clips and _allowed("kokoro"):
            try:
                clips = _render_kokoro_tts_clips(script["turns"], tmp, language)
                backend_used = "sherpa-onnx-kokoro-v1.1 (offline neural)"
            except Exception as exc:
                errors.append(f"kokoro-tts: {exc}")

        # Tier 5: macOS native offline `say` (last resort)
        if not clips and _allowed("say"):
            try:
                clips = _render_macos_say_clips(script["turns"], tmp, language)
                backend_used = "macos-say (offline)"
            except Exception as exc:
                errors.append(f"macos-say: {exc}")

        if not clips:
            raise RuntimeError(
                "No TTS backend succeeded:\n"
                + "\n".join(f"  - {e}" for e in errors)
                + "\nFix: configure MINIMAX_API_KEY (best Chinese podcast) or SiliconFlow TTS_API_KEY + TTS_MODEL=FunAudioLLM/CosyVoice2-0.5B in .env, or use --script-only."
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
    provider: str = "auto",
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
        mp3, tts_backend = synthesize_podcast_audio(script, out_dir / f"{slug}_podcast.mp3", language=language, provider=provider)
        audio_path = str(mp3)

    return {
        "title": script["title"],
        "turns_count": len(script["turns"]),
        "script_markdown": str(md_path),
        "script_json": str(json_path),
        "audio_mp3": audio_path,
        "tts_backend": tts_backend,
    }

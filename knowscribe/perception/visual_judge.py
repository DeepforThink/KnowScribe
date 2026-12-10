"""Vision LLM (VLM) keyframe selector and verifier for non-slide videos."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

from openai import OpenAI
from PIL import Image

from knowscribe.perception.keyframe_extractor import extract_best_frame_at


def _encode_png_data_url(img_path: Path) -> str:
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _image_orientation(img_path: Path) -> tuple[str, int, int]:
    with Image.open(img_path) as im:
        w, h = im.size
    return ("vertical" if h > w else "horizontal"), w, h


def judge_keyframe_with_vlm(
    img_path: Path,
    *,
    visual_goal: str,
    domain_targets: list[str],
    client: OpenAI | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Ask an OpenAI-compatible Vision LLM whether an extracted frame is crisp and informative."""
    orient, w, h = _image_orientation(img_path)
    api_key = os.getenv("VLM_API_KEY") or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("VLM_BASE_URL") or os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
    vlm_model = model or os.getenv("VLM_MODEL") or os.getenv("LLM_MODEL", "gemini-2.5-flash")

    if client is None:
        if not api_key:
            raise RuntimeError("Missing VLM_API_KEY / LLM_API_KEY for visual frame verification.")
        client = OpenAI(api_key=api_key, base_url=base_url)

    prompt = f"""Inspect this video keyframe ({w}x{h}, {orient}) for a study note.
Intended visual goal: {visual_goal}
Domain visual priorities: {json.dumps(domain_targets, ensure_ascii=False)}

Reject the frame (`keep: false`) if it is:
- a pure talking head with no exercise demonstration, diagram, chart, or visual cue
- motion-blurred, mid-transition, black/blank, or an ad/promo screen

Return STRICT JSON:
{{
  "keep": true or false,
  "score": 1 to 10,
  "reason": "brief reason",
  "caption_zh": "concise 1-sentence Chinese description of what is visibly shown (no speaker name)",
  "retry_offset_sec": null or integer (-5 to 5) suggesting where a clearer frame likely is if keep=false
}}"""

    resp = client.chat.completions.create(
        model=vlm_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": _encode_png_data_url(img_path)}},
                ],
            }
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    verdict = json.loads(resp.choices[0].message.content)
    verdict.update({"orientation": orient, "width": w, "height": h})
    return verdict


def extract_and_verify_keyframe(
    video_path: Path,
    *,
    timestamp_sec: float,
    out_png: Path,
    visual_goal: str,
    domain_targets: list[str],
    client: OpenAI | None = None,
    model: str | None = None,
    use_vlm: bool = True,
    max_retries: int = 1,
) -> dict[str, Any] | None:
    """Extract sharpest frame at `timestamp_sec`, optionally verify with VLM, and retry once on offset."""
    current_ts = max(0.0, float(timestamp_sec))
    for attempt in range(max_retries + 1):
        extract_best_frame_at(video_path, current_ts, out_png, window_sec=2.0, samples=5)
        orient, w, h = _image_orientation(out_png)
        if not use_vlm:
            return {
                "path": out_png,
                "timestamp_sec": int(round(current_ts)),
                "orientation": orient,
                "width": w,
                "height": h,
                "caption_zh": visual_goal,
                "verified_by_vlm": False,
            }
        verdict = judge_keyframe_with_vlm(
            out_png,
            visual_goal=visual_goal,
            domain_targets=domain_targets,
            client=client,
            model=model,
        )
        if verdict.get("keep"):
            return {
                "path": out_png,
                "timestamp_sec": int(round(current_ts)),
                "orientation": orient,
                "width": w,
                "height": h,
                "caption_zh": str(verdict.get("caption_zh") or visual_goal),
                "score": verdict.get("score", 7),
                "verified_by_vlm": True,
            }
        offset = verdict.get("retry_offset_sec")
        if attempt < max_retries and isinstance(offset, (int, float)) and offset != 0:
            current_ts = max(0.0, current_ts + float(offset))
            continue
        break

    if out_png.exists():
        out_png.unlink()
    return None

"""
Course Website Crawler
----------------------
Discovers official lecture slides (PDF), discussion sections, homeworks,
textbook references, and video playlists from a course webpage before touching
any video stream.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup


def crawl_course_page(url: str, html_path: Path | None = None) -> dict[str, Any]:
    """Parse an official course webpage and return a structured resource manifest."""
    if html_path and html_path.exists():
        html = html_path.read_text(encoding="utf-8", errors="ignore")
    else:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        html = resp.text

    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else url

    slides: list[dict[str, str]] = []
    videos: list[dict[str, str]] = []
    homeworks: list[dict[str, str]] = []
    readings: list[dict[str, str]] = []
    seen: set[str] = set()

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith(("#", "mailto:", "javascript:")):
            continue
        full_url = urljoin(url, href)
        label = " ".join(a.get_text(" ", strip=True).split()) or Path(href).name
        key = f"{full_url}|{label}"
        if key in seen:
            continue
        seen.add(key)

        low_url, low_lbl = full_url.lower(), label.lower()
        if any(dom in low_url for dom in ("youtube.com", "youtu.be", "bilibili.com")):
            videos.append({"title": label, "url": full_url})
        elif low_url.endswith(".pdf"):
            if "hw" in low_url or "homework" in low_url or "homework" in low_lbl:
                homeworks.append({"title": label, "url": full_url})
            elif "slide" in low_url or "lec" in low_url or "lecture" in low_lbl:
                slides.append({"title": label, "url": full_url})
            else:
                readings.append({"title": label, "url": full_url})

    syllabus_items: list[str] = []
    seen_items: set[str] = set()
    for li in soup.find_all("li"):
        text = " ".join(li.get_text(" ", strip=True).split())
        if re.match(r"^(Lecture|Lec|Week|Module)\s+\d+", text, re.IGNORECASE) and text not in seen_items:
            seen_items.add(text)
            syllabus_items.append(text)

    return {
        "course_url": url,
        "course_title": title,
        "slides": slides,
        "videos": videos,
        "homeworks": homeworks,
        "readings": readings,
        "syllabus_items": syllabus_items,
    }


def save_manifest(manifest: dict[str, Any], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path

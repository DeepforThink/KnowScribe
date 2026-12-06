"""PDF slide text extraction and high-DPI PNG rendering via pypdf + pypdfium2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pypdf
import pypdfium2 as pdfium


def extract_pdf_slides(
    pdf_path: Path,
    out_json: Path,
    render_dir: Path | None = None,
    pages: list[int] | None = None,
    scale: float = 1.8,
) -> list[dict[str, Any]]:
    reader = pypdf.PdfReader(str(pdf_path))
    slides_data: list[dict[str, Any]] = [
        {"page": idx, "text": (page.extract_text() or "").strip()}
        for idx, page in enumerate(reader.pages, start=1)
    ]

    if render_dir is not None:
        render_dir.mkdir(parents=True, exist_ok=True)
        doc = pdfium.PdfDocument(str(pdf_path))
        target_pages = pages if pages else list(range(1, len(doc) + 1))
        for page_num in target_pages:
            if 1 <= page_num <= len(doc):
                bitmap = doc[page_num - 1].render(scale=scale)
                img_name = f"slide_{page_num:02d}.png"
                bitmap.to_pil().save(str(render_dir / img_name))
                slides_data[page_num - 1]["image"] = img_name

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(slides_data, indent=2, ensure_ascii=False), encoding="utf-8")
    return slides_data

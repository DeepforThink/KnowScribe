"""Cross-lecture Course Memory (unified notation table, concept index, and overview generation)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_course_memory(memory_path: Path) -> dict[str, Any]:
    if memory_path.exists():
        return json.loads(memory_path.read_text(encoding="utf-8"))
    return {
        "course_name": "",
        "course_url": "",
        "notation_table": {},
        "completed_lectures": [],
        "open_questions": [],
    }


def update_course_memory(
    memory_path: Path,
    *,
    lecture_file: str,
    lecture_title: str,
    motivation: str,
    new_notations: dict[str, str] | None = None,
    open_questions: list[str] | None = None,
) -> dict[str, Any]:
    memory = load_course_memory(memory_path)
    if new_notations:
        memory.setdefault("notation_table", {}).update(new_notations)

    lectures = memory.setdefault("completed_lectures", [])
    existing = next((item for item in lectures if item.get("file") == lecture_file), None)
    entry = {"file": lecture_file, "title": lecture_title, "motivation": motivation}
    if existing:
        existing.update(entry)
    else:
        lectures.append(entry)

    if open_questions is not None:
        memory["open_questions"] = open_questions

    memory_path.parent.mkdir(parents=True, exist_ok=True)
    memory_path.write_text(json.dumps(memory, indent=2, ensure_ascii=False), encoding="utf-8")
    return memory

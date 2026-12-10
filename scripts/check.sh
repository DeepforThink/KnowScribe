#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
PYTHON="${ROOT_DIR}/.venv/bin/python"
if [ ! -x "$PYTHON" ]; then
  PYTHON="python3"
fi

echo "[1/4] CLI version check"
"$PYTHON" -m knowscribe.cli --version

echo "[2/4] Unit tests"
"$PYTHON" -m unittest discover -s tests -v

echo "[3/4] KnowledgeVault integrity audit"
"$PYTHON" -c '
import pathlib, re, sys
vault = pathlib.Path("KnowledgeVault")
md_files = sorted(p for p in vault.rglob("*.md") if not any(part.startswith(".") for part in p.parts))
used_pngs = set()
errors = []
for md in md_files:
    text = md.read_text(encoding="utf-8")
    body = re.sub(r"^---\n.*?\n---\n", "", text, count=1, flags=re.S)
    for i, line in enumerate(body.splitlines(), 1):
        if re.match(r"^#{1,6}\s+", line) and re.search(r"[\u4e00-\u9fff]", line):
            errors.append(f"CJK heading: {md}:{i}: {line}")
    for raw in re.findall(r"!\[\[([^\]]+)\]\]", body):
        clean = raw.split("|")[0].rstrip("\\").strip()
        img = (md.parent / clean).resolve()
        if not img.is_file():
            errors.append(f"Missing image in {md}: {clean}")
        else:
            used_pngs.add(img)
all_pngs = {p.resolve() for p in vault.rglob("*.png") if not any(part.startswith(".") for part in p.parts)}
for orphan in sorted(all_pngs - used_pngs):
    errors.append(f"Orphan PNG: {orphan}")
print(f"Audited {len(md_files)} notes, {len(all_pngs)} PNGs, {len(errors)} errors")
if errors:
    for e in errors[:20]:
        print("  [ERR]", e)
    sys.exit(1)
'

echo "[4/4] Whole-vault LLM-Wiki lint"
"$PYTHON" -m knowscribe.cli lint KnowledgeVault

#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKILL_SRC="$ROOT_DIR/skills/knowscribe/SKILL.md"

if [ ! -f "$SKILL_SRC" ]; then
  echo "Error: $SKILL_SRC not found."
  exit 1
fi

installed=0

# 1. Antigravity global skills directory
AGY_DIR="$HOME/.gemini/antigravity/skills/knowscribe"
if [ -d "$HOME/.gemini/antigravity" ]; then
  mkdir -p "$AGY_DIR"
  cp "$SKILL_SRC" "$AGY_DIR/SKILL.md"
  echo "[OK] Installed KnowScribe Skill for Antigravity -> $AGY_DIR/SKILL.md"
  installed=$((installed + 1))
fi

# 2. Claude Code global skills directory
CLAUDE_DIR="$HOME/.claude/skills/knowscribe"
if [ -d "$HOME/.claude" ]; then
  mkdir -p "$CLAUDE_DIR"
  cp "$SKILL_SRC" "$CLAUDE_DIR/SKILL.md"
  echo "[OK] Installed KnowScribe Skill for Claude Code -> $CLAUDE_DIR/SKILL.md"
  installed=$((installed + 1))
fi

# 3. Codex global skills directory
CODEX_DIR="$HOME/.codex/skills/knowscribe"
if [ -d "$HOME/.codex" ]; then
  mkdir -p "$CODEX_DIR"
  cp "$SKILL_SRC" "$CODEX_DIR/SKILL.md"
  echo "[OK] Installed KnowScribe Skill for Codex -> $CODEX_DIR/SKILL.md"
  installed=$((installed + 1))
fi

if [ "$installed" -eq 0 ]; then
  echo "No global agent directory detected (~/.gemini/antigravity, ~/.claude, ~/.codex)."
  echo "Copy $SKILL_SRC into your preferred agent's skills/rules directory manually."
else
  echo "Installed KnowScribe Skill into $installed agent environment(s)."
fi

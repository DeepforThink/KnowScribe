"""Automated quality checks for KnowScribe notes."""

from knowscribe.quality.auditor import audit_note
from knowscribe.quality.linter import lint_vault

__all__ = ["audit_note", "lint_vault"]

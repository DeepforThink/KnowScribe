# Contributing to KnowScribe

Welcome! One of the highest-impact ways to contribute to **KnowScribe** is adding or refining **Domain Profiles** in `profiles/*.yaml`.

## How to Contribute a New Domain Profile

Different disciplines have completely different "essences" and visual anchors:
- Math / AI theory needs zero-skip derivations, notation consistency, and subtle assumption remarks.
- Fitness coaching needs biomechanical moment arms, joint cues, and right-vs-wrong form frame comparisons.
- Music theory needs staff notation / keyboard visuals paired with Roman numeral harmonic function and ear tension/resolution.
- Finance needs causal transmission chains separated cleanly into facts, mechanisms, and invalidation boundaries.

To add a new domain (e.g., `economics_policy.yaml`, `psychology_behavioral.yaml`, `chess_strategy.yaml`):
1. Copy any existing file in `profiles/`.
2. Define `visual_extraction.priority_targets` (what the model should look for in slides or video frames).
3. Define `writing_rules` — remember our **Human-Flow / Anti-Template** principle: avoid forcing rigid boxed checklists on every subsection; describe what subtleties and beginner traps must never be skipped.
4. Run `pytest` / `python -m unittest` to verify schema validity and submit a Pull Request!

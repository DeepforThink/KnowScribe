"""Cross-note Knowledge Relationship Graph generator (Mermaid, Obsidian JSON Canvas 1.0, and Interactive HTML)."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from knowscribe.exporters.converters import (
    WIKILINK_RE,
    collect_markdown_files,
    parse_frontmatter,
    split_obsidian_target,
)
from knowscribe.utils import load_template

GENERIC_TAGS = {
    "knowscribe",
    "fitness",
    "biomechanics",
    "anatomy",
    "reinforcement-learning",
    "midterm-review",
    "index",
    "moc",
    "home",
    "cs285",
    "deep-rl",
    "tan-chengyi",
    "haoren-songsong",
}

TAG_TOKEN_STOPWORDS = {
    "training", "mechanics", "biomechanics", "mastery", "complete", "handbook", "beginner",
    "core", "principles", "overview", "summary", "guide", "system", "series", "part",
    "introduction", "advanced", "basics", "practical", "execution", "programming", "session",
    "common", "methods", "protocol", "models", "theory", "problems", "review", "blueprint",
    "foundational", "functional", "fitness", "anatomy", "masterclass", "source", "video",
    "learning", "policy", "function", "value", "model", "based", "multi", "task", "deep",
    "single", "double", "first", "second", "third", "four", "three", "five", "over", "under",
    "special", "general", "logic", "splits", "split", "rehab", "posture", "exercise",
}

CANVAS_COLORS = ("4", "5", "6", "2", "3", "1")  # Obsidian Canvas built-in palette (green, cyan, purple, orange, yellow, red)


def sanitize_mermaid_label(text: str, max_len: int = 44) -> str:
    """Escape quotes and brackets so Mermaid node/edge labels always render cleanly."""
    clean = re.sub(r"[\r\n]+", " ", str(text)).strip()
    clean = clean.replace('"', "'").replace("`", "")
    if len(clean) > max_len:
        clean = clean[: max_len - 1].rstrip() + "…"
    return clean


def _infer_group(md_path: Path, meta: dict[str, Any], root: Path) -> str:
    if meta.get("module"):
        mod = str(meta["module"]).strip()
        m_mod = re.match(r"^(Module\s+[IVX]+|\bModule\s+\d+)", mod, re.I)
        if m_mod:
            return m_mod.group(1)
        return mod
    rel = md_path.relative_to(root)
    if len(rel.parts) > 1:
        return rel.parts[0].replace("-", " ").replace("_", " ")
    stem = md_path.stem
    m = re.match(r"^(\d+)_", stem)
    if m:
        num = int(m.group(1))
        if num == 0:
            return "Overview"
        if num <= 4:
            return "Foundations"
        if num <= 10:
            return "Core Methods"
        if num <= 18:
            return "Advanced Topics"
        return "Frontier & Synthesis"
    return "Notes"


def _compact_node_label(title: str) -> str:
    # Drop verbose subtitle after em-dash when a crisp main title exists
    main = title.split(" — ", 1)[0].strip() if " — " in title else title
    return sanitize_mermaid_label(main, max_len=36)


def _extract_domain_concepts(tags: list[str], body: str) -> list[str]:
    """Extract high-signal domain concept keys strictly from curated frontmatter tags (clean fallback if empty)."""
    concepts: set[str] = set()
    for raw_tag in tags:
        t = raw_tag.strip().lower()
        if not t or t in GENERIC_TAGS:
            continue
        concepts.add(t)
        # Also allow matching compound tag roots (e.g., shoulder-training <-> shoulder-impingement)
        for part in re.split(r"[-_\s]+", t):
            if len(part) >= 4 and part not in TAG_TOKEN_STOPWORDS and part not in GENERIC_TAGS:
                concepts.add(part)
    if concepts:
        return sorted(concepts)
    # Fallback only if note has no specific frontmatter tags at all
    for line in body.splitlines():
        if re.match(r"^##\s+", line.strip()):
            for w in re.findall(r"[a-zA-Z]{5,}", line.lower()):
                if w not in TAG_TOKEN_STOPWORDS and w not in GENERIC_TAGS:
                    concepts.add(w)
    return sorted(concepts)


def _extract_h2_concepts(body: str, limit: int = 5) -> list[str]:
    headings: list[str] = []
    for line in body.splitlines():
        m = re.match(r"^##\s+(.+)$", line.strip())
        if m:
            title = m.group(1).strip()
            if not any(k in title.lower() for k in ("source video", "index", "roadmap", "overview", "graph")):
                headings.append(title)
        if len(headings) >= limit:
            break
    return headings


def build_knowledge_graph(source_dir: Path) -> dict[str, Any]:
    """Scan Markdown notes under `source_dir` and build a typed node/edge knowledge graph."""
    root = source_dir.parent if source_dir.is_file() else source_dir
    all_mds = [p for p in collect_markdown_files(source_dir) if p.stem != "00_Knowledge_Graph"]

    nodes: list[dict[str, Any]] = []
    by_stem: dict[str, dict[str, Any]] = {}
    by_rel_no_ext: dict[str, dict[str, Any]] = {}

    for idx, md in enumerate(all_mds):
        raw = md.read_text(encoding="utf-8")
        meta, body = parse_frontmatter(raw)
        rel_path = str(md.relative_to(root)).replace("\\", "/")
        rel_no_ext = rel_path[:-3] if rel_path.endswith(".md") else rel_path
        title = str(meta.get("title") or md.stem.replace("_", " "))
        tags = [str(t).strip().lower() for t in (meta.get("tags") or []) if str(t).strip()]
        is_index = md.stem.startswith("00_") or "index" in tags or "moc" in tags
        group = _infer_group(md, meta, root)
        node = {
            "id": f"N{idx:02d}",
            "stem": md.stem,
            "rel_path": rel_path,
            "title": title,
            "short_label": _compact_node_label(title),
            "group": group,
            "is_index": is_index,
            "tags": tags,
            "specific_tags": _extract_domain_concepts(tags, body),
            "concepts": _extract_h2_concepts(body, limit=4),
            "raw_body": body,
        }
        nodes.append(node)
        by_stem[md.stem] = node
        by_rel_no_ext[rel_no_ext] = node

    edges: list[dict[str, str]] = []
    seen_pairs: set[tuple[str, str, str]] = set()

    def _add_edge(src: str, dst: str, kind: str, label: str = "") -> None:
        if src == dst or (src, dst, kind) in seen_pairs:
            return
        seen_pairs.add((src, dst, kind))
        edges.append({"source": src, "target": dst, "kind": kind, "label": label})

    # 1. Explicit Obsidian [[wikilinks]] between non-index notes (and index -> note only if no sequence)
    for node in nodes:
        if node["is_index"]:
            continue
        for m in WIKILINK_RE.finditer(node["raw_body"]):
            target, _ = split_obsidian_target(m.group(1))
            clean = target.split("#", 1)[0].strip()
            if clean.endswith(".md"):
                clean = clean[:-3]
            dst_node = by_rel_no_ext.get(clean) or by_stem.get(Path(clean).name)
            if dst_node and not dst_node["is_index"]:
                _add_edge(node["id"], dst_node["id"], "reference", "links to")

    # 2. Numbered curriculum sequence edges (01 -> 02 -> 03...) within each folder
    by_folder: dict[str, list[dict[str, Any]]] = {}
    for node in nodes:
        if node["is_index"]:
            continue
        folder = str(Path(node["rel_path"]).parent)
        by_folder.setdefault(folder, []).append(node)

    for folder_nodes in by_folder.values():
        numbered = []
        for n in folder_nodes:
            m = re.match(r"^(\d+)_", n["stem"])
            if m and int(m.group(1)) > 0:
                numbered.append((int(m.group(1)), n))
        numbered.sort(key=lambda x: x[0])
        for (_, a), (_, b) in zip(numbered, numbered[1:]):
            _add_edge(a["id"], b["id"], "sequence", "next")

    # 3. Semantic shared-concept edges (at most 1 strongest cross-link per note, preferring exact tags & cross-group links)
    content_nodes = [n for n in nodes if not n["is_index"]]
    existing_undirected = {(e["source"], e["target"]) for e in edges} | {(e["target"], e["source"]) for e in edges}
    for i, a in enumerate(content_nodes):
        a_exact = {t for t in a["tags"] if t not in GENERIC_TAGS}
        a_all = set(a["specific_tags"])
        if not a_all:
            continue
        scored: list[tuple[int, int, dict[str, Any], list[str]]] = []
        for j, b in enumerate(content_nodes):
            if j <= i or (a["id"], b["id"]) in existing_undirected:
                continue
            b_exact = {t for t in b["tags"] if t not in GENERIC_TAGS}
            exact_shared = sorted(a_exact & b_exact)
            if exact_shared:
                cross_bonus = 1 if a["group"] != b["group"] else 0
                scored.append((cross_bonus, len(exact_shared) * 10, b, exact_shared))
            else:
                stem_shared = sorted(a_all & set(b["specific_tags"]))
                if stem_shared and a["group"] != b["group"]:
                    scored.append((1, len(stem_shared), b, stem_shared))
        scored.sort(key=lambda x: (-x[0], -x[1], x[2]["id"]))
        for _, _, b, shared in scored[:1]:
            _add_edge(a["id"], b["id"], "shared_concept", ", ".join(shared[:2]))
            existing_undirected.add((a["id"], b["id"]))
            existing_undirected.add((b["id"], a["id"]))

    # Strip raw_body before returning serializable graph data
    clean_nodes = [{k: v for k, v in n.items() if k != "raw_body"} for n in nodes]
    return {
        "root_name": root.name.replace("-", " ").replace("_", " "),
        "node_count": len(clean_nodes),
        "edge_count": len(edges),
        "nodes": clean_nodes,
        "edges": edges,
    }


def render_graph_markdown(graph: dict[str, Any]) -> str:
    """Render a clean Obsidian/GitHub/Notion-compatible Markdown page with Mermaid relationship graph."""
    nodes = [n for n in graph["nodes"] if not n["is_index"]]
    edges = graph["edges"]
    node_ids = {n["id"] for n in nodes}

    groups: dict[str, list[dict[str, Any]]] = {}
    for n in nodes:
        groups.setdefault(n["group"], []).append(n)

    mermaid_lines = ["```mermaid", "flowchart LR"]
    for g_idx, (group_name, g_nodes) in enumerate(groups.items()):
        safe_g = sanitize_mermaid_label(group_name, max_len=36)
        mermaid_lines.append(f'    subgraph G{g_idx}["{safe_g}"]')
        for n in g_nodes:
            mermaid_lines.append(f'        {n["id"]}["{n["short_label"]}"]')
        mermaid_lines.append("    end")

    for e in edges:
        if e["source"] not in node_ids or e["target"] not in node_ids:
            continue
        if e["kind"] == "sequence":
            mermaid_lines.append(f'    {e["source"]} --> {e["target"]}')
        elif e["kind"] == "reference":
            mermaid_lines.append(f'    {e["source"]} ==> {e["target"]}')
        else:
            lbl = sanitize_mermaid_label(e.get("label", ""), max_len=24)
            if lbl:
                mermaid_lines.append(f'    {e["source"]} -. "{lbl}" .- {e["target"]}')
            else:
                mermaid_lines.append(f'    {e["source"]} -.-> {e["target"]}')
    mermaid_lines.append("```")

    table_rows = [
        "| Node | Note | Group | Core Topics |",
        "| :---: | :--- | :--- | :--- |",
    ]
    for n in nodes:
        rel_link = n["rel_path"][:-3] if n["rel_path"].endswith(".md") else n["rel_path"]
        concepts = " · ".join(n["concepts"][:3]) or "—"
        table_rows.append(f'| `{n["id"]}` | [[{rel_link}\\|{n["title"]}]] | {n["group"]} | {concepts} |')

    title = f"{graph['root_name']} Knowledge Relationship Graph"
    return (
        f"---\n"
        f'title: "{title}"\n'
        f"tags:\n"
        f"  - knowscribe\n"
        f"  - knowledge-graph\n"
        f"  - moc\n"
        f"---\n\n"
        f"# {title}\n\n"
        f"Auto-generated cross-note knowledge graph (**{len(nodes)} notes**, **{len(edges)} relationships**). "
        f"Solid arrows (`-->`) denote curriculum order, bold arrows (`==>`) denote explicit cross-references, "
        f"and dashed links (`-.-`) connect notes sharing core domain concepts. "
        f"In Obsidian, open [[00_Knowledge_Graph.canvas]] for the draggable visual whiteboard.\n\n"
        f"## Concept & Curriculum Graph\n\n"
        + "\n".join(mermaid_lines)
        + "\n\n## Node Directory\n\n"
        + "\n".join(table_rows)
        + "\n"
    )


def render_obsidian_canvas(
    graph: dict[str, Any],
    *,
    path_prefix: str = "",
    card_mode: str = "text",
) -> dict[str, Any]:
    """Generate an Obsidian JSON Canvas 1.0 whiteboard.

    Default `card_mode="text"` emits rich concept cards with clickable `[[stem|Title]]` wikilinks
    that resolve universally regardless of which parent directory is opened as the Obsidian vault.
    Set `card_mode="file"` to emit raw file-embed nodes bound to `path_prefix/rel_path`.
    """
    content_nodes = [n for n in graph["nodes"] if not n["is_index"]]
    groups: dict[str, list[dict[str, Any]]] = {}
    for n in content_nodes:
        groups.setdefault(n["group"], []).append(n)

    canvas_nodes: list[dict[str, Any]] = []
    node_id_map: dict[str, str] = {}
    card_centers: dict[str, tuple[float, float]] = {}

    card_w, card_h = 360, 175
    gap_x, gap_y = 84, 58
    pad = 44
    group_gap = 190
    cur_x = 0

    for g_idx, (group_name, g_nodes) in enumerate(groups.items()):
        color = CANVAS_COLORS[g_idx % len(CANVAS_COLORS)]
        cols = 2 if len(g_nodes) > 5 else 1
        rows = (len(g_nodes) + cols - 1) // cols
        group_w = cols * card_w + (cols - 1) * gap_x + pad * 2
        group_h = rows * card_h + (rows - 1) * gap_y + pad * 2 + 36

        canvas_nodes.append(
            {
                "id": f"group_{g_idx}",
                "type": "group",
                "x": cur_x,
                "y": 0,
                "width": group_w,
                "height": group_h,
                "color": color,
                "label": group_name,
            }
        )

        for idx, n in enumerate(g_nodes):
            r, c = divmod(idx, cols)
            nx = cur_x + pad + c * (card_w + gap_x)
            ny = pad + 36 + r * (card_h + gap_y)
            cid = f"card_{n['id']}"
            node_id_map[n["id"]] = cid
            card_centers[n["id"]] = (nx + card_w / 2.0, ny + card_h / 2.0)

            if card_mode == "file":
                file_ref = f"{path_prefix}/{n['rel_path']}".lstrip("/") if path_prefix else n["rel_path"]
                canvas_nodes.append(
                    {
                        "id": cid,
                        "type": "file",
                        "file": file_ref,
                        "x": nx,
                        "y": ny,
                        "width": card_w,
                        "height": card_h,
                        "color": color,
                    }
                )
            else:
                bullets = "\n".join(f"- {c_title}" for c_title in (n.get("concepts") or [])[:3])
                card_text = f"### [[{n['stem']}|{n['short_label']}]]"
                if bullets:
                    card_text += f"\n{bullets}"
                canvas_nodes.append(
                    {
                        "id": cid,
                        "type": "text",
                        "text": card_text,
                        "x": nx,
                        "y": ny,
                        "width": card_w,
                        "height": card_h,
                        "color": color,
                    }
                )

        cur_x += group_w + group_gap

    canvas_edges: list[dict[str, Any]] = []
    for idx, e in enumerate(graph["edges"]):
        src = node_id_map.get(e["source"])
        dst = node_id_map.get(e["target"])
        if not src or not dst:
            continue
        sx, sy = card_centers[e["source"]]
        dx, dy = card_centers[e["target"]]
        delta_x, delta_y = dx - sx, dy - sy
        if abs(delta_x) > 80:
            from_side, to_side = ("right", "left") if delta_x > 0 else ("left", "right")
        elif abs(delta_y) > card_h + gap_y + 40:
            # Non-adjacent cards in the same column: arc cleanly outside the right margin
            from_side, to_side = "right", "right"
        else:
            from_side, to_side = ("bottom", "top") if delta_y >= 0 else ("top", "bottom")

        edge_obj: dict[str, Any] = {
            "id": f"edge_{idx}",
            "fromNode": src,
            "toNode": dst,
            "fromSide": from_side,
            "toSide": to_side,
        }
        if e["kind"] == "shared_concept" and e.get("label"):
            edge_obj["label"] = e["label"]
            edge_obj["color"] = "5"
        elif e["kind"] == "reference":
            edge_obj["color"] = "4"
        canvas_edges.append(edge_obj)

    return {"nodes": canvas_nodes, "edges": canvas_edges}


def render_graph_html(graph: dict[str, Any]) -> str:
    """Render a zero-CDN standalone interactive force-directed HTML graph."""
    title = f"{graph['root_name']} Knowledge Graph"
    safe_json = json.dumps(graph, ensure_ascii=False).replace("</script>", "<\\/script>")
    return (
        load_template("graph.html")
        .replace("__TITLE__", html.escape(title))
        .replace("__GRAPH_JSON__", safe_json)
    )


def export_to_knowledge_graph(
    source: Path,
    out_dir: Path,
    *,
    write_html: bool = True,
    canvas_path_prefix: str = "",
) -> dict[str, Any]:
    """Generate `00_Knowledge_Graph.md`, `00_Knowledge_Graph.canvas`, and optional `knowledge_graph.html`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    graph = build_knowledge_graph(source)

    md_out = out_dir / "00_Knowledge_Graph.md"
    canvas_out = out_dir / "00_Knowledge_Graph.canvas"
    md_out.write_text(render_graph_markdown(graph), encoding="utf-8")
    canvas_out.write_text(
        json.dumps(render_obsidian_canvas(graph, path_prefix=canvas_path_prefix), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    result: dict[str, Any] = {
        "target": "graph",
        "out_dir": str(out_dir),
        "markdown_file": str(md_out),
        "canvas_file": str(canvas_out),
        "node_count": graph["node_count"],
        "edge_count": graph["edge_count"],
    }
    if write_html:
        html_out = out_dir / "knowledge_graph.html"
        html_out.write_text(render_graph_html(graph), encoding="utf-8")
        result["html_file"] = str(html_out)
    return result

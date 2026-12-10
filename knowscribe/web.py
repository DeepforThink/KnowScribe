"""
KnowScribe Web Studio (Zero-Dependency Local / Docker / Cloud Web UI)
---------------------------------------------------------------------
Launch with:
    knowscribe serve --vault ./KnowledgeVault --port 8765

Features:
  - Vault Explorer & live stats (notes, visuals, 12 domain profiles)
  - 1-Click Multi-App Exporter -> downloads ready-to-import ZIP for
    Notion, Logseq, SiYuan (思源笔记), Yuque/Feishu/GitHub, Anki TSV, Mindmap, or ALL
  - 12 Domain Profiles & 4 Synthesis Modes browser
  - Live Course URL Crawler (discovers slides, homeworks & videos)
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import urllib.parse
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import yaml

from knowscribe import __version__
from knowscribe.exporters import SUPPORTED_TARGETS, build_knowledge_graph, export_vault
from knowscribe.exporters.graph import render_graph_html
from knowscribe.ingestors.course_crawler import crawl_course_page
from knowscribe.synthesis.note_writer import SYNTHESIS_MODES

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>KnowScribe Web Studio</title>
  <style>
    :root {
      --bg: #0b0f17; --panel: #121926; --panel2: #192234; --border: #263248;
      --text: #e6edf7; --muted: #93a4bd; --accent: #6366f1; --accent2: #10b981; --warn: #f59e0b;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); }
    header { padding: 18px 28px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; background: var(--panel); }
    header h1 { margin: 0; font-size: 20px; display: flex; align-items: center; gap: 10px; }
    .badge { font-size: 12px; padding: 3px 8px; border-radius: 999px; background: rgba(99,102,241,0.18); color: #a5b4fc; border: 1px solid rgba(99,102,241,0.4); }
    .stats { display: flex; gap: 14px; font-size: 13px; color: var(--muted); }
    .stats strong { color: var(--text); }
    main { max-width: 1180px; margin: 24px auto; padding: 0 20px 60px; }
    .tabs { display: flex; gap: 8px; margin-bottom: 20px; flex-wrap: wrap; }
    .tab { padding: 9px 16px; border-radius: 8px; border: 1px solid var(--border); background: var(--panel); color: var(--muted); cursor: pointer; font-weight: 600; font-size: 14px; }
    .tab.active { background: var(--accent); color: #fff; border-color: var(--accent); }
    .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 20px; margin-bottom: 18px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; }
    label { display: block; font-size: 13px; color: var(--muted); margin-bottom: 6px; }
    select, input { width: 100%; padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border); background: var(--panel2); color: var(--text); font-size: 14px; }
    button.primary { background: var(--accent); color: #fff; border: none; padding: 11px 20px; border-radius: 8px; font-weight: 600; cursor: pointer; font-size: 14px; }
    button.primary:hover { filter: brightness(1.1); }
    .hidden { display: none; }
    .pill { display: inline-block; padding: 2px 8px; font-size: 12px; border-radius: 6px; background: var(--panel2); border: 1px solid var(--border); color: var(--muted); margin-right: 6px; margin-bottom: 4px; }
    .note-list { max-height: 520px; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; }
    .note-item { padding: 10px 14px; border-bottom: 1px solid var(--border); cursor: pointer; font-size: 13px; }
    .note-item:hover { background: var(--panel2); }
    pre { background: #080c12; border: 1px solid var(--border); border-radius: 8px; padding: 14px; overflow-x: auto; font-size: 12.5px; line-height: 1.55; white-space: pre-wrap; max-height: 520px; overflow-y: auto; }
    .split { display: grid; grid-template-columns: 320px 1fr; gap: 16px; }
    @media (max-width: 820px) { .split { grid-template-columns: 1fr; } }
    .status-ok { color: var(--accent2); font-size: 13px; margin-top: 10px; }
    .status-err { color: #f87171; font-size: 13px; margin-top: 10px; }
  </style>
</head>
<body>
  <header>
    <h1>KnowScribe Web Studio <span class="badge">v__VERSION__</span></h1>
    <div class="stats" id="stats">Loading vault...</div>
  </header>
  <main>
    <div class="tabs">
      <button class="tab active" onclick="showTab('export', this)">1. Multi-App Export</button>
      <button class="tab" onclick="showTab('vault', this)">2. Vault Explorer</button>
      <button class="tab" onclick="showTab('profiles', this)">3. Domain Profiles (12)</button>
      <button class="tab" onclick="showTab('graph', this)">4. Knowledge Graph</button>
      <button class="tab" onclick="showTab('crawl', this)">5. Course URL Crawler</button>
    </div>

    <section id="tab-export" class="card">
      <h2 style="margin-top:0">One-Click Multi-App Export</h2>
      <p style="color:var(--muted);font-size:14px">Convert any KnowScribe Obsidian folder into a ready-to-import ZIP bundle for Notion, Logseq, SiYuan (思源笔记), Yuque / Feishu / GitHub, Anki Flashcards, XMind / Markmap Mind Maps, or ALL formats at once.</p>
      <div class="grid" style="margin:16px 0">
        <div>
          <label for="exp-source">KnowledgeVault Series / Folder</label>
          <select id="exp-source"></select>
        </div>
        <div>
          <label for="exp-target">Target Note / Summary App</label>
          <select id="exp-target">
            <option value="all">ALL Formats (Notion + Logseq + SiYuan + Markdown + Anki + Mindmap)</option>
            <option value="notion">Notion (Import -> Markdown &amp; CSV)</option>
            <option value="logseq">Logseq (pages/ + assets/ Graph)</option>
            <option value="siyuan">SiYuan Note / 思源笔记 (导入 -> Markdown 目录)</option>
            <option value="markdown">Yuque / Feishu / Typora / Joplin (CommonMark)</option>
            <option value="github">GitHub Markdown (with HTML width attributes)</option>
            <option value="anki">Anki Spaced-Repetition Deck (.tsv + MathJax)</option>
            <option value="mindmap">XMind / Markmap Outline + Interactive HTML</option>
            <option value="graph">Knowledge Relationship Graph (Mermaid + Obsidian .canvas + HTML)</option>
          </select>
        </div>
      </div>
      <button class="primary" onclick="runExport()">Export &amp; Download ZIP</button>
      <div id="exp-status"></div>
    </section>

    <section id="tab-vault" class="card hidden">
      <h2 style="margin-top:0">KnowledgeVault Browser</h2>
      <div class="split">
        <div class="note-list" id="note-list"></div>
        <div>
          <div id="note-title" style="font-weight:600;margin-bottom:8px;color:#a5b4fc">Select a note on the left</div>
          <pre id="note-preview">Click any Markdown note to inspect its content, formulas, and clickable video timestamp links.</pre>
        </div>
      </div>
    </section>

    <section id="tab-profiles" class="card hidden">
      <h2 style="margin-top:0">Built-in Domain Profiles &amp; Synthesis Modes</h2>
      <div id="modes-bar" style="margin-bottom:14px"></div>
      <div class="grid" id="profiles-grid"></div>
    </section>

    <section id="tab-graph" class="card hidden">
      <h2 style="margin-top:0">Interactive Knowledge Relationship Graph</h2>
      <div style="display:flex;gap:10px;margin:12px 0;align-items:center">
        <select id="graph-source" style="max-width:420px"></select>
        <button class="primary" onclick="loadGraph()">Render Graph</button>
      </div>
      <iframe id="graph-frame" style="width:100%;height:560px;border:1px solid var(--border);border-radius:8px;background:#0b0f17"></iframe>
    </section>

    <section id="tab-crawl" class="card hidden">
      <h2 style="margin-top:0">Official Course Resource Crawler</h2>
      <p style="color:var(--muted);font-size:14px">Paste any university course webpage URL to automatically discover official PDF slides, discussion sections, homeworks, and lecture videos.</p>
      <div style="display:flex;gap:10px;margin:12px 0">
        <input id="crawl-url" placeholder="https://rail.eecs.berkeley.edu/deeprlcourse-sp26/" />
        <button class="primary" style="white-space:nowrap" onclick="runCrawl()">Discover Resources</button>
      </div>
      <pre id="crawl-out">Crawler output will appear here...</pre>
    </section>
  </main>

  <script>
    function showTab(id, btn) {
      document.querySelectorAll('main > section').forEach(s => s.classList.add('hidden'));
      document.getElementById('tab-' + id).classList.remove('hidden');
      document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
      btn.classList.add('active');
    }

    async function boot() {
      const res = await fetch('/api/info');
      const data = await res.json();
      document.getElementById('stats').innerHTML =
        `<span>Notes: <strong>${data.note_count}</strong></span>` +
        `<span>Visuals: <strong>${data.asset_count}</strong></span>` +
        `<span>Profiles: <strong>${data.profiles.length}</strong></span>`;

      const sel = document.getElementById('exp-source');
      sel.innerHTML = data.folders.map(f => `<option value="${f}">${f || '(Entire KnowledgeVault)'}</option>`).join('');
      const gsel = document.getElementById('graph-source');
      gsel.innerHTML = sel.innerHTML;

      const list = document.getElementById('note-list');
      list.innerHTML = data.notes.map(n =>
        `<div class="note-item" onclick="loadNote('${encodeURIComponent(n)}')">${n}</div>`
      ).join('');

      document.getElementById('modes-bar').innerHTML =
        '<strong>4 Synthesis Modes: </strong>' +
        data.modes.map(m => `<span class="pill">--mode ${m}</span>`).join('');

      document.getElementById('profiles-grid').innerHTML = data.profiles.map(p =>
        `<div class="card" style="margin:0;background:var(--panel2)">` +
        `<div style="font-weight:700;margin-bottom:4px">${p.name}</div>` +
        `<div class="pill">${p.id}.yaml</div><div class="pill">${p.vault_subdir}</div>` +
        `<p style="font-size:13px;color:var(--muted);margin:8px 0 0">${p.description}</p>` +
        `</div>`
      ).join('');
    }

    async function loadNote(encodedPath) {
      const rel = decodeURIComponent(encodedPath);
      document.getElementById('note-title').textContent = rel;
      const res = await fetch('/api/note?path=' + encodedPath);
      const data = await res.json();
      document.getElementById('note-preview').textContent = data.content || data.error || '';
    }

    function runExport() {
      const src = document.getElementById('exp-source').value;
      const target = document.getElementById('exp-target').value;
      const st = document.getElementById('exp-status');
      st.className = 'status-ok';
      st.textContent = `Generating ${target} export bundle for "${src || 'KnowledgeVault'}"...`;
      window.location.href = `/api/export?source=${encodeURIComponent(src)}&to=${encodeURIComponent(target)}`;
    }

    function loadGraph() {
      const src = document.getElementById('graph-source').value;
      document.getElementById('graph-frame').src = '/api/graph.html?source=' + encodeURIComponent(src);
    }

    async function runCrawl() {
      const url = document.getElementById('crawl-url').value.trim();
      if (!url) return;
      const out = document.getElementById('crawl-out');
      out.textContent = 'Crawling ' + url + ' ...';
      const res = await fetch('/api/crawl?url=' + encodeURIComponent(url));
      const data = await res.json();
      out.textContent = JSON.stringify(data, null, 2);
    }

    boot();
  </script>
</body>
</html>
"""


def _safe_resolve(root: Path, rel: str) -> Path:
    root_res = root.resolve()
    target = (root_res / rel).resolve() if rel else root_res
    if target != root_res and root_res not in target.parents:
        raise PermissionError("Path outside vault root is forbidden.")
    return target


def build_vault_summary(vault_dir: Path, profiles_dir: Path) -> dict[str, Any]:
    """Collect vault notes, exportable folders, asset counts, and loaded domain profiles."""
    vault_res = vault_dir.resolve()
    notes = sorted(
        str(p.relative_to(vault_res)).replace("\\", "/")
        for p in vault_res.rglob("*.md")
        if not any(part.startswith(".") for part in p.parts)
    )
    assets = [
        p
        for p in vault_res.rglob("*.png")
        if not any(part.startswith(".") for part in p.parts)
    ]
    folders_set = {""}
    for n in notes:
        parent = str(Path(n).parent).replace("\\", "/")
        if parent and parent != ".":
            folders_set.add(parent)
    profiles = []
    if profiles_dir.exists():
        for p in sorted(profiles_dir.glob("*.yaml")):
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            profiles.append(
                {
                    "id": data.get("id", p.stem),
                    "name": data.get("name", p.stem),
                    "description": data.get("description", ""),
                    "vault_subdir": data.get("vault_subdir", ""),
                }
            )
    return {
        "vault_dir": str(vault_res),
        "note_count": len(notes),
        "asset_count": len(assets),
        "notes": notes,
        "folders": sorted(folders_set),
        "profiles": profiles,
        "targets": list(SUPPORTED_TARGETS) + ["github", "yuque", "feishu", "all"],
        "modes": list(SYNTHESIS_MODES.keys()),
    }


def build_export_zip_bytes(source: Path, target: str) -> tuple[str, bytes]:
    """Run `export_vault` in a temp directory and pack results into an in-memory ZIP archive."""
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "bundle"
        export_vault(source, target, out_dir)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in sorted(out_dir.rglob("*")):
                if file_path.is_file():
                    zf.write(file_path, arcname=str(file_path.relative_to(out_dir)))
        zip_name = f"{source.name}_{target}_knowscribe.zip"
        return zip_name, buf.getvalue()


def create_server(vault_dir: Path, profiles_dir: Path, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create a configured KnowScribe Web Studio HTTP server."""

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)

            if parsed.path == "/":
                raw = HTML_PAGE.replace("__VERSION__", __version__).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/health":
                self._send_json({"status": "ok", "version": __version__})
                return

            if parsed.path == "/api/info":
                self._send_json(build_vault_summary(vault_dir, profiles_dir))
                return

            if parsed.path == "/api/note":
                rel = qs.get("path", [""])[0]
                try:
                    target = _safe_resolve(vault_dir, rel)
                    if not target.is_file():
                        self._send_json({"error": "Note not found"}, HTTPStatus.NOT_FOUND)
                        return
                    self._send_json({"path": rel, "content": target.read_text(encoding="utf-8")})
                except PermissionError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.FORBIDDEN)
                return

            if parsed.path == "/api/export":
                rel = qs.get("source", [""])[0]
                target_app = qs.get("to", ["all"])[0]
                try:
                    src = _safe_resolve(vault_dir, rel)
                    zip_name, data = build_export_zip_bytes(src, target_app)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Disposition", f'attachment; filename="{zip_name}"')
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/graph":
                rel = qs.get("source", [""])[0]
                try:
                    src = _safe_resolve(vault_dir, rel)
                    self._send_json(build_knowledge_graph(src))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/graph.html":
                rel = qs.get("source", [""])[0]
                try:
                    src = _safe_resolve(vault_dir, rel)
                    raw = render_graph_html(build_knowledge_graph(src)).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/crawl":
                url = qs.get("url", [""])[0]
                if not url.startswith(("http://", "https://")):
                    self._send_json({"error": "Please provide a valid http(s) URL"}, HTTPStatus.BAD_REQUEST)
                    return
                try:
                    manifest = crawl_course_page(url)
                    self._send_json(manifest)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_GATEWAY)
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), Handler)


def serve_web_studio(vault_dir: Path, profiles_dir: Path, host: str = "127.0.0.1", port: int = 8765) -> None:
    env_port = os.getenv("PORT")
    actual_port = int(env_port) if env_port and env_port.isdigit() else port
    actual_host = "0.0.0.0" if env_port else host
    server = create_server(vault_dir, profiles_dir, host=actual_host, port=actual_port)
    print(f"KnowScribe Web Studio running at http://{actual_host}:{actual_port} (vault: {vault_dir.resolve()})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down KnowScribe Web Studio...")
        server.server_close()

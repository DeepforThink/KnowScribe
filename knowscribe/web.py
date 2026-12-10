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
import threading
import time
import urllib.parse
import uuid
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import yaml

from knowscribe import __version__
from knowscribe.batch import is_playlist_url, run_batch_pipeline, run_course_pipeline
from knowscribe.diagnostics import format_actionable_error, run_doctor
from knowscribe.exporters import SUPPORTED_TARGETS, build_knowledge_graph, export_vault
from knowscribe.exporters.graph import render_graph_html
from knowscribe.ingestors.course_crawler import crawl_course_page
from knowscribe.pipeline import run_standalone_pipeline
from knowscribe.synthesis.note_writer import SYNTHESIS_MODES

HTML_PAGE = r"""<!doctype html>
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
    .job-card { background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 14px; margin-top: 12px; }
    .job-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 8px; }
    .stage-pill { font-size: 12px; padding: 2px 9px; border-radius: 999px; font-weight: 600; background: rgba(99,102,241,0.2); color: #a5b4fc; }
    .stage-pill.done { background: rgba(16,185,129,0.2); color: #6ee7b7; }
    .stage-pill.failed { background: rgba(248,113,113,0.2); color: #fca5a5; }
    .check-row { display: flex; gap: 14px; align-items: center; margin: 10px 0 14px; font-size: 13px; color: var(--muted); flex-wrap: wrap; }
    .check-row label { display: inline-flex; align-items: center; gap: 6px; margin: 0; cursor: pointer; }
    .check-row input[type=checkbox] { width: auto; }
  </style>
</head>
<body>
  <header>
    <h1>KnowScribe Web Studio <span class="badge">v__VERSION__</span></h1>
    <div class="stats" id="stats">Loading vault...</div>
  </header>
  <main>
    <div class="tabs">
      <button class="tab active" onclick="showTab('run', this)">1. Run Pipeline</button>
      <button class="tab" onclick="showTab('export', this)">2. Multi-App Export</button>
      <button class="tab" onclick="showTab('vault', this)">3. Vault Explorer</button>
      <button class="tab" onclick="showTab('graph', this)">4. Knowledge Graph</button>
      <button class="tab" onclick="showTab('profiles', this)">5. Domain Profiles (12)</button>
      <button class="tab" onclick="showTab('crawl', this)">6. Course Crawler</button>
    </div>

    <section id="tab-run" class="card">
      <h2 style="margin-top:0">Run KnowScribe Pipeline</h2>
      <p style="color:var(--muted);font-size:14px">Paste a Bilibili/YouTube video, a playlist/collection URL, or an official university course webpage. KnowScribe transcribes, verifies visual frames, writes structured Markdown with clickable timestamps, and builds Knowledge Graphs automatically.</p>
      <div class="grid" style="margin:14px 0">
        <div style="grid-column: 1 / -1">
          <label for="run-url">Video / Playlist / Course Website URL</label>
          <input id="run-url" placeholder="https://www.bilibili.com/video/BV... or YouTube playlist or course homepage" />
        </div>
        <div>
          <label for="run-kind">Pipeline Mode</label>
          <select id="run-kind">
            <option value="auto">Auto-detect (Single Video or Playlist)</option>
            <option value="video">Single Video (Path B)</option>
            <option value="playlist">Playlist / Collection Batch (Path B)</option>
            <option value="course">Official PDF Course Website (Path A)</option>
          </select>
        </div>
        <div>
          <label for="run-profile">Domain Profile</label>
          <select id="run-profile"></select>
        </div>
        <div>
          <label for="run-mode">Synthesis Mode</label>
          <select id="run-mode">
            <option value="textbook">textbook (zero-skip study guide)</option>
            <option value="wisdom">wisdom (thesis &amp; habits)</option>
            <option value="wiki-ingest">wiki-ingest (concept wiki + log)</option>
            <option value="feynman">feynman (mental models + quiz)</option>
          </select>
        </div>
        <div>
          <label for="run-out">Output Path Inside KnowledgeVault</label>
          <input id="run-out" value="Inbox/new_note.md" placeholder="e.g. Inbox/my_note.md or Fitness/MySeries" />
        </div>
        <div>
          <label for="run-cookies">Browser Cookies (optional, for login/429)</label>
          <select id="run-cookies">
            <option value="">None</option>
            <option value="chrome">Chrome</option>
            <option value="edge">Edge</option>
            <option value="safari">Safari</option>
            <option value="firefox">Firefox</option>
          </select>
        </div>
        <div>
          <label for="run-max">Max Episodes / Lectures (batch/course)</label>
          <input id="run-max" type="number" min="1" max="50" value="6" />
        </div>
      </div>
      <div class="check-row">
        <label><input type="checkbox" id="run-vlm" checked /> VLM Frame Verification</label>
        <label><input type="checkbox" id="run-graph" checked /> Append Concept Relationship Graph</label>
      </div>
      <button class="primary" onclick="startJob()">Start Job</button>
      <div id="run-status"></div>
      <div id="jobs-list"></div>
    </section>

    <section id="tab-export" class="card hidden">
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

    let pollTimer = null;

    async function boot() {
      const [infoRes, docRes] = await Promise.all([fetch('/api/info'), fetch('/api/doctor')]);
      const data = await infoRes.json();
      const doc = await docRes.json();
      const docBadge = doc.ready
        ? `<span style="color:var(--accent2)">● Ready</span>`
        : `<span style="color:var(--warn)">● Set .env LLM_API_KEY</span>`;
      document.getElementById('stats').innerHTML =
        `${docBadge}` +
        `<span>Notes: <strong>${data.note_count}</strong></span>` +
        `<span>Visuals: <strong>${data.asset_count}</strong></span>` +
        `<span>Profiles: <strong>${data.profiles.length}</strong></span>`;

      const sel = document.getElementById('exp-source');
      sel.innerHTML = data.folders.map(f => `<option value="${f}">${f || '(Entire KnowledgeVault)'}</option>`).join('');
      const gsel = document.getElementById('graph-source');
      gsel.innerHTML = sel.innerHTML;
      const psel = document.getElementById('run-profile');
      psel.innerHTML = data.profiles.map(p => `<option value="${p.id}">${p.name} (${p.id})</option>`).join('');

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
      refreshJobs();
    }

    async function startJob() {
      const url = document.getElementById('run-url').value.trim();
      const st = document.getElementById('run-status');
      if (!url) { st.className = 'status-err'; st.textContent = 'Please paste a valid http(s) URL.'; return; }
      st.className = 'status-ok';
      st.textContent = 'Submitting job...';
      const payload = {
        url,
        kind: document.getElementById('run-kind').value,
        profile: document.getElementById('run-profile').value,
        mode: document.getElementById('run-mode').value,
        out: document.getElementById('run-out').value.trim() || 'Inbox/new_note.md',
        cookies_from_browser: document.getElementById('run-cookies').value || null,
        max_items: parseInt(document.getElementById('run-max').value || '6', 10),
        use_vlm: document.getElementById('run-vlm').checked,
        include_concept_graph: document.getElementById('run-graph').checked,
      };
      const res = await fetch('/api/jobs', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) { st.className = 'status-err'; st.textContent = data.error || 'Job start failed'; return; }
      st.textContent = `Job ${data.id} started (${data.kind}). Streaming stage progress below...`;
      refreshJobs();
      if (!pollTimer) pollTimer = setInterval(refreshJobs, 1500);
    }

    async function refreshJobs() {
      const res = await fetch('/api/jobs');
      const data = await res.json();
      const jobs = data.jobs || [];
      const anyRunning = jobs.some(j => j.status === 'running' || j.status === 'queued');
      if (!anyRunning && pollTimer) { clearInterval(pollTimer); pollTimer = null; }
      const box = document.getElementById('jobs-list');
      box.innerHTML = jobs.map(j => {
        const cls = j.status === 'done' ? 'done' : (j.status === 'failed' ? 'failed' : '');
        const logs = (j.logs || []).slice(-10).join('\n');
        const err = j.error ? `<div class="status-err">${j.error}</div>` : '';
        return `<div class="job-card">` +
          `<div class="job-head"><strong>${j.url}</strong><span class="stage-pill ${cls}">${j.stage} (${j.status})</span></div>` +
          `<div style="font-size:12px;color:var(--muted);margin-bottom:6px">Output: <code>${j.out}</code> · Profile: <code>${j.profile}</code> · Mode: <code>${j.mode}</code></div>` +
          `${err}<pre style="max-height:160px;margin:6px 0 0">${logs || 'Waiting to start...'}</pre></div>`;
      }).join('');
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


class JobManager:
    """Thread-safe background job runner for Web Studio `Run Pipeline` tab."""

    def __init__(self, vault_dir: Path, profiles_dir: Path, work_root: Path | None = None) -> None:
        self.vault_dir = vault_dir.resolve()
        self.profiles_dir = profiles_dir.resolve()
        self.work_root = (work_root or (Path("data") / "web_jobs")).resolve()
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(v) for v in sorted(self._jobs.values(), key=lambda x: x["created_at"], reverse=True)[:20]]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return dict(j) if j else None

    def submit(self, req: dict[str, Any]) -> dict[str, Any]:
        url = str(req.get("url") or "").strip()
        if not url.startswith(("http://", "https://")):
            raise ValueError("Please provide a valid http(s) URL.")
        profile_id = str(req.get("profile") or "academic_math").strip().replace(".yaml", "")
        profile_path = _safe_resolve(self.profiles_dir, f"{profile_id}.yaml")
        if not profile_path.is_file():
            raise ValueError(f"Profile not found: {profile_id}.yaml")

        mode = str(req.get("mode") or "textbook")
        if mode not in SYNTHESIS_MODES:
            raise ValueError(f"Invalid synthesis mode: {mode}")

        raw_kind = str(req.get("kind") or "auto")
        if raw_kind == "auto":
            kind = "playlist" if is_playlist_url(url) else "video"
        elif raw_kind in ("video", "playlist", "course"):
            kind = raw_kind
        else:
            raise ValueError(f"Invalid pipeline kind: {raw_kind}")

        rel_out = str(req.get("out") or ("Inbox/Series" if kind != "video" else "Inbox/new_note.md")).strip().lstrip("/")
        target_out = _safe_resolve(self.vault_dir, rel_out)
        if kind == "video" and target_out.suffix.lower() != ".md":
            target_out = target_out / "note.md"
        if kind != "video" and target_out.suffix.lower() == ".md":
            target_out = target_out.parent

        job_id = uuid.uuid4().hex[:10]
        record: dict[str, Any] = {
            "id": job_id,
            "url": url,
            "kind": kind,
            "profile": profile_id,
            "mode": mode,
            "out": str(target_out.relative_to(self.vault_dir)).replace("\\", "/"),
            "status": "queued",
            "stage": "queued",
            "logs": [f"[{time.strftime('%H:%M:%S')}] Queued {kind} job"],
            "result": None,
            "error": None,
            "created_at": time.time(),
        }
        with self._lock:
            self._jobs[job_id] = record

        def _log(stage: str, msg: str) -> None:
            with self._lock:
                self._jobs[job_id]["stage"] = stage
                self._jobs[job_id]["logs"].append(f"[{time.strftime('%H:%M:%S')}] [{stage}] {msg}")

        def _worker() -> None:
            with self._lock:
                self._jobs[job_id]["status"] = "running"
            work_dir = self.work_root / job_id
            try:
                cookies = req.get("cookies_from_browser") or None
                max_items = max(1, min(50, int(req.get("max_items") or 6)))
                if kind == "video":
                    res = run_standalone_pipeline(
                        source_url=url,
                        profile_path=profile_path,
                        out_md=target_out,
                        work_dir=work_dir,
                        mode=mode,
                        use_vlm=bool(req.get("use_vlm", True)),
                        include_concept_graph=bool(req.get("include_concept_graph", True)),
                        cookies_from_browser=cookies,
                        progress_cb=_log,
                    )
                elif kind == "playlist":
                    res = run_batch_pipeline(
                        url,
                        profile_path=profile_path,
                        out_dir=target_out,
                        work_dir=work_dir,
                        mode=mode,
                        max_videos=max_items,
                        use_vlm=bool(req.get("use_vlm", True)),
                        include_concept_graph=bool(req.get("include_concept_graph", True)),
                        cookies_from_browser=cookies,
                        progress_cb=_log,
                    )
                else:
                    res = run_course_pipeline(
                        url,
                        profile_path=profile_path,
                        out_dir=target_out,
                        work_dir=work_dir,
                        mode=mode,
                        max_lectures=max_items,
                        cookies_from_browser=cookies,
                        progress_cb=_log,
                    )
                with self._lock:
                    self._jobs[job_id]["status"] = "done"
                    self._jobs[job_id]["stage"] = "done"
                    self._jobs[job_id]["result"] = res
            except Exception as exc:
                friendly = format_actionable_error(exc)
                with self._lock:
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["stage"] = "failed"
                    self._jobs[job_id]["error"] = friendly
                    self._jobs[job_id]["logs"].append(f"[{time.strftime('%H:%M:%S')}] [error] {friendly}")

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return dict(record)


def create_server(vault_dir: Path, profiles_dir: Path, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create a configured KnowScribe Web Studio HTTP server."""
    jobs = JobManager(vault_dir, profiles_dir)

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

            if parsed.path == "/api/doctor":
                self._send_json(run_doctor(vault_dir.resolve().parent))
                return

            if parsed.path == "/api/jobs":
                self._send_json({"jobs": jobs.list_jobs()})
                return

            if parsed.path.startswith("/api/jobs/"):
                jid = parsed.path.split("/", 3)[-1]
                job = jobs.get_job(jid)
                if not job:
                    self._send_json({"error": "Job not found"}, HTTPStatus.NOT_FOUND)
                else:
                    self._send_json(job)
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

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/jobs":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                    job = jobs.submit(body)
                    self._send_json(job, HTTPStatus.ACCEPTED)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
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

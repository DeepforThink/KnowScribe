"""KnowScribe Web Studio (Zero-Dependency Local / Docker Web UI)."""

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
from knowscribe.exporters.anki import extract_flashcards_from_note
from knowscribe.exporters.converters import collect_markdown_files
from knowscribe.exporters.graph import render_graph_html
from knowscribe.ingestors.course_crawler import crawl_course_page
from knowscribe.pipeline import run_standalone_pipeline
from knowscribe.quality.linter import lint_vault
from knowscribe.synthesis.note_writer import SYNTHESIS_MODES
from knowscribe.utils import TEMPLATES_DIR, load_template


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


def build_quiz_cards(source: Path, limit: int = 40) -> dict[str, Any]:
    """Extract active-recall flashcards from a note or folder for interactive Web Studio quizzing."""
    mds = [p for p in collect_markdown_files(source) if not p.stem.startswith("00_")]
    cards: list[dict[str, Any]] = []
    for md in mds:
        for front, back, tags in extract_flashcards_from_note(md):
            cards.append({"question": front, "answer": back, "note": md.name, "tags": tags.split()})
            if len(cards) >= limit:
                break
        if len(cards) >= limit:
            break
    return {"source": source.name, "count": len(cards), "cards": cards}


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

    def _validate_request(self, req: dict[str, Any]) -> tuple[str, str, str, Path, str, Path]:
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
        return url, kind, profile_id, profile_path, mode, target_out

    def submit(self, req: dict[str, Any]) -> dict[str, Any]:
        url, kind, profile_id, profile_path, mode, target_out = self._validate_request(req)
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

        threading.Thread(target=_worker, daemon=True).start()
        return dict(record)


def create_server(vault_dir: Path, profiles_dir: Path, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create a configured KnowScribe Web Studio HTTP server."""
    jobs = JobManager(vault_dir, profiles_dir)

    class Handler(BaseHTTPRequestHandler):
        def _send_bytes(self, raw: bytes, content_type: str, status: int = HTTPStatus.OK, extra: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", status)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            path = parsed.path

            if path == "/":
                raw = load_template("studio.html").replace("__VERSION__", __version__).encode("utf-8")
                self._send_bytes(raw, "text/html; charset=utf-8")
                return
            if path in ("/favicon.png", "/favicon.ico"):
                fav = TEMPLATES_DIR / "favicon.png"
                if fav.is_file():
                    self._send_bytes(fav.read_bytes(), "image/png")
                    return
            if path == "/health":
                self._send_json({"status": "ok", "version": __version__})
                return
            if path == "/api/info":
                self._send_json(build_vault_summary(vault_dir, profiles_dir))
                return
            if path == "/api/doctor":
                self._send_json(run_doctor(vault_dir.resolve().parent))
                return
            if path == "/api/jobs":
                self._send_json({"jobs": jobs.list_jobs()})
                return
            if path.startswith("/api/jobs/"):
                job = jobs.get_job(path.split("/", 3)[-1])
                self._send_json(job or {"error": "Job not found"}, HTTPStatus.OK if job else HTTPStatus.NOT_FOUND)
                return
            if path == "/api/note":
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
            if path == "/api/export":
                try:
                    src = _safe_resolve(vault_dir, qs.get("source", [""])[0])
                    zip_name, data = build_export_zip_bytes(src, qs.get("to", ["all"])[0])
                    self._send_bytes(data, "application/zip", extra={"Content-Disposition": f'attachment; filename="{zip_name}"'})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/graph" or path == "/api/graph.html":
                try:
                    graph = build_knowledge_graph(_safe_resolve(vault_dir, qs.get("source", [""])[0]))
                    if path == "/api/graph":
                        self._send_json(graph)
                    else:
                        self._send_bytes(render_graph_html(graph).encode("utf-8"), "text/html; charset=utf-8")
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/quiz":
                try:
                    src = _safe_resolve(vault_dir, qs.get("source", [""])[0])
                    self._send_json(build_quiz_cards(src))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/lint":
                try:
                    src = _safe_resolve(vault_dir, qs.get("source", [""])[0])
                    self._send_json(lint_vault(src))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            if path == "/api/crawl":
                url = qs.get("url", [""])[0]
                if not url.startswith(("http://", "https://")):
                    self._send_json({"error": "Please provide a valid http(s) URL"}, HTTPStatus.BAD_REQUEST)
                    return
                try:
                    self._send_json(crawl_course_page(url))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_GATEWAY)
                return
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            if urllib.parse.urlparse(self.path).path == "/api/jobs":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                    self._send_json(jobs.submit(body), HTTPStatus.ACCEPTED)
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

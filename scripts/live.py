"""Local, read-only project view. Only approved outputs are served."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
import mimetypes
import psutil

ROOT = Path(__file__).resolve().parents[1]
STATUS = ROOT / "logs/live.tmp"
PORT = 8765
FILES = {
    "/": "scripts/live.html",
    "/paper": "paper/SUPPLEMENT.md",
    "/report": "FINAL_REPORT.md",
    "/history": "DEAD_ENDS.md",
    "/results": "results/headline.json",
    "/figure": "figures/fig2_failure_audit.png",
    "/guide": "README.md",
}


def publish(
    stage, done, total, detail, started, eta=None, *, state="running", events=()
):
    """Atomically publish one job. No fabricated percentage for unmeasured work."""
    payload = dict(
        stage=stage,
        done=done,
        total=total,
        detail=detail,
        started=started,
        eta=eta,
        state=state,
        events=list(events)[-6:],
        pid=os.getpid(),
        created=psutil.Process().create_time(),
        updated=time.time(),
    )
    temp = STATUS.with_name(f"live-{os.getpid()}.tmp")
    temp.write_text(json.dumps(payload), encoding="utf8")
    for attempt in range(5):
        try:
            temp.replace(STATUS)
            return
        except PermissionError:
            time.sleep(0.025 * (attempt + 1))
    raise RuntimeError("Could not update progress file")


def status():
    last = dict(iter_id="research release", timestamp="2026-12-26T00:00:00+00:00",
                lesson_learned="Published aggregate results are available. Local jobs report their own checks.",
                next_mutation="Run python reproduce_all.py --full to rebuild the research results.")
    job = (
        json.loads(STATUS.read_bytes())
        if STATUS.exists()
        else dict(
            stage="Published results",
            done=1,
            total=1,
            state="complete",
            detail=last["lesson_learned"],
            eta=0,
            events=[],
            updated=datetime.fromisoformat(last["timestamp"]).timestamp(),
            started=None,
        )
    )
    now = time.time()
    job["age"] = round(now - job["updated"])
    if job["state"] == "running":
        try:
            proc = psutil.Process(job["pid"])
            if abs(proc.create_time() - job["created"]) > 1:
                raise psutil.NoSuchProcess(proc.pid)
            job["rss"] = round(
                (
                    proc.memory_info().rss
                    + sum(p.memory_info().rss for p in proc.children(recursive=True))
                )
                / 1e9,
                2,
            )
        except psutil.NoSuchProcess:
            job["state"] = "interrupted"
            job["eta"] = None
        except psutil.AccessDenied:
            job["rss"] = None
    stamp = now if job["state"] == "running" else job["updated"]
    job["elapsed"] = (
        round(stamp - job["started"]) if job["started"] is not None else None
    )
    if job["state"] == "running" and job["eta"] is not None:
        job["eta"] = max(0, round(job["eta"] - job["age"]))
    metrics = {"package_cells": len((ROOT / "results/fuzz/package.csv").read_bytes().splitlines()) - 1}
    claims = json.loads((ROOT / "results/headline.json").read_bytes())["numbers"]
    raw = json.loads((ROOT / "logs/sources_locked.json").read_bytes())
    return dict(
        now=now,
        job=job,
        iteration=last["iter_id"],
        count=1,
        last=last["lesson_learned"],
        next=last["next_mutation"],
        metrics=metrics,
        claims=claims,
        files=sum(raw[k] for k in ["files", "metadata_files", "external_files"]),
        cpu=psutil.cpu_percent(),
        ram=psutil.virtual_memory().percent,
        workers=json.loads((ROOT / "logs/hardware.json").read_bytes())["workers"],
    )


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        if self.headers.get("Host") not in (
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        ):
            self.send_error(403)
            return
        if path == "/status":
            data = json.dumps(status()).encode()
            kind = "application/json"
        elif path in FILES:
            file = ROOT / FILES[path]
            data = file.read_bytes()
            kind = mimetypes.guess_type(file.name)[0] or "text/plain"
            if file.suffix in (".md", ".jsonl"):
                kind = "text/plain"
            if kind.startswith("text/"):
                kind += "; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'",
        )
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", PORT), Handler) as server:
        print(f"Dashboard http://127.0.0.1:{PORT}/", flush=True)
        server.serve_forever()

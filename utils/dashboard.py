#!/usr/bin/env python3
"""
Live progress dashboard for `utils/container_batch_runner.py` batches.

Runs on the Docker host (stdlib only). Reads the tiny per-batch state files written
by the batch runner (results/_dashboard/*.json), samples `docker stats` + /proc for
resource usage, and serves a single-page web UI on http://0.0.0.0:8080.

Nothing here touches the fuzzer or the large result JSONs: only task start/finish
metadata, liveness and container/host resources are read.
"""

import argparse
import json
import os
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
STATE_DIR = RESULTS / "_dashboard"

ANSI = re.compile(r"\x1b\[[0-9;]*m")
ACTIVE = ("running", "failed", "stale")

_stats = {}   # container name -> {cpu, mem, mem_perc}
_host = {}    # cpu / mem / load info
_stats_lock = threading.Lock()
_prev_cpu = None  # (busy, total) from the previous /proc/stat sample


# --------------------------------------------------------------------------- #
# Data gathering
# --------------------------------------------------------------------------- #
def docker_stats():
    try:
        out = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{json .}}"],
            capture_output=True, text=True, timeout=20,
        )
    except Exception:
        return {}
    if out.returncode != 0:
        return {}
    res = {}
    for line in out.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except ValueError:
            continue
        name = d.get("Name")
        if name:
            res[name] = {
                "cpu": d.get("CPUPerc", ""),
                "mem": d.get("MemUsage", ""),
                "mem_perc": d.get("MemPerc", ""),
            }
    return res


def _proc_cpu_percent():
    """Overall CPU utilisation (0-100) from two /proc/stat samples."""
    global _prev_cpu
    try:
        with open("/proc/stat") as f:
            parts = f.readline().split()
        if not parts or parts[0] != "cpu":
            return None
        vals = [int(x) for x in parts[1:]]
    except Exception:
        return None
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    total = sum(vals)
    prev, _prev_cpu = _prev_cpu, (total - idle, total)
    if prev is None:
        return None
    db, dt = (total - idle) - prev[0], total - prev[1]
    return round(100.0 * db / dt, 1) if dt > 0 else None


def _proc_mem_info(info):
    try:
        mem = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, _, v = line.partition(":")
                mem[k.strip()] = int(v.split()[0])
        total = mem.get("MemTotal", 0) / 1024
        avail = mem.get("MemAvailable", mem.get("MemFree", 0)) / 1024
        info["mem_total_mb"] = round(total, 1)
        info["mem_avail_mb"] = round(avail, 1)
        info["mem_used_mb"] = round(total - avail, 1)
        info["mem_percent"] = round((total - avail) / total * 100, 1) if total else None
    except Exception:
        pass


def _darwin_info(info):
    """Fallback for hosts without /proc (macOS): parse `top -l 1`."""
    try:
        out = subprocess.run(["top", "-l", "1", "-n", "0"],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return
    m = re.search(r"CPU usage:\s*([\d.]+)% user,\s*([\d.]+)% sys", out)
    if m:
        info["cpu_percent"] = round(float(m.group(1)) + float(m.group(2)), 1)
    try:
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10).stdout
        pm = re.search(r"page size of (\d+) bytes", vm)
        page = int(pm.group(1)) if pm else 4096

        def pages(label):
            hit = re.search(label + r":\s*(\d+)", vm)
            return int(hit.group(1)) if hit else 0

        avail_pages = pages("Pages free") + pages("Pages inactive") + pages("Pages speculative")
        total_mb = float(subprocess.run(["sysctl", "-n", "hw.memsize"],
                                        capture_output=True, text=True, timeout=5).stdout) / 1024 / 1024
        avail_mb = avail_pages * page / 1024 / 1024
        used_mb = total_mb - avail_mb
        info["mem_total_mb"] = round(total_mb, 1)
        info["mem_avail_mb"] = round(avail_mb, 1)
        info["mem_used_mb"] = round(used_mb, 1)
        info["mem_percent"] = round(used_mb / total_mb * 100, 1) if total_mb else None
    except Exception:
        pass


def host_resources():
    info = {"cpu_count": os.cpu_count(), "cpu_percent": None, "load": None,
            "mem_total_mb": None, "mem_used_mb": None, "mem_avail_mb": None,
            "mem_percent": None}
    try:
        info["load"] = [round(x, 2) for x in os.getloadavg()]
    except Exception:
        pass
    if os.path.exists("/proc/stat"):
        info["cpu_percent"] = _proc_cpu_percent()
        _proc_mem_info(info)
    if info["cpu_percent"] is None or info["mem_total_mb"] is None:
        _darwin_info(info)
    return info


def sampler_loop(interval=5):
    global _stats, _host
    while True:
        try:
            stats = docker_stats()
            host = host_resources()
            with _stats_lock:
                _stats, _host = stats, host
        except Exception:
            pass
        time.sleep(interval)


def load_batches():
    if not STATE_DIR.exists():
        return []
    batches = []
    for p in sorted(STATE_DIR.glob("*.state")):
        try:
            with open(p) as f:
                d = json.load(f)
        except Exception:
            continue
        if isinstance(d, dict) and "tasks" in d:
            batches.append(d)
    return batches


def _rate(completed, started_at, now):
    elapsed = max(0.0, now - float(started_at or now))
    tp = completed / elapsed if elapsed > 0 else 0.0
    return elapsed, tp


def summarize(batches, stats, now):
    """Pure aggregation of batch state + live container stats."""
    running_names = set(stats.keys())
    tasks_out = []
    failures = []
    per_algo = {}
    batch_rows = []

    for b in batches:
        algo = b.get("algorithm", "unknown")
        tasks = b.get("tasks", [])
        counts = {"done": 0, "running": 0, "failed": 0, "pending": 0, "stale": 0}
        for t in tasks:
            st = t.get("status", "pending")
            live = False
            if st == "running":
                live = t.get("container") in running_names
                started = t.get("started_at")
                # Grace window: a just-started task may not appear in the last
                # docker-stats sample yet; don't flag it "stale" for 15s.
                if not live and started is not None and now - float(started) < 15:
                    live = True
                st = "running" if live else "stale"
            counts[st] = counts.get(st, 0) + 1
            r = stats.get(t.get("container") or "", {})
            row = {
                "algorithm": algo,
                "batch_id": b.get("batch_id"),
                "i": t.get("i"),
                "file": t.get("file"),
                "contract": t.get("contract"),
                "rep": t.get("rep"),
                "status": st,
                "container": t.get("container"),
                "seconds": t.get("seconds"),
                "error": t.get("error"),
                "log": t.get("log"),
                "result": t.get("result"),
                "started_at": t.get("started_at"),
                "finished_at": t.get("finished_at"),
                "live": live,
                "cpu": r.get("cpu"),
                "mem": r.get("mem"),
            }
            tasks_out.append(row)
            if st == "failed":
                failures.append(row)

        total = len(tasks)
        completed = counts["done"] + counts["failed"]
        elapsed, tp = _rate(completed, b.get("started_at"), now)
        remaining = max(0, total - completed)
        batch_rows.append({
            "algorithm": algo,
            "batch_id": b.get("batch_id"),
            "total": total,
            "done": counts["done"],
            "running": counts["running"],
            "failed": counts["failed"],
            "pending": counts["pending"],
            "stale": counts["stale"],
            "completed": completed,
            "percent": (completed / total * 100) if total else 0.0,
            "elapsed": elapsed,
            "throughput_per_hour": tp * 3600,
            "eta_seconds": (remaining / tp) if tp > 0 else None,
            "started_at": b.get("started_at"),
            "updated_at": b.get("updated_at"),
            "workers": b.get("workers"),
            "cpus": b.get("cpus"),
            "mem": b.get("mem"),
            "alive": counts["running"] > 0,
            "stalled": (remaining > 0 and counts["running"] == 0
                        and now - float(b.get("updated_at") or 0) > 300),
        })

        a = per_algo.setdefault(algo, {
            "algorithm": algo, "total": 0, "done": 0, "running": 0,
            "failed": 0, "pending": 0, "stale": 0, "completed": 0, "started_at": None,
        })
        for k in ("total", "done", "running", "failed", "pending", "stale", "completed"):
            a[k] += batch_rows[-1][k]
        st0 = a["started_at"]
        a["started_at"] = batch_rows[-1]["started_at"] if st0 is None else min(
            st0, batch_rows[-1]["started_at"] or st0)

    for a in per_algo.values():
        elapsed, tp = _rate(a["completed"], a["started_at"], now)
        remaining = max(0, a["total"] - a["completed"])
        a.update({
            "elapsed": elapsed,
            "percent": (a["completed"] / a["total"] * 100) if a["total"] else 0.0,
            "throughput_per_hour": tp * 3600,
            "eta_seconds": (remaining / tp) if tp > 0 else None,
        })

    g = {"total": 0, "done": 0, "running": 0, "failed": 0, "pending": 0,
         "stale": 0, "completed": 0, "started_at": None}
    for a in per_algo.values():
        for k in ("total", "done", "running", "failed", "pending", "stale", "completed"):
            g[k] += a[k]
        g["started_at"] = a["started_at"] if g["started_at"] is None else min(
            g["started_at"], a["started_at"] or g["started_at"])
    elapsed, tp = _rate(g["completed"], g["started_at"], now)
    remaining = max(0, g["total"] - g["completed"])
    g.update({
        "elapsed": elapsed,
        "percent": (g["completed"] / g["total"] * 100) if g["total"] else 0.0,
        "throughput_per_hour": tp * 3600,
        "eta_seconds": (remaining / tp) if tp > 0 else None,
    })

    failures.sort(key=lambda r: r.get("finished_at") or 0, reverse=True)
    return {"global": g, "algorithms": per_algo, "batches": batch_rows,
            "tasks": tasks_out, "failures": failures}


def build_status():
    now = time.time()
    with _stats_lock:
        stats = dict(_stats)
        host = dict(_host)
    batches = load_batches()
    out = summarize(batches, stats, now)
    tracked = {t.get("container") for b in batches for t in b.get("tasks", []) if t.get("container")}
    out.update(generated_at=now, host=host,
               resources={k: v for k, v in stats.items() if k in tracked})
    return out


def read_log(batch_id, index, tail):
    for b in load_batches():
        if str(b.get("batch_id")) != str(batch_id):
            continue
        for t in b.get("tasks", []):
            if t.get("i") != index:
                continue
            rel = t.get("log")
            if not rel:
                return "no log recorded for this task"
            path = (ROOT / rel).resolve()
            try:
                path.relative_to(RESULTS.resolve())
            except ValueError:
                return "log path outside results/ refused"
            if not path.exists():
                return "log file not found (task may not have started yet)"
            lines = ANSI.sub("", path.read_text(errors="replace")).splitlines()
            return "\n".join(lines[-tail:])
    return "batch/task not found"


# --------------------------------------------------------------------------- #
# HTTP handler
# --------------------------------------------------------------------------- #
class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            return self._send(200, PAGE, "text/html; charset=utf-8")
        if parsed.path == "/api/status":
            try:
                return self._send(200, json.dumps(build_status()), "application/json")
            except Exception as e:  # pragma: no cover - defensive
                return self._send(500, json.dumps({"error": str(e)}), "application/json")
        if parsed.path == "/api/log":
            q = parse_qs(parsed.query)
            try:
                bid = q.get("batch", [""])[0]
                i = int(q.get("i", ["-1"])[0])
                tail = max(1, min(int(q.get("tail", ["300"])[0]), 5000))
            except ValueError:
                return self._send(400, "bad params", "text/plain; charset=utf-8")
            return self._send(200, read_log(bid, i, tail), "text/plain; charset=utf-8")
        return self._send(404, "not found", "text/plain; charset=utf-8")

    def log_message(self, *args):
        pass


# --------------------------------------------------------------------------- #
# Self-check
# --------------------------------------------------------------------------- #
def _selfcheck():
    now = 1000.0
    batches = [{
        "algorithm": "divfuzz", "batch_id": "b1",
        "started_at": 940.0, "updated_at": 1000.0, "workers": 2,
        "tasks": [
            {"i": 0, "contract": "A", "rep": 0, "status": "done", "container": "c0"},
            {"i": 1, "contract": "A", "rep": 1, "status": "running", "container": "c1",
             "started_at": 940.0},
            {"i": 2, "contract": "A", "rep": 2, "status": "failed", "container": "c2", "error": "exit 1"},
            {"i": 3, "contract": "A", "rep": 3, "status": "pending"},
        ],
    }]
    s = summarize(batches, {"c1": {"cpu": "10%", "mem": "1/2"}}, now)
    g = s["global"]
    assert g["total"] == 4 and g["done"] == 1 and g["failed"] == 1 and g["pending"] == 1, g
    assert g["running"] == 1 and g["completed"] == 2, g
    assert abs(g["percent"] - 50.0) < 1e-9, g
    # 2 completed in 60s -> 2/60 per s; 2 remaining -> 60s ETA
    assert abs(g["eta_seconds"] - 60.0) < 1e-6, g
    assert s["failures"][0]["status"] == "failed"
    assert s["tasks"][1]["live"] is True

    batches[0]["tasks"][1]["container"] = "gone"
    s2 = summarize(batches, {"c1": {}}, now)
    assert s2["global"]["stale"] == 1 and s2["global"]["running"] == 0, s2["global"]
    print("selfcheck ok")


def main():
    ap = argparse.ArgumentParser(description="DivFuzz live batch dashboard")
    ap.add_argument("--host", default="0.0.0.0", help="bind address (default 0.0.0.0)")
    ap.add_argument("--port", type=int, default=8080, help="port (default 8080)")
    ap.add_argument("--selfcheck", action="store_true", help="run the aggregation self-check and exit")
    args = ap.parse_args()

    if args.selfcheck:
        _selfcheck()
        return

    threading.Thread(target=sampler_loop, daemon=True).start()
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"dashboard on http://{args.host}:{args.port}  (state dir: {STATE_DIR})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


PAGE = r"""<!doctype html>
<html lang="pt-br">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DivFuzz dashboard</title>
<style>
  :root { --bg:#0f1420; --panel:#171e2e; --line:#26304a; --txt:#e6ebf5; --muted:#8894ad;
          --ok:#3fb950; --run:#4ea1ff; --warn:#d29922; --err:#f85149; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--txt);
         font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }
  header { padding:14px 18px; border-bottom:1px solid var(--line);
           display:flex; align-items:center; gap:14px; flex-wrap:wrap; }
  h1 { font-size:18px; margin:0; } h2 { font-size:14px; margin:0 0 8px; color:var(--muted);
      text-transform:uppercase; letter-spacing:.05em; }
  .muted { color:var(--muted); font-size:13px; }
  .ok { color:var(--ok); } .err { color:var(--err); }
  main { padding:14px 18px; display:flex; flex-direction:column; gap:14px; }
  .cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(110px,1fr)); gap:10px; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px 12px; }
  .card .v { font-size:22px; font-weight:600; } .card .l { font-size:12px; color:var(--muted); }
  .card.ok .v { color:var(--ok); } .card.run .v { color:var(--run); }
  .card.warn .v { color:var(--warn); } .card.err .v { color:var(--err); }
  .algos { display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:10px; }
  .algocard { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px 12px; }
  .algocard h3 { margin:0 0 6px; font-size:15px; }
  .bar { height:8px; background:#0b1020; border-radius:5px; overflow:hidden; margin:6px 0; }
  .bar span { display:block; height:100%; background:var(--run); }
  .panel { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px; }
  .filters { display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-bottom:10px; }
  select,input { background:#0b1020; color:var(--txt); border:1px solid var(--line);
                 border-radius:7px; padding:7px 9px; font-size:13px; }
  input#f-search { min-width:180px; flex:1; }
  .tablewrap { overflow:auto; max-height:55vh; border-radius:8px; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th,td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); white-space:nowrap; }
  th { position:sticky; top:0; background:#111827; color:var(--muted); z-index:1; }
  .badge { padding:1px 7px; border-radius:20px; font-size:11px; font-weight:600; }
  .b-done { background:rgba(63,185,80,.15); color:var(--ok); }
  .b-running { background:rgba(78,161,255,.15); color:var(--run); }
  .b-failed { background:rgba(248,81,73,.15); color:var(--err); }
  .b-pending { background:rgba(136,148,173,.15); color:var(--muted); }
  .b-stale { background:rgba(210,153,34,.15); color:var(--warn); }
  button.link { background:none; border:none; color:var(--run); cursor:pointer; font-size:12px; padding:0; }
  .failrow { padding:6px 0; border-bottom:1px solid var(--line); font-size:13px; }
  .failrow:last-child { border-bottom:none; }
  .hostgrid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr));
              gap:10px; margin-bottom:12px; }
  .hostcard { background:#0b1020; border:1px solid var(--line); border-radius:9px; padding:10px 12px; }
  .hostlabel { font-size:12px; color:var(--muted); }
  .hostval { font-size:24px; font-weight:600; margin:2px 0 4px; }
  canvas { width:100%; height:120px; display:block; }
  footer { padding:10px 18px 24px; }
  .modal { position:fixed; inset:0; z-index:1000; background:rgba(0,0,0,.65);
           display:flex; align-items:center; justify-content:center; padding:16px; }
  .modal.hidden { display:none; }
  .modal-box { background:var(--panel); border:1px solid var(--line); border-radius:12px;
               width:min(1100px,100%); height:88vh; max-height:88vh; display:flex;
               flex-direction:column; overflow:hidden; }
  .modal-head { display:flex; justify-content:space-between; align-items:center; gap:10px;
                padding:10px 12px; border-bottom:1px solid var(--line); flex-wrap:wrap;
                flex:0 0 auto; }
  .modal-head button { background:#0b1020; color:var(--txt); border:1px solid var(--line);
                       border-radius:7px; padding:5px 10px; cursor:pointer; }
  #modal-log { flex:1 1 auto; min-height:0; margin:0; padding:12px; overflow:auto;
               font-size:12px; line-height:1.45;
               font-family:ui-monospace,SFMono-Regular,Menlo,monospace; white-space:pre-wrap; }
  .l-err { color:var(--err); } .l-warn { color:var(--warn); } .l-info { color:#9fb0d0; }
</style>
</head>
<body>
<header>
  <h1>DivFuzz dashboard</h1>
  <span id="conn" class="muted">conectando…</span>
</header>
<main>
  <section id="cards" class="cards"></section>
  <section id="algos" class="algos"></section>
  <section class="panel">
    <h2>Progresso (concluídas)</h2>
    <canvas id="spark" width="1000" height="120"></canvas>
  </section>
  <section class="panel">
    <h2>Tasks</h2>
    <div class="filters">
      <select id="f-algo"><option value="">todos algoritmos</option></select>
      <select id="f-status">
        <option value="active">ativas (rodando/falha/travada)</option>
        <option value="all">todas</option>
        <option value="running">rodando</option>
        <option value="pending">pendentes</option>
        <option value="done">concluídas</option>
        <option value="failed">falhas</option>
        <option value="stale">travadas</option>
      </select>
      <input id="f-search" placeholder="buscar contrato/arquivo">
      <span id="f-count" class="muted"></span>
    </div>
    <div class="tablewrap">
      <table id="tasks">
        <thead><tr><th>algo</th><th>contrato</th><th>rep</th><th>status</th>
          <th>tempo</th><th>cpu</th><th>mem</th><th>log</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </section>
  <section class="panel">
    <h2>Falhas</h2>
    <div id="failures"></div>
  </section>
  <section class="panel">
    <h2>Recursos</h2>
    <div id="hostinfo" class="muted"></div>
    <div id="containers"></div>
  </section>
</main>
<footer><span id="gen" class="muted"></span></footer>

<div id="modal" class="modal hidden">
  <div class="modal-box">
    <div class="modal-head">
      <b id="modal-title"></b>
      <span style="display:flex;gap:12px;align-items:center">
        <label class="muted"><input type="checkbox" id="log-follow"> seguir</label>
        <button id="modal-close">fechar</button>
      </span>
    </div>
    <pre id="modal-log"></pre>
  </div>
</div>

<script>
const $ = s => document.querySelector(s);
const esc = s => String(s == null ? '' : s).replace(/[&<>]/g,
  c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
let DATA = null, HISTORY = [], CURRENT = {batch:null, i:null}, followTimer = null;

function fmtDur(s) {
  if (s == null || !isFinite(s)) return '—';
  s = Math.max(0, Math.round(s));
  const d = Math.floor(s/86400), h = Math.floor(s%86400/3600),
        m = Math.floor(s%3600/60), sec = s%60;
  if (d) return d+'d '+h+'h';
  if (h) return h+'h '+m+'m';
  if (m) return m+'m '+sec+'s';
  return sec+'s';
}
const fmtInt = n => (n == null ? '—' : Math.round(n).toLocaleString('pt-BR'));
const card = (l,v,c) => `<div class="card ${c||''}"><div class="v">${v}</div><div class="l">${l}</div></div>`;

async function poll() {
  try {
    const r = await fetch('/api/status', {cache:'no-store'});
    DATA = await r.json();
    const c = $('#conn');
    c.textContent = 'atualizado ' + new Date().toLocaleTimeString();
    c.className = 'ok';
    HISTORY.push({t: DATA.generated_at, done: DATA.global.completed});
    if (HISTORY.length > 180) HISTORY.shift();
    render();
  } catch (e) {
    const c = $('#conn');
    c.textContent = 'sem conexão — ' + e.message;
    c.className = 'err';
  }
}

function render() {
  const g = DATA.global;
  $('#cards').innerHTML =
    card('concluídas', fmtInt(g.done), 'ok') +
    card('rodando', fmtInt(g.running), 'run') +
    card('pendentes', fmtInt(g.pending)) +
    card('falhas', fmtInt(g.failed), g.failed ? 'err' : '') +
    card('travadas', fmtInt(g.stale), g.stale ? 'warn' : '') +
    card('total', fmtInt(g.total)) +
    card('%', g.percent.toFixed(1) + '%') +
    card('ETA', fmtDur(g.eta_seconds)) +
    card('throughput', fmtInt(g.throughput_per_hour) + '/h');

  const algos = Object.values(DATA.algorithms);
  $('#algos').innerHTML = algos.map(a => `<div class="algocard">
    <h3>${esc(a.algorithm)}</h3>
    <div class="bar"><span style="width:${a.percent.toFixed(1)}%"></span></div>
    <div class="muted">${fmtInt(a.completed)}/${fmtInt(a.total)} (${a.percent.toFixed(1)}%) ·
      rodando ${a.running} · falhas ${a.failed} · ETA ${fmtDur(a.eta_seconds)}</div>
  </div>`).join('');

  const sel = $('#f-algo'), cur = sel.value;
  sel.innerHTML = '<option value="">todos algoritmos</option>' +
    algos.map(a => `<option value="${esc(a.algorithm)}">${esc(a.algorithm)}</option>`).join('');
  sel.value = cur;

  drawSpark();
  renderTasks();
  renderFailures();
  renderResources();
  $('#gen').textContent = 'gerado ' + new Date(DATA.generated_at*1000).toLocaleString();
}

function renderTasks() {
  const fa = $('#f-algo').value, fs = $('#f-status').value,
        q = $('#f-search').value.trim().toLowerCase();
  let rows = DATA.tasks.slice();
  if (fa) rows = rows.filter(t => t.algorithm === fa);
  if (fs === 'active') rows = rows.filter(t => ['running','failed','stale'].includes(t.status));
  else if (fs !== 'all') rows = rows.filter(t => t.status === fs);
  if (q) rows = rows.filter(t => ((t.contract||'')+' '+(t.file||'')).toLowerCase().includes(q));
  rows.sort((a,b) => (a.contract||'').localeCompare(b.contract||'') || (a.rep||0)-(b.rep||0));
  const MAX = 1000, shown = rows.slice(0, MAX);
  $('#f-count').textContent = rows.length + ' task(s)' +
    (rows.length > MAX ? ` (mostrando ${MAX})` : '');
  $('#tasks tbody').innerHTML = shown.map(t => `<tr>
    <td>${esc(t.algorithm)}</td><td>${esc(t.contract)}</td><td>${t.rep}</td>
    <td><span class="badge b-${t.status}">${t.status}</span></td>
    <td>${t.seconds != null ? t.seconds.toFixed(1)+'s' : '—'}</td>
    <td>${esc(t.cpu || '—')}</td><td>${esc(t.mem || '—')}</td>
    <td>${t.log ? `<button class="link" data-batch="${esc(t.batch_id)}" data-i="${t.i}">ver log</button>` : ''}</td>
  </tr>`).join('');
}

function renderFailures() {
  const f = DATA.failures;
  $('#failures').innerHTML = f.length
    ? f.map(t => `<div class="failrow"><span class="badge b-failed">falha</span>
        <b>${esc(t.contract)}</b> run${t.rep}
        <span class="muted">[${esc(t.algorithm)}]</span> — ${esc(t.error || 'sem detalhe')}
        ${t.log ? `<button class="link" data-batch="${esc(t.batch_id)}" data-i="${t.i}">ver log</button>` : ''}
      </div>`).join('')
    : '<div class="muted">nenhuma falha</div>';
}

function usageBar(pct) {
  const color = pct == null ? '#4ea1ff' : pct >= 90 ? '#f85149' : pct >= 75 ? '#d29922' : '#3fb950';
  const w = pct == null ? 0 : Math.max(0, Math.min(100, pct));
  return `<div class="bar"><span style="width:${w}%;background:${color}"></span></div>`;
}
function fmtMB(v) {
  if (v == null) return '—';
  return v >= 1024 ? (v/1024).toFixed(1) + ' GB' : Math.round(v) + ' MB';
}
function renderResources() {
  const h = DATA.host || {};
  const load = h.load ? h.load.map(x => x.toFixed(2)).join(' / ') : '—';
  $('#hostinfo').innerHTML = `<div class="hostgrid">
    <div class="hostcard">
      <div class="hostlabel">CPU · ${h.cpu_count != null ? h.cpu_count : '?'} núcleos</div>
      <div class="hostval">${h.cpu_percent == null ? '—' : h.cpu_percent.toFixed(1) + '%'}</div>
      ${usageBar(h.cpu_percent)}
      <div class="muted">load 1/5/15: ${load}</div>
    </div>
    <div class="hostcard">
      <div class="hostlabel">RAM</div>
      <div class="hostval">${h.mem_percent == null ? '—' : h.mem_percent.toFixed(1) + '%'}</div>
      ${usageBar(h.mem_percent)}
      <div class="muted">${fmtMB(h.mem_used_mb)} usados de ${fmtMB(h.mem_total_mb)}</div>
    </div>
  </div>`;
  const rs = Object.entries(DATA.resources || {});
  $('#containers').innerHTML = rs.length
    ? '<div class="tablewrap"><table><thead><tr><th>container</th><th>CPU</th>' +
      '<th>mem</th><th>mem%</th></tr></thead><tbody>' +
      rs.map(([n,r]) => `<tr><td>${esc(n)}</td><td>${esc(r.cpu)}</td>` +
        `<td>${esc(r.mem)}</td><td>${esc(r.mem_perc)}</td></tr>`).join('') +
      '</tbody></table></div>'
    : '<div class="muted">nenhum container ativo (ou docker indisponível)</div>';
}

function drawSpark() {
  const c = $('#spark'), ctx = c.getContext('2d');
  const w = c.width, h = c.height;
  ctx.clearRect(0,0,w,h);
  ctx.strokeStyle = '#26304a'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0,h-1); ctx.lineTo(w,h-1); ctx.stroke();
  if (HISTORY.length < 2) return;
  const ys = HISTORY.map(p => p.done);
  let min = Math.min(...ys), max = Math.max(...ys);
  if (min === max) { min -= 1; max += 1; }
  ctx.strokeStyle = '#4ea1ff'; ctx.lineWidth = 2; ctx.beginPath();
  HISTORY.forEach((p, idx) => {
    const x = idx/(HISTORY.length-1)*(w-4)+2;
    const y = h-2-(p.done-min)/(max-min)*(h-8);
    idx ? ctx.lineTo(x,y) : ctx.moveTo(x,y);
  });
  ctx.stroke();
}

function colorize(text) {
  return text.split('\n').map(l => {
    const e = esc(l);
    if (/\bERROR\b|error:/i.test(l)) return `<span class="l-err">${e}</span>`;
    if (/\bWARNING\b|\bWARN\b/i.test(l)) return `<span class="l-warn">${e}</span>`;
    if (/\bINFO\b/.test(l)) return `<span class="l-info">${e}</span>`;
    return e;
  }).join('\n');
}

async function loadLog() {
  if (!CURRENT.batch) return;
  try {
    const r = await fetch('/api/log?batch=' + encodeURIComponent(CURRENT.batch) +
      '&i=' + CURRENT.i + '&tail=400', {cache:'no-store'});
    $('#modal-log').innerHTML = colorize(await r.text());
  } catch (e) {
    $('#modal-log').textContent = 'erro ao carregar log: ' + e.message;
  }
}
function openLog(batch, i) {
  CURRENT = {batch, i};
  $('#modal').classList.remove('hidden');
  $('#modal-title').textContent = 'log · ' + batch + ' · task ' + i;
  loadLog();
  if (followTimer) { clearInterval(followTimer); followTimer = null; }
  if ($('#log-follow').checked) followTimer = setInterval(loadLog, 5000);
}
function closeModal() {
  $('#modal').classList.add('hidden');
  CURRENT = {batch:null, i:null};
  if (followTimer) { clearInterval(followTimer); followTimer = null; }
}

$('#modal-close').onclick = closeModal;
$('#log-follow').onchange = e => {
  if (followTimer) { clearInterval(followTimer); followTimer = null; }
  if (e.target.checked && CURRENT.batch) followTimer = setInterval(loadLog, 5000);
};
document.addEventListener('click', e => {
  const b = e.target.closest('button.link');
  if (b) openLog(b.dataset.batch, b.dataset.i);
});
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeModal(); });
['f-algo','f-status','f-search'].forEach(id => {
  const el = $('#'+id);
  el.addEventListener('input', renderTasks);
  el.addEventListener('change', renderTasks);
});

poll();
setInterval(poll, 5000);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()

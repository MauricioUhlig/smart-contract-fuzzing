#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Live dashboard for utils/tune_divfuzz.py studies.

Read-only: it only reads the snapshot/JSONL files written by the tuner and
samples host/container resources.  It never touches the Optuna SQLite file.
"""

import argparse
import json
import os
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
TUNING = ROOT / "results" / "tuning"

try:  # reuse the batch dashboard helpers when running as utils/tuning_dashboard.py
    from dashboard import docker_stats, host_resources
except Exception:  # pragma: no cover - defensive fallback
    def docker_stats():
        return {}

    def host_resources():
        return {"cpu_count": os.cpu_count()}


def load_json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return default


def load_jsonl(path, limit=None):
    out = []
    try:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    except Exception:
        return []
    return out[-limit:] if limit else out


def tail(path, lines):
    try:
        data = Path(path).read_text(errors="replace").splitlines()
        return "\n".join(data[-lines:])
    except Exception:
        return ""


def study_dir(study):
    return TUNING / study


def discover_studies():
    out = []
    if not TUNING.exists():
        return out
    for path in sorted(TUNING.iterdir()):
        if not path.is_dir() or path.name.startswith("_") or "smoke" in path.name:
            continue
        state = load_json(path / "dashboard" / "state.json")
        manifest = load_json(path / "study_manifest.json")
        if not isinstance(state, dict) and not isinstance(manifest, dict):
            continue
        label = (manifest or {}).get("label") or path.name
        if path.name == "pilot-divfuzz" and not (manifest or {}).get("label"):
            label = "Rodada 1 — busca livre"
        if path.name == "pilot-divfuzz-full" and not (manifest or {}).get("label"):
            label = "Rodada 2 — full / não-zero"
        out.append({
            "name": path.name,
            "label": label,
            "status": (state or {}).get("status", "waiting"),
            "stage": (state or {}).get("stage", ""),
        })
    return out


def build_status(study):
    base = study_dir(study)
    state = load_json(base / "dashboard" / "state.json")
    if not isinstance(state, dict):
        return {
            "study": study, "status": "waiting", "stage": "preflight",
            "started_at": None, "deadline_at": None, "updated_at": time.time(),
            "stages": [], "counts": {}, "current_trial": None,
            "best": {"train": [], "refinement": [], "validation": []},
            "eta": {}, "risk": "unknown", "warnings": ["waiting for dashboard/state.json"],
            "history": [], "host": host_resources(), "containers": {},
            "manifest": load_json(base / "study_manifest.json"),
            "importance": load_json(base / "param_importance.json", {}),
            "best_params": load_json(base / "best_params.json"),
        }
    state["history"] = load_jsonl(base / "dashboard" / "trials.jsonl", 500)
    state["manifest"] = load_json(base / "study_manifest.json")
    state["importance"] = load_json(base / "param_importance.json", {})
    state["best_params"] = load_json(base / "best_params.json")
    state["host"] = host_resources()
    stats = docker_stats()
    state["containers"] = {k: v for k, v in stats.items() if k.startswith("divfuzz-batch-")}
    state["generated_at"] = time.time()
    return state


class Handler(BaseHTTPRequestHandler):
    study = "pilot-divfuzz"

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
        q = parse_qs(parsed.query)
        study = q.get("study", [self.study])[0]
        if parsed.path == "/":
            return self._send(200, PAGE.replace("__STUDY__", study), "text/html; charset=utf-8")
        if parsed.path == "/api/state":
            try:
                return self._send(200, json.dumps(build_status(study)), "application/json")
            except Exception as exc:
                return self._send(500, json.dumps({"error": str(exc)}), "application/json")
        if parsed.path == "/api/studies":
            try:
                return self._send(200, json.dumps(discover_studies()), "application/json")
            except Exception as exc:
                return self._send(500, json.dumps({"error": str(exc)}), "application/json")
        if parsed.path == "/api/log":
            try:
                tail_n = max(1, min(int(q.get("tail", ["120"])[0]), 2000))
            except ValueError:
                return self._send(400, "bad params", "text/plain; charset=utf-8")
            base = study_dir(study)
            return self._send(200, tail(base / "tune.log", tail_n), "text/plain; charset=utf-8")
        return self._send(404, "not found", "text/plain; charset=utf-8")

    def log_message(self, *args):
        pass


def _selfcheck():
    s = build_status("__definitely_missing__")
    assert s["status"] == "waiting", s
    print("selfcheck ok")


PAGE = r"""<!doctype html>
<html lang="pt-br">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DivFuzz tuning — __STUDY__</title>
<style>
  :root { --bg:#0f1420; --panel:#171e2e; --line:#26304a; --txt:#e6ebf5; --muted:#8894ad;
          --ok:#3fb950; --run:#4ea1ff; --warn:#d29922; --err:#f85149; --purple:#bc8cff; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--txt);
         font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }
  header { padding:14px 18px; border-bottom:1px solid var(--line);
           display:flex; align-items:center; gap:14px; flex-wrap:wrap; }
  h1 { font-size:18px; margin:0; } h2 { font-size:13px; margin:0 0 8px; color:var(--muted);
      text-transform:uppercase; letter-spacing:.05em; }
  .muted { color:var(--muted); font-size:13px; }
  .ok { color:var(--ok); } .err { color:var(--err); } .warn { color:var(--warn); }
  main { padding:14px 18px; display:flex; flex-direction:column; gap:14px; }
  .cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(115px,1fr)); gap:10px; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px 12px; }
  .card .v { font-size:22px; font-weight:600; } .card .l { font-size:12px; color:var(--muted); }
  .card.ok .v { color:var(--ok); } .card.run .v { color:var(--run); }
  .card.warn .v { color:var(--warn); } .card.err .v { color:var(--err); }
  .panel { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px; }
  .bar { height:8px; background:#0b1020; border-radius:5px; overflow:hidden; margin:6px 0; }
  .bar span { display:block; height:100%; background:var(--run); transition:width .3s; }
  .stages { display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:10px; }
  .stage { background:#0b1020; border:1px solid var(--line); border-radius:9px; padding:10px 12px; }
  .stage h3 { margin:0 0 4px; font-size:14px; text-transform:capitalize; }
  .badge { padding:1px 7px; border-radius:20px; font-size:11px; font-weight:600; }
  .b-running { background:rgba(78,161,255,.15); color:var(--run); }
  .b-done { background:rgba(63,185,80,.15); color:var(--ok); }
  .b-pending { background:rgba(136,148,173,.15); color:var(--muted); }
  .b-failed { background:rgba(248,81,73,.15); color:var(--err); }
  .b-skipped { background:rgba(210,153,34,.15); color:var(--warn); }
  .grid2 { display:grid; grid-template-columns:repeat(auto-fit,minmax(360px,1fr)); gap:14px; }
  .tablewrap { overflow:auto; max-height:46vh; border-radius:8px; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th,td { text-align:left; padding:5px 7px; border-bottom:1px solid var(--line); white-space:nowrap; }
  th { position:sticky; top:0; background:#111827; color:var(--muted); z-index:1; }
  td.num, th.num { text-align:right; }
  .hostgrid { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:10px; }
  .hostcard { background:#0b1020; border:1px solid var(--line); border-radius:9px; padding:10px 12px; }
  .hostlabel { font-size:12px; color:var(--muted); }
  .hostval { font-size:22px; font-weight:600; margin:2px 0 4px; }
  canvas { width:100%; height:180px; display:block; }
  pre { margin:0; padding:10px; background:#0b1020; border:1px solid var(--line);
        border-radius:8px; max-height:260px; overflow:auto; font-size:12px;
        font-family:ui-monospace,SFMono-Regular,Menlo,monospace; white-space:pre-wrap; }
  .warnlist { margin:0; padding-left:18px; font-size:12.5px; color:var(--warn); }
  .pill { font-size:11px; color:var(--muted); }
  .heat { color:var(--purple); }
</style>
</head>
<body>
<header>
  <h1>DivFuzz tuning — <span id="study">__STUDY__</span></h1>
  <select id="study-select" title="Rodada"></select>
  <span id="conn" class="muted">conectando…</span>
  <span id="status" class="badge b-pending">—</span>
  <span id="stage" class="muted"></span>
  <span id="risk" class="badge b-pending">—</span>
</header>
<main>
  <section id="cards" class="cards"></section>
  <section class="panel">
    <h2>Etapas</h2>
    <div id="stages" class="stages"></div>
    <div class="bar"><span id="overall" style="width:0%"></span></div>
    <div class="muted" id="overalltext"></div>
  </section>
  <section class="grid2">
    <div class="panel">
      <h2>Trial atual</h2>
      <div id="current"></div>
    </div>
    <div class="panel">
      <h2>Recursos</h2>
      <div class="hostgrid" id="host"></div>
    </div>
  </section>
  <section class="panel">
    <h2>Melhores candidatos</h2>
    <div class="grid2">
      <div><h2>Treino (screening)</h2><div id="best-train"></div></div>
      <div><h2>Refinamento</h2><div id="best-refine"></div></div>
      <div><h2>Validação (holdout)</h2><div id="best-val"></div></div>
    </div>
  </section>
  <section class="panel">
    <h2>Score por trial</h2>
    <canvas id="chart" width="1200" height="180"></canvas>
  </section>
  <section class="grid2">
    <div class="panel">
      <h2>Experimentos</h2>
      <div class="tablewrap" id="trials"></div>
    </div>
    <div class="panel">
      <h2>Avisos</h2>
      <div id="warnings" class="muted"></div>
      <h2 style="margin-top:14px">Log</h2>
      <pre id="log">—</pre>
    </div>
  </section>
</main>
<script>
let STUDY = "__STUDY__";
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
function fmtSecs(s) {
  if (s == null || isNaN(s)) return "—";
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s/3600), m = Math.floor((s%3600)/60), x = s%60;
  if (h) return `${h}h ${m}m`;
  if (m) return `${m}m ${x}s`;
  return `${x}s`;
}
function fmtTime(ts) { return ts ? new Date(ts*1000).toLocaleString() : "—"; }
function badge(status) {
  const cls = status === "running" ? "b-running" : status === "done" ? "b-done" :
              status === "failed" ? "b-failed" : status === "skipped" ? "b-skipped" : "b-pending";
  return `<span class="badge ${cls}">${esc(status || "—")}</span>`;
}
function bar(pct, color) {
  const v = Math.max(0, Math.min(100, Number(pct)||0));
  return `<div class="bar"><span style="width:${v}%;background:${color||"var(--run)"}"></span></div>`;
}
function paramsTable(p) {
  if (!p) return '<span class="muted">—</span>';
  return `<table><tbody>
    <tr><th>variant</th><td>${esc(p.variant)}</td><th>n</th><td class="num">${esc(p.n)}</td></tr>
    <tr><th>pm</th><td class="num">${esc(p.pm)}</td><th>dw</th><td class="num">${esc(p.dw)}</td></tr>
    <tr><th>uw</th><td class="num">${esc(p.uw)}</td><th>max_len</th><td class="num">${esc(p.max_individual_length)}</td></tr>
  </tbody></table>`;
}
function bestTable(rows) {
  if (!rows || !rows.length) return '<span class="muted">vazio</span>';
  const head = '<table><thead><tr><th>#</th><th class="num">score</th><th>variant</th><th class="num">n</th><th class="num">pm</th><th class="num">dw</th><th class="num">uw</th><th class="num">len</th><th class="num">trial</th></tr></thead><tbody>';
  const body = rows.map((r,i) => {
    const p = r.params || {};
    return `<tr><td>${i+1}</td><td class="num">${Number(r.score||0).toFixed(2)}</td>
      <td>${esc(p.variant)}</td><td class="num">${esc(p.n)}</td><td class="num">${esc(p.pm)}</td>
      <td class="num">${esc(p.dw)}</td><td class="num">${esc(p.uw)}</td>
      <td class="num">${esc(p.max_individual_length)}</td><td class="num">${esc(r.trial)}</td></tr>`;
  }).join("");
  return head + body + "</tbody></table>";
}
async function loadStudies() {
  try {
    const r = await fetch('/api/studies', {cache: "no-store"});
    if (!r.ok) return;
    let list = await r.json();
    if (!list.some(x => x.name === STUDY)) list.unshift({name: STUDY, label: STUDY, status: "?"});
    const sel = $("study-select");
    sel.innerHTML = list.map(x => `<option value="${esc(x.name)}" ${x.name === STUDY ? "selected" : ""}>${esc(x.label)} [${esc(x.status)}]</option>`).join("");
    sel.onchange = () => { location.search = "?study=" + encodeURIComponent(sel.value); };
  } catch (e) { /* ignore */ }
}

function render(data) {
  $("conn").textContent = "atualizado " + new Date().toLocaleTimeString();
  $("status").textContent = data.status || "—";
  $("status").className = "badge " + (data.status === "done" ? "b-done" : data.status === "failed" ? "b-failed" : "b-running");
  $("stage").textContent = data.stage ? ("etapa: " + data.stage) : "";
  const risk = data.risk || "unknown";
  $("risk").textContent = "risco: " + risk;
  $("risk").className = "badge " + (risk === "high" ? "b-failed" : risk === "medium" ? "b-skipped" : "b-done");

  const c = data.counts || {};
  const eta = data.eta || {};
  const doneTotal = (c.total_completed !== undefined) ? c.total_completed : (c.done ?? "—");
  const pendingTotal = (c.pending_total !== undefined) ? c.pending_total : (c.pending ?? "—");
  const bestAny = data.best?.validation?.[0]?.score ?? data.best?.refinement?.[0]?.score ?? data.best?.train?.[0]?.score;
  const cards = [
    ["concluídos", doneTotal, "ok"],
    ["pendentes", pendingTotal, "run"],
    ["rodando", c.running ?? "—", "run"],
    ["podados", c.pruned ?? "—", "warn"],
    ["falhas", c.failed ?? "—", "err"],
    ["melhor score", (bestAny ?? "—"), "ok"],
    ["decorrido", fmtSecs((Date.now()/1000) - (data.started_at || Date.now()/1000)), ""],
    ["ETA total", fmtSecs(eta.overall_seconds), "run"],
    ["previsão", fmtTime(eta.finish_at), ""],
  ];
  $("cards").innerHTML = cards.map(([l,v,cls]) => `<div class="card ${cls}"><div class="v">${esc(v)}</div><div class="l">${l}</div></div>`).join("");

  const now = Date.now()/1000;
  const stages = data.stages || [];
  $("stages").innerHTML = stages.map(s => {
    const target = Number(s.trials_target || 0), done = Number(s.trials_done || 0);
    const pct = target ? Math.min(100, 100*done/target) : (s.status === "done" ? 100 : 0);
    return `<div class="stage"><h3>${esc(s.name)} ${badge(s.status)}</h3>
      <div class="muted">${target ? `${done}/${target} trials` : (s.status || "")}</div>
      ${bar(pct, s.status === "done" ? "var(--ok)" : "var(--run)")}
      <div class="muted">ETA ${fmtSecs(s.eta_seconds)}</div></div>`;
  }).join("");

  const total = data.deadline_at ? Math.max(1, data.deadline_at - data.started_at) : 0;
  const elapsed = data.started_at ? Math.max(0, now - data.started_at) : 0;
  const pct = total ? Math.min(100, 100*elapsed/total) : 0;
  $("overall").style.width = pct + "%";
  $("overalltext").textContent = `tempo: ${fmtSecs(elapsed)} / ${fmtSecs(total)} (${pct.toFixed(1)}%) — deadline ${fmtTime(data.deadline_at)}`;

  const cur = data.current_trial;
  if (!cur) {
    $("current").innerHTML = '<span class="muted">nenhum trial em execução</span>';
  } else {
    const rp = cur.runs_total ? 100*cur.runs_done/cur.runs_total : 0;
    $("current").innerHTML = `<div class="muted">trial #${esc(cur.number)} · ${esc(cur.stage)} · ${esc(cur.label)}</div>
      ${paramsTable(cur.params)}
      <div class="muted">runs ${cur.runs_done}/${cur.runs_total}</div>${bar(rp)}
      <div class="muted">início ${fmtTime(cur.started_at)} · ETA ${fmtSecs(cur.eta_seconds)}</div>`;
  }

  const h = data.host || {};
  const hostCards = [
    ["CPU", h.cpu_percent != null ? h.cpu_percent + "%" : "—"],
    ["RAM", h.mem_percent != null ? h.mem_percent + "%" : "—"],
    ["RAM livre", h.mem_avail_mb != null ? Math.round(h.mem_avail_mb) + " MB" : "—"],
    ["load", h.load ? h.load.join(" / ") : "—"],
    ["CPUs", h.cpu_count ?? "—"],
    ["containers", Object.keys(data.containers || {}).length],
  ];
  $("host").innerHTML = hostCards.map(([l,v]) => `<div class="hostcard"><div class="hostlabel">${l}</div><div class="hostval">${esc(v)}</div></div>`).join("");

  $("best-train").innerHTML = bestTable(data.best?.train);
  $("best-refine").innerHTML = bestTable(data.best?.refinement);
  $("best-val").innerHTML = bestTable(data.best?.validation);

  const hist = (data.history || []).filter(r => r.stage === "screening" && r.score != null);
  drawChart(hist);

  const rows = (data.history || []).slice().reverse().slice(0, 60);
  const thead = '<table><thead><tr><th>trial</th><th>etapa</th><th>status</th><th class="num">score</th><th>variant</th><th class="num">n</th><th class="num">pm</th><th class="num">dw</th><th class="num">uw</th><th class="num">len</th><th class="num">duração</th></tr></thead><tbody>';
  const tbody = rows.map(r => {
    const p = r.params || {};
    return `<tr><td>${esc(r.parent_trial ?? r.trial)}</td><td>${esc(r.stage)}</td><td>${badge(r.status)}</td>
      <td class="num">${r.score != null ? Number(r.score).toFixed(2) : "—"}</td>
      <td>${esc(p.variant)}</td><td class="num">${esc(p.n)}</td><td class="num">${esc(p.pm)}</td>
      <td class="num">${esc(p.dw)}</td><td class="num">${esc(p.uw)}</td><td class="num">${esc(p.max_individual_length)}</td>
      <td class="num">${fmtSecs(r.duration_s)}</td></tr>`;
  }).join("");
  $("trials").innerHTML = thead + tbody + "</tbody></table>";

  const w = data.warnings || [];
  $("warnings").innerHTML = w.length ? `<ul class="warnlist">${w.map(x => `<li>${esc(x)}</li>`).join("")}</ul>` : '<span class="muted">nenhum</span>';
}

function drawChart(rows) {
  const cv = $("chart"), ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, pad = 28;
  ctx.clearRect(0,0,W,H);
  if (!rows.length) { ctx.fillStyle = "#8894ad"; ctx.font = "13px sans-serif"; ctx.fillText("sem trials concluídos", pad, H/2); return; }
  const xs = rows.map((r,i) => r.trial ?? i);
  const ys = rows.map(r => Number(r.score)||0);
  const minX = Math.min(...xs), maxX = Math.max(...xs, minX+1);
  const maxY = Math.max(100, ...ys);
  const x = v => pad + (W-2*pad) * (v-minX) / Math.max(1, maxX-minX);
  const y = v => H-pad - (H-2*pad) * v / maxY;
  ctx.strokeStyle = "#26304a"; ctx.lineWidth = 1;
  for (let i=0;i<=4;i++){ const yy=pad+(H-2*pad)*i/4; ctx.beginPath(); ctx.moveTo(pad,yy); ctx.lineTo(W-pad,yy); ctx.stroke(); }
  ctx.fillStyle = "#8894ad"; ctx.font = "11px sans-serif";
  ctx.fillText("0", 4, H-pad+4); ctx.fillText(String(Math.round(maxY)), 4, pad+4);
  ctx.fillStyle = "#4ea1ff";
  rows.forEach((r,i) => { ctx.beginPath(); ctx.arc(x(r.trial ?? i), y(Number(r.score)||0), 2.2, 0, 2*Math.PI); ctx.fill(); });
  let best = -1;
  ctx.strokeStyle = "#3fb950"; ctx.lineWidth = 2; ctx.beginPath();
  rows.forEach((r,i) => { best = Math.max(best, Number(r.score)||0); const xx=x(r.trial??i), yy=y(best); i?ctx.lineTo(xx,yy):ctx.moveTo(xx,yy); });
  ctx.stroke();
  ctx.fillStyle = "#3fb950"; ctx.fillText("melhor até agora", W-pad-110, pad+12);
}

async function refresh() {
  try {
    const r = await fetch(`/api/state?study=${encodeURIComponent(STUDY)}`, {cache:"no-store"});
    if (!r.ok) throw new Error("http " + r.status);
    render(await r.json());
    const lr = await fetch(`/api/log?study=${encodeURIComponent(STUDY)}&tail=120`, {cache:"no-store"});
    if (lr.ok) $("log").textContent = await lr.text();
  } catch (e) {
    $("conn").textContent = "desconectado: " + e.message;
  }
}
loadStudies();
refresh();
setInterval(refresh, 5000);
setInterval(loadStudies, 30000);
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description="DivFuzz tuning dashboard")
    ap.add_argument("--study", default="pilot-divfuzz")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()
    if args.selfcheck:
        _selfcheck()
        return
    Handler.study = args.study
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"tuning dashboard on http://{args.host}:{args.port}  study={args.study}  dir={study_dir(args.study)}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

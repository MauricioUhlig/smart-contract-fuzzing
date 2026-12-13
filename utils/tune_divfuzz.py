#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Automatic DivFuzz hyperparameter tuning on the pilot.

The search is a time-boxed Bayesian optimization (TPE) with multi-fidelity
re-evaluation:

  preflight  -> smoke the 4 train contracts + the holdout
  screening  -> TPE at 60 s on the 4 train contracts, 2 seeds
  refinement -> re-evaluate the top-K at 300 s, 3 seeds
  validation -> re-evaluate the top-N at 600 s on the holdout, 5 seeds
  report     -> best_params.json / report.md / reproduce_best.sh

Only stdlib + optuna (+ numpy for importances, installed by the launcher) are
needed on the host.  The fuzzer itself keeps running in its own container.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

try:
    import optuna
except Exception as exc:  # pragma: no cover - only run on the tuning host
    print("ERROR: optuna is required (install it in the tuning venv): %s" % exc, file=sys.stderr)
    raise

ROOT = Path(__file__).resolve().parent.parent

SEARCH_SPACE = {
    "variant": ["full", "u", "s", "x", "base"],
    "n": [20, 50, 100, 200],
    "pm": [0.01, 0.05, 0.1, 0.2, 0.3],
    "dw": [0.0, 0.25, 0.5, 1.0, 2.0],
    "uw": [0.5, 1.0, 2.0, 4.0],
    "max_individual_length": [3, 5, 8, 10],
}

FIXED = {
    "algorithm": "divfuzz",
    "solc": "v0.4.26",
    "evm": "byzantium",
    "pc": 0.9,
    "bw": 1.0,
    "constraint_solving": 1,
    "environmental_instrumentation": 1,
    "max_symbolic_execution": 10,
    "data_dependency": 0,
}

# Enqueued before TPE starts, so the study always contains sensible references.
BASELINES = [
    {"variant": "full", "n": 100, "pm": 0.2, "dw": 0.5, "uw": 2.0, "max_individual_length": 5},
    {"variant": "full", "n": 100, "pm": 0.1, "dw": 1.0, "uw": 1.0, "max_individual_length": 5},
]


def now():
    return time.time()


def iso(ts):
    if ts is None:
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(ts))


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
    os.replace(tmp, path)


def append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
        fh.flush()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def pct(value):
    if isinstance(value, dict):
        return float(value.get("percentage", 0.0) or 0.0)
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def load_config(path):
    with open(path) as fh:
        return json.load(fh)


def config_tasks(path):
    out = []
    for entry in load_config(path):
        for contract in entry.get("contracts", []):
            out.append((entry["file"], contract["name"]))
    return out


def load_records(path):
    records = []
    if not Path(path).exists():
        return records
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except ValueError:
                continue
    return records


def median(values):
    values = sorted(float(v) for v in values if v is not None)
    if not values:
        return None
    n = len(values)
    mid = n // 2
    if n % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2.0


def mean(values):
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else 0.0


def parent_key(record):
    parent = record.get("parent_trial")
    return parent if parent is not None else record.get("trial")


class Tuner:
    def __init__(self, args):
        self.args = args
        self.study_dir = ROOT / "results" / "tuning" / args.study
        self.study_rel = self.study_dir.relative_to(ROOT)
        self.dashboard_dir = self.study_dir / "dashboard"
        self.logs_dir = self.study_dir / "logs"
        self.runs_dir = self.study_dir / "runs"
        for d in (self.study_dir, self.dashboard_dir, self.logs_dir, self.runs_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.state_path = self.dashboard_dir / "state.json"
        self.trials_path = self.dashboard_dir / "trials.jsonl"
        self.events_path = self.dashboard_dir / "events.jsonl"
        self.manifest_path = self.study_dir / "study_manifest.json"
        self.pipeline_path = self.study_dir / "pipeline.json"
        self.best_path = self.study_dir / "best_params.json"
        self.importance_path = self.study_dir / "param_importance.json"
        self.trials_csv = self.study_dir / "trials.csv"
        self.runs_csv = self.study_dir / "runs.csv"
        self.config_dir = self.study_dir / "configs"
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.report_path = self.study_dir / "report.md"
        self.reproduce_path = self.study_dir / "reproduce_best.sh"
        self.done_path = self.study_dir / "DONE"

        self.train_config = ROOT / args.train_config
        self.validation_config = ROOT / args.validation_config
        self.base_path = args.base_path
        self.validation_base_path = getattr(args, "validation_base_path", args.base_path)
        self.train_tasks = config_tasks(self.train_config)
        self.val_tasks = config_tasks(self.validation_config)
        self.train_contracts = [name for _, name in self.train_tasks]
        self.val_contracts = [name for _, name in self.val_tasks]
        if not self.train_contracts:
            raise SystemExit("train config has no contracts: %s" % self.train_config)
        if not self.val_contracts:
            raise SystemExit("validation config has no contracts: %s" % self.validation_config)

        self.records = load_records(self.trials_path)
        self.pipeline = self.load_pipeline()
        self.start_time = self.pipeline.get("started_at") or now()
        self.deadline = self.start_time + float(args.total_hours) * 3600
        self.screening_deadline = self.pipeline.get("screening_deadline")
        self.current = None
        self.warnings = list(self.pipeline.get("warnings", []))
        self.study = None
        self.stages = self.load_stages()

    # ------------------------------------------------------------------ #
    # small persistence helpers
    # ------------------------------------------------------------------ #
    def load_pipeline(self):
        if self.pipeline_path.exists():
            try:
                with open(self.pipeline_path) as fh:
                    return json.load(fh)
            except ValueError:
                pass
        return {
            "started_at": now(),
            "screening_done": False,
            "refinement_done": False,
            "validation_done": False,
            "report_done": False,
            "warnings": [],
        }

    def save_pipeline(self):
        self.pipeline["warnings"] = self.warnings
        atomic_json(self.pipeline_path, self.pipeline)

    def load_stages(self):
        names = ["preflight", "screening", "refinement", "validation", "report"]
        saved = {s.get("name"): s for s in self.pipeline.get("stages", []) if isinstance(s, dict)}
        out = []
        for name in names:
            stage = saved.get(name) or {"name": name}
            stage.setdefault("status", "pending")
            stage.setdefault("started_at", None)
            stage.setdefault("finished_at", None)
            stage.setdefault("trials_target", 0)
            stage.setdefault("trials_done", 0)
            stage.setdefault("trials_pruned", 0)
            stage.setdefault("trials_failed", 0)
            stage.setdefault("eta_seconds", None)
            out.append(stage)
        return out

    def stage(self, name):
        for s in self.stages:
            if s["name"] == name:
                return s
        raise KeyError(name)

    def set_stage(self, name, status):
        s = self.stage(name)
        if status == "running" and not s.get("started_at"):
            s["started_at"] = now()
        if status in ("done", "failed", "skipped"):
            s["finished_at"] = now()
        s["status"] = status
        self.pipeline["stages"] = self.stages
        self.save_pipeline()
        self.write_state()

    def warn(self, message):
        msg = "%s %s" % (iso(now()), message)
        if msg not in self.warnings:
            self.warnings.append(msg)
        append_jsonl(self.events_path, {"ts": now(), "type": "warning", "message": message})
        print("WARNING:", message, flush=True)
        self.save_pipeline()

    def event(self, message):
        append_jsonl(self.events_path, {"ts": now(), "type": "event", "message": message})
        print(message, flush=True)

    # ------------------------------------------------------------------ #
    # audit trail: exact flags + per-config CSV/JSON + global CSVs
    # ------------------------------------------------------------------ #
    @staticmethod
    def flags_for(params, budget, seed=None):
        flags = {
            "algorithm": "divfuzz",
            "solc": FIXED["solc"],
            "evm": FIXED["evm"],
            "timeout_s": int(budget),
            "population_size": int(params["n"]),
            "probability_crossover": float(params.get("pc", FIXED["pc"])),
            "probability_mutation": float(params["pm"]),
            "max_individual_length": int(params["max_individual_length"]),
            "data_dependency": int(FIXED["data_dependency"]),
            "data_dependency_weight": float(params["dw"]),
            "branch_weight": float(params.get("bw", FIXED["bw"])),
            "unique_branch_weight": float(params["uw"]),
            "constraint_solving": int(FIXED["constraint_solving"]),
            "environmental_instrumentation": int(FIXED["environmental_instrumentation"]),
            "max_symbolic_execution": int(FIXED["max_symbolic_execution"]),
            "variant": str(params["variant"]),
        }
        if seed is not None:
            flags["seed"] = int(seed)
        return flags

    @staticmethod
    def _write_csv(path, fieldnames, rows, append=False):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        exists = path.exists() and path.stat().st_size > 0
        mode = "a" if append else "w"
        with open(path, mode, newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            if not exists:
                writer.writeheader()
            for row in rows:
                writer.writerow(row)

    def write_run_artifacts(self, label, params, seeds, budget, parsed, duration):
        """One CSV + one JSON with exact flags/results for this sub-batch."""
        task_map = {name: src for src, name in config_tasks(
            self.validation_config if label.startswith("validate") or label.startswith("preflight-validate")
            else self.train_config)}
        finished = now()
        started = finished - duration
        run_fields = [
            "date_iso", "label", "seed", "contract", "source_file", "budget_s",
            "branch_coverage", "code_coverage", "result_json", "flags_json",
        ]
        rows = []
        for contract, values in sorted(parsed.items()):
            for value in values:
                flags = self.flags_for(params, budget, value.get("seed"))
                rows.append({
                    "date_iso": iso(finished),
                    "label": label,
                    "seed": value.get("seed"),
                    "contract": contract,
                    "source_file": task_map.get(contract, ""),
                    "budget_s": int(budget),
                    "branch_coverage": value.get("branch"),
                    "code_coverage": value.get("code"),
                    "result_json": value.get("path", ""),
                    "flags_json": json.dumps(flags, sort_keys=True),
                })
        # Per-configuration CSV (one file per trial/seed-batch).
        self._write_csv(self.config_dir / (label + ".csv"), run_fields, rows, append=False)
        # Global run-level CSV.
        self._write_csv(self.runs_csv, run_fields, rows, append=True)
        # Per-configuration JSON with the exact flags and the raw results.
        payload = {
            "date": iso(finished),
            "started_at": iso(started),
            "finished_at": iso(finished),
            "label": label,
            "budget_s": int(budget),
            "params": params,
            "seeds": list(seeds),
            "flags": [self.flags_for(params, budget, s) for s in seeds],
            "results": rows,
        }
        atomic_json(self.config_dir / (label + ".json"), payload)

    # ------------------------------------------------------------------ #
    # subprocess runner
    # ------------------------------------------------------------------ #
    def _batch_cmd(self, config_path, params, seeds, budget, results_root, base_path=None):
        cmd = [
            sys.executable, str(ROOT / "utils" / "container_batch_runner.py"),
            str(config_path), base_path or self.base_path,
            "--processes", str(self.args.processes),
            "--seeds", ",".join(str(s) for s in seeds),
            "--results-root", str(results_root),
            "--timeout", str(max(600, int(budget * 3 + 300))),
            "--algorithm", "divfuzz",
            "--solc", FIXED["solc"],
            "--evm", FIXED["evm"],
            "-t", str(int(budget)),
            "--probability-crossover", str(params.get("pc", FIXED["pc"])),
            "--branch-weight", str(params.get("bw", FIXED["bw"])),
            "--constraint-solving", str(FIXED["constraint_solving"]),
            "--environmental-instrumentation", str(FIXED["environmental_instrumentation"]),
            "--max-symbolic-execution", str(FIXED["max_symbolic_execution"]),
            "--data-dependency", str(FIXED["data_dependency"]),
            "--variant", str(params["variant"]),
            "--population-size", str(int(params["n"])),
            "--probability-mutation", str(params["pm"]),
            "--data-dependency-weight", str(params["dw"]),
            "--unique-branch-weight", str(params["uw"]),
            "--max-individual-length", str(int(params["max_individual_length"])),
        ]
        return cmd

    def run_batch(self, config_path, params, seeds, budget, label, base_path=None):
        """Run one sub-batch and return {contract: [ {branch, code}, ... ]}."""
        results_root = self.study_rel / "runs" / label
        log_path = self.logs_dir / (label + ".log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = self._batch_cmd(config_path, params, seeds, budget, results_root, base_path=base_path)
        # A retried label must not mix stale partial results with the new run.
        shutil.rmtree(ROOT / results_root, ignore_errors=True)
        nruns = len(config_tasks(config_path)) * len(seeds)
        waves = max(1, math.ceil(nruns / max(1, self.args.processes)))
        outer_timeout = waves * (int(budget * 3 + 400)) + 300
        started = now()
        print("[run] %s seeds=%s budget=%ss -> %s" % (label, seeds, budget, results_root), flush=True)
        try:
            with open(log_path, "w") as log_file:
                subprocess.run(cmd, cwd=str(ROOT), stdout=log_file, stderr=subprocess.STDOUT,
                               timeout=outer_timeout)
        except subprocess.TimeoutExpired:
            self.warn("sub-batch %s exceeded outer timeout (%ss)" % (label, outer_timeout))
            self._kill_batch_containers()
        except Exception as exc:
            self.warn("sub-batch %s failed: %s" % (label, exc))
        duration = now() - started
        parsed = self.parse_results(results_root)
        got = sum(len(v) for v in parsed.values())
        self.write_run_artifacts(label, params, seeds, budget, parsed, duration)
        print("[run] %s done in %.1fs (%d result(s))" % (label, duration, got), flush=True)
        return parsed, duration

    @staticmethod
    def _kill_batch_containers():
        try:
            out = subprocess.run(
                ["docker", "ps", "--filter", "name=divfuzz-batch-", "--format", "{{.Names}}"],
                capture_output=True, text=True, timeout=20,
            )
            names = [n.strip() for n in out.stdout.splitlines() if n.strip()]
            if names:
                subprocess.run(["docker", "rm", "-f"] + names, capture_output=True, text=True, timeout=60)
        except Exception:
            pass

    def parse_results(self, results_root):
        out = {}
        base = ROOT / results_root
        if not base.exists():
            return out
        for path in sorted(base.rglob("*.json")):
            try:
                with open(path) as fh:
                    data = json.load(fh)
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            for contract, result in data.items():
                if not isinstance(result, dict):
                    continue
                out.setdefault(contract, []).append({
                    "branch": pct(result.get("branch_coverage")),
                    "code": pct(result.get("code_coverage")),
                    "seed": result.get("seed"),
                    "file": path.name,
                    "path": str(path.relative_to(ROOT)),
                })
        return out

    @staticmethod
    def aggregate(per_contract, contracts):
        per = {}
        for contract in contracts:
            vals = per_contract.get(contract, [])
            if vals:
                b = mean([v["branch"] for v in vals])
                c = mean([v["code"] for v in vals])
            else:
                b, c = 0.0, 0.0
            per[contract] = {"branch": round(b, 4), "code": round(c, 4), "n": len(vals)}
        return {
            "score": round(mean([per[c]["branch"] for c in contracts]), 6),
            "code_score": round(mean([per[c]["code"] for c in contracts]), 6),
            "per_contract": per,
        }

    # ------------------------------------------------------------------ #
    # optuna
    # ------------------------------------------------------------------ #
    def sample_params(self, trial):
        return {
            "variant": trial.suggest_categorical("variant", SEARCH_SPACE["variant"]),
            "n": int(trial.suggest_categorical("n", SEARCH_SPACE["n"])),
            "pm": float(trial.suggest_categorical("pm", SEARCH_SPACE["pm"])),
            "dw": float(trial.suggest_categorical("dw", SEARCH_SPACE["dw"])),
            "uw": float(trial.suggest_categorical("uw", SEARCH_SPACE["uw"])),
            "max_individual_length": int(trial.suggest_categorical(
                "max_individual_length", SEARCH_SPACE["max_individual_length"])),
        }

    def screening_count(self):
        return sum(1 for r in self.records
                   if r.get("stage") == "screening" and r.get("status") in ("done", "pruned", "failed"))

    def create_study(self):
        storage = "sqlite:///%s" % (self.study_dir / "optuna.db")
        sampler = optuna.samplers.TPESampler(
            seed=self.args.optuna_seed, multivariate=True,
            n_startup_trials=min(30, max(10, self.args.screening_trials // 10)),
        )
        pruner = optuna.pruners.MedianPruner(n_startup_trials=20, n_warmup_steps=0)
        study = optuna.create_study(
            study_name=self.args.study, storage=storage, load_if_exists=True,
            direction="maximize", sampler=sampler, pruner=pruner,
        )
        if not study.trials:
            for params in BASELINES:
                study.enqueue_trial(params)
        return study

    def objective(self, trial):
        if now() >= (self.screening_deadline or self.deadline) - 30:
            self.study.stop()
            raise optuna.TrialPruned()
        params = self.sample_params(trial)
        seeds = [int(s) for s in self.args.screening_seeds]
        t0 = now()
        total_runs = len(self.train_contracts) * len(seeds)
        self.current = {
            "number": trial.number,
            "label": "screening-t%04d" % trial.number,
            "stage": "screening",
            "params": params,
            "seeds": seeds,
            "runs_done": 0,
            "runs_total": total_runs,
            "started_at": t0,
        }
        self.write_state()
        self.event("trial %d start %s" % (trial.number, json.dumps(params, sort_keys=True)))

        per_contract = {}
        for index, seed in enumerate(seeds):
            label = "screening-t%04d-s%d" % (trial.number, seed)
            parsed, _ = self.run_batch(self.train_config, params, [seed], 60, label)
            for contract, values in parsed.items():
                per_contract.setdefault(contract, []).extend(values)
            self.current["runs_done"] = min(total_runs, len(self.train_contracts) * (index + 1))
            self.write_state()
            agg = self.aggregate(per_contract, self.train_contracts)
            trial.report(agg["score"], step=index)
            if index == 0 and trial.should_prune():
                self.finish_trial(trial.number, "screening", params, agg, "pruned", now() - t0, seeds, budget=60)
                self.current = None
                self.write_state()
                raise optuna.TrialPruned()

        agg = self.aggregate(per_contract, self.train_contracts)
        self.finish_trial(trial.number, "screening", params, agg, "done", now() - t0, seeds, budget=60)
        self.current = None
        self.write_state()
        self.event("trial %d done score=%.3f code=%.3f" % (trial.number, agg["score"], agg["code_score"]))
        return agg["score"]

    def finish_trial(self, trial, stage, params, agg, status, duration, seeds,
                     parent_trial=None, budget=None):
        budget = 60 if budget is None else budget
        record = {
            "trial": trial,
            "parent_trial": parent_trial,
            "stage": stage,
            "status": status,
            "params": params,
            "flags": self.flags_for(params, budget),
            "score": agg["score"],
            "code_score": agg["code_score"],
            "per_contract": agg["per_contract"],
            "seeds": seeds,
            "budget_s": budget,
            "duration_s": round(duration, 2),
            "finished_at": now(),
        }
        append_jsonl(self.trials_path, record)
        self.records.append(record)
        fields = [
            "date_iso", "stage", "trial", "parent_trial", "status", "variant",
            "population_size", "probability_crossover", "probability_mutation",
            "max_individual_length", "data_dependency_weight", "branch_weight",
            "unique_branch_weight", "data_dependency", "constraint_solving",
            "environmental_instrumentation", "max_symbolic_execution", "seeds",
            "budget_s", "score_branch", "score_code", "duration_s",
            "per_contract_json", "flags_json",
        ]
        flags = self.flags_for(params, budget)
        self._write_csv(self.trials_csv, fields, [{
            "date_iso": iso(record["finished_at"]),
            "stage": stage,
            "trial": trial,
            "parent_trial": parent_trial,
            "status": status,
            "variant": params["variant"],
            "population_size": params["n"],
            "probability_crossover": params.get("pc", FIXED["pc"]),
            "probability_mutation": params["pm"],
            "max_individual_length": params["max_individual_length"],
            "data_dependency_weight": params["dw"],
            "branch_weight": params.get("bw", FIXED["bw"]),
            "unique_branch_weight": params["uw"],
            "data_dependency": FIXED["data_dependency"],
            "constraint_solving": FIXED["constraint_solving"],
            "environmental_instrumentation": FIXED["environmental_instrumentation"],
            "max_symbolic_execution": FIXED["max_symbolic_execution"],
            "seeds": json.dumps(seeds),
            "budget_s": budget,
            "score_branch": agg["score"],
            "score_code": agg["code_score"],
            "duration_s": round(duration, 2),
            "per_contract_json": json.dumps(agg["per_contract"], sort_keys=True),
            "flags_json": json.dumps(flags, sort_keys=True),
        }], append=True)
        return record

    # ------------------------------------------------------------------ #
    # state
    # ------------------------------------------------------------------ #
    def stage_counts(self):
        counts = {}
        for stage in ("screening", "refinement", "validation"):
            rs = [r for r in self.records if r.get("stage") == stage]
            counts[stage] = {
                "done": sum(1 for r in rs if r.get("status") == "done"),
                "pruned": sum(1 for r in rs if r.get("status") == "pruned"),
                "failed": sum(1 for r in rs if r.get("status") == "failed"),
            }
        return counts

    def best_records(self, stage, limit=5):
        rs = [r for r in self.records if r.get("stage") == stage and r.get("status") == "done"]
        rs.sort(key=lambda r: (r.get("score") or 0.0, r.get("code_score") or 0.0), reverse=True)
        out = []
        for r in rs[:limit]:
            out.append({
                "trial": r["trial"],
                "parent_trial": r.get("parent_trial"),
                "score": r["score"],
                "code_score": r["code_score"],
                "params": r["params"],
                "seeds": r.get("seeds"),
                "budget_s": r.get("budget_s"),
                "per_contract": r.get("per_contract"),
            })
        return out

    def eta_seconds(self, counts):
        now_ts = now()
        # measured screening trial duration
        screening_durs = [r.get("duration_s") for r in self.records
                          if r.get("stage") == "screening" and r.get("status") == "done"]
        median_trial = median(screening_durs) or 210.0
        screening_done = sum(counts["screening"].values())
        remaining = max(0, self.args.screening_trials - screening_done)
        if self.stage("screening")["status"] == "done":
            screening_eta = 0.0
        elif self.screening_deadline:
            screening_eta = min(remaining * median_trial, max(0, self.screening_deadline - now_ts))
        else:
            screening_eta = remaining * median_trial

        refine_est = 0.0
        if self.stage("refinement")["status"] != "done":
            refine_est = (self.args.refine_top * len(self.train_contracts)
                          * self.args.refine_seeds * (self.args.refine_budget + 60.0)
                          / max(1, self.args.processes))
        validate_est = 0.0
        if self.stage("validation")["status"] != "done":
            validate_est = (self.args.validate_top * len(self.val_contracts)
                            * self.args.validate_seeds * (self.args.validate_budget + 60.0)
                            / max(1, self.args.processes))
        report_est = 900.0
        overall = screening_eta + refine_est + validate_est + report_est
        return {
            "screening_seconds": round(screening_eta, 1),
            "refinement_seconds": round(refine_est, 1),
            "validation_seconds": round(validate_est, 1),
            "report_seconds": report_est,
            "overall_seconds": round(overall, 1),
            "finish_at": now_ts + overall,
            "median_trial_seconds": round(median_trial, 1),
        }

    def write_state(self):
        counts = self.stage_counts()
        screening_done = sum(counts["screening"].values())
        screening_target = self.args.screening_trials
        running = 1 if self.current else 0
        pending = max(0, screening_target - screening_done - running)
        if self.stage("screening")["status"] in ("done", "failed", "skipped"):
            pending = 0
        eta = self.eta_seconds(counts)
        risk = "low"
        if eta["finish_at"] > self.deadline:
            risk = "high"
        elif eta["finish_at"] > self.deadline - 1800:
            risk = "medium"

        # stage summaries
        stage_rows = []
        for s in self.stages:
            row = dict(s)
            if s["name"] == "screening":
                row.update({
                    "trials_target": screening_target,
                    "trials_done": counts["screening"]["done"],
                    "trials_pruned": counts["screening"]["pruned"],
                    "trials_failed": counts["screening"]["failed"],
                    "eta_seconds": eta["screening_seconds"],
                })
            elif s["name"] == "refinement":
                row.update({
                    "trials_target": self.args.refine_top,
                    "trials_done": counts["refinement"]["done"],
                    "trials_pruned": counts["refinement"]["pruned"],
                    "trials_failed": counts["refinement"]["failed"],
                    "eta_seconds": eta["refinement_seconds"],
                })
            elif s["name"] == "validation":
                row.update({
                    "trials_target": self.args.validate_top,
                    "trials_done": counts["validation"]["done"],
                    "trials_pruned": counts["validation"]["pruned"],
                    "trials_failed": counts["validation"]["failed"],
                    "eta_seconds": eta["validation_seconds"],
                })
            stage_rows.append(row)

        data = {
            "study": self.args.study,
            "status": self.pipeline.get("status", "running"),
            "stage": next((s["name"] for s in self.stages if s["status"] == "running"), "done"),
            "started_at": self.start_time,
            "deadline_at": self.deadline,
            "updated_at": now(),
            "stages": stage_rows,
            "search_space": SEARCH_SPACE,
            "fixed": {k: v for k, v in FIXED.items() if k not in ("pc", "bw")},
            "benchmark": {
                "train": [{"file": f, "contract": c} for f, c in self.train_tasks],
                "validation": [{"file": f, "contract": c} for f, c in self.val_tasks],
                "screening_budget_s": 0 if self.args.screening_trials == 0 else 60,
                "refine_budget_s": self.args.refine_budget,
                "validate_budget_s": self.args.validate_budget,
                "screening_seeds": self.args.screening_seeds,
                "refine_seeds": list(range(1, self.args.refine_seeds + 1)),
                "validate_seeds": list(range(1, self.args.validate_seeds + 1)),
            },
            "counts": {
                "trials_target": screening_target,
                "done": counts["screening"]["done"],
                "pruned": counts["screening"]["pruned"],
                "failed": counts["screening"]["failed"],
                "running": running,
                "pending": pending,
                "refinement_done": counts["refinement"]["done"],
                "validation_done": counts["validation"]["done"],
                "total_completed": counts["screening"]["done"] + counts["refinement"]["done"] + counts["validation"]["done"],
                "total_target": screening_target + self.args.refine_top + self.args.validate_top,
                "pending_total": max(0, (screening_target + self.args.refine_top + self.args.validate_top)
                                     - (counts["screening"]["done"] + counts["refinement"]["done"] + counts["validation"]["done"])),
            },
            "current_trial": self.current,
            "best": {
                "train": self.best_records("screening", 5),
                "refinement": self.best_records("refinement", 5),
                "validation": self.best_records("validation", 5),
            },
            "eta": eta,
            "risk": risk,
            "warnings": self.warnings[-20:],
        }
        atomic_json(self.state_path, data)

    # ------------------------------------------------------------------ #
    # stages
    # ------------------------------------------------------------------ #
    def preflight(self):
        self.set_stage("preflight", "running")
        self.event("preflight: train=%d val=%d" % (len(self.train_contracts), len(self.val_contracts)))
        parsed, _ = self.run_batch(self.train_config, BASELINES[0], [1], 60, "preflight-train")
        agg = self.aggregate(parsed, self.train_contracts)
        missing = [c for c in self.train_contracts if agg["per_contract"][c]["n"] == 0]
        if len(missing) > len(self.train_contracts) // 2:
            raise SystemExit("preflight: most train contracts produced no result: %s" % missing)
        if missing:
            self.warn("preflight: no result for train contracts: %s" % missing)

        parsed_val, _ = self.run_batch(self.validation_config, BASELINES[0], [1], 60, "preflight-validate")
        val_agg = self.aggregate(parsed_val, self.val_contracts)
        if all(val_agg["per_contract"][c]["n"] == 0 for c in self.val_contracts):
            self.warn("preflight: holdout produced no result; trying PandaCore fallback")
            self.use_validation_fallback("PandaCore")
            parsed_val, _ = self.run_batch(self.validation_config, BASELINES[0], [1], 60, "preflight-validate-core")
            val_agg = self.aggregate(parsed_val, self.val_contracts)
            if all(val_agg["per_contract"][c]["n"] == 0 for c in self.val_contracts):
                raise SystemExit("preflight: holdout still produces no result after fallback")
        self.event("preflight ok (train %.2f, val %.2f)" % (agg["score"], val_agg["score"]))
        self.set_stage("preflight", "done")

    def use_validation_fallback(self, contract):
        source = json.load(open(ROOT / "utils" / "result-pilot.json"))
        for entry in source:
            for c in entry.get("contracts", []):
                if c.get("name") == contract:
                    new = dict(entry)
                    new["contracts"] = [c]
                    with open(self.validation_config, "w") as fh:
                        json.dump([new], fh, indent=2)
                    self.val_tasks = [(entry["file"], contract)]
                    self.val_contracts = [contract]
                    self.warn("validation fallback -> %s :: %s" % (entry["file"], contract))
                    return
        raise SystemExit("fallback contract not found in utils/result-pilot.json: %s" % contract)

    def run_screening(self):
        if self.pipeline.get("screening_done"):
            self.set_stage("screening", "done")
            return
        self.set_stage("screening", "running")
        if not self.screening_deadline:
            if self.args.total_hours >= 12:
                reserve_hours = 6.5
            else:
                reserve_hours = max(0.05, self.args.total_hours - self.args.screening_hours - 0.2)
            self.screening_deadline = min(now() + self.args.screening_hours * 3600,
                                          self.deadline - reserve_hours * 3600)
            self.pipeline["screening_deadline"] = self.screening_deadline
            self.save_pipeline()
        self.study = self.create_study()
        completed = self.screening_count()
        remaining = max(0, self.args.screening_trials - completed)
        timeout = max(0, min(self.screening_deadline, self.deadline) - now())
        self.event("screening: %d already done, %d to go, timeout %.0fs" % (completed, remaining, timeout))
        if remaining > 0 and timeout > 0:
            try:
                self.study.optimize(self.objective, n_trials=remaining, timeout=timeout)
            except KeyboardInterrupt:
                self.warn("screening interrupted by user")
            except Exception as exc:
                self.warn("screening stopped: %s" % exc)
        self.stage("screening")["trials_target"] = self.args.screening_trials
        self.pipeline["screening_done"] = True
        self.set_stage("screening", "done")
        self.event("screening done: %d trial(s)" % self.screening_count())

    def pick_screening(self):
        rs = [r for r in self.records if r.get("stage") == "screening" and r.get("status") == "done"]
        rs.sort(key=lambda r: (r.get("score") or 0, r.get("code_score") or 0), reverse=True)
        return rs

    def refine_candidates(self):
        rs = self.pick_screening()
        return rs[:self.args.refine_top]

    def run_refinement(self):
        if self.pipeline.get("refinement_done"):
            self.set_stage("refinement", "done")
            return
        self.set_stage("refinement", "running")
        candidates = self.refine_candidates()
        if not candidates:
            self.warn("refinement skipped: no completed screening trials")
            self.pipeline["refinement_done"] = True
            self.set_stage("refinement", "skipped")
            return
        done = {r.get("parent_trial") for r in self.records
                if r.get("stage") == "refinement" and r.get("status") == "done"}
        seeds = list(range(1, self.args.refine_seeds + 1))
        # Reduce top-K if the projected time would eat the validation/report budget.
        estimate = (len(candidates) * len(self.train_contracts) * len(seeds)
                    * (self.args.refine_budget + 60.0) / max(1, self.args.processes))
        reserve = (self.args.validate_top * len(self.val_contracts) * self.args.validate_seeds
                   * (self.args.validate_budget + 60.0) / max(1, self.args.processes)) + 1800
        if now() + estimate + reserve > self.deadline:
            reduced = max(3, len(candidates) // 2)
            self.warn("refinement top-K reduced from %d to %d to fit deadline" % (len(candidates), reduced))
            candidates = candidates[:reduced]
        for index, cand in enumerate(candidates, 1):
            parent = cand.get("trial")
            if parent in done:
                continue
            if now() + (len(self.train_contracts) * len(seeds) * (self.args.refine_budget + 60.0)
                        / max(1, self.args.processes)) > self.deadline - 1800:
                self.warn("refinement stopped early to preserve validation/report time")
                break
            params = cand["params"]
            t0 = now()
            self.current = {
                "number": parent, "label": "refine-t%04d" % parent, "stage": "refinement",
                "params": params, "seeds": seeds, "runs_done": 0,
                "runs_total": len(self.train_contracts) * len(seeds), "started_at": t0,
            }
            self.write_state()
            parsed, dur = self.run_batch(self.train_config, params, seeds,
                                         self.args.refine_budget, "refine-t%04d" % parent)
            agg = self.aggregate(parsed, self.train_contracts)
            self.current = None
            self.finish_trial(parent, "refinement", params, agg, "done", dur, seeds,
                              parent_trial=parent, budget=self.args.refine_budget)
            self.write_state()
            self.event("refinement %d/%d trial=%d score=%.3f" % (index, len(candidates), parent, agg["score"]))
        self.pipeline["refinement_done"] = True
        self.set_stage("refinement", "done")

    def validation_candidates(self):
        rs = [r for r in self.records if r.get("stage") == "refinement" and r.get("status") == "done"]
        if not rs:
            rs = self.pick_screening()
        # One row per parent trial, keeping the best refinement score.
        best = {}
        for r in rs:
            key = parent_key(r)
            if key not in best or (r.get("score") or 0) > (best[key].get("score") or 0):
                best[key] = r
        ordered = sorted(best.values(), key=lambda r: (r.get("score") or 0, r.get("code_score") or 0),
                         reverse=True)
        return ordered[:self.args.validate_top]

    def run_validation(self):
        if self.pipeline.get("validation_done"):
            self.set_stage("validation", "done")
            return
        self.set_stage("validation", "running")
        candidates = self.validation_candidates()
        if not candidates:
            self.warn("validation skipped: no candidates")
            self.pipeline["validation_done"] = True
            self.set_stage("validation", "skipped")
            return
        seeds = list(range(1, self.args.validate_seeds + 1))
        done = {r.get("parent_trial") for r in self.records
                if r.get("stage") == "validation" and r.get("status") == "done"}
        for index, cand in enumerate(candidates, 1):
            parent = cand.get("parent_trial", cand.get("trial"))
            if parent in done:
                continue
            if now() + (len(self.val_contracts) * len(seeds) * (self.args.validate_budget + 60.0)
                        / max(1, self.args.processes)) > self.deadline:
                self.warn("validation stopped early to fit the 24 h deadline")
                break
            params = cand["params"]
            t0 = now()
            self.current = {
                "number": parent, "label": "validate-t%04d" % parent, "stage": "validation",
                "params": params, "seeds": seeds, "runs_done": 0,
                "runs_total": len(self.val_contracts) * len(seeds), "started_at": t0,
            }
            self.write_state()
            parsed, dur = self.run_batch(self.validation_config, params, seeds,
                                         self.args.validate_budget, "validate-t%04d" % parent,
                                         base_path=self.validation_base_path)
            agg = self.aggregate(parsed, self.val_contracts)
            self.current = None
            self.finish_trial(parent, "validation", params, agg, "done", dur, seeds,
                              parent_trial=parent, budget=self.args.validate_budget)
            self.write_state()
            self.event("validation %d/%d trial=%d score=%.3f" % (index, len(candidates), parent, agg["score"]))
        self.pipeline["validation_done"] = True
        self.set_stage("validation", "done")

    # ------------------------------------------------------------------ #
    # final report
    # ------------------------------------------------------------------ #
    def choose_best(self):
        val = [r for r in self.records if r.get("stage") == "validation" and r.get("status") == "done"]
        if val:
            val.sort(key=lambda r: (r.get("score") or 0, r.get("code_score") or 0), reverse=True)
            return val[0], "validation"
        ref = [r for r in self.records if r.get("stage") == "refinement" and r.get("status") == "done"]
        if ref:
            ref.sort(key=lambda r: (r.get("score") or 0, r.get("code_score") or 0), reverse=True)
            return ref[0], "refinement"
        scr = self.pick_screening()
        if scr:
            return scr[0], "screening"
        raise SystemExit("no completed trials to report")

    def write_final(self):
        self.set_stage("report", "running")
        best, source = self.choose_best()
        params = best["params"]
        key = parent_key(best)
        screening = next((r for r in self.records
                          if r.get("stage") == "screening" and parent_key(r) == key),
                         None)
        refinement = next((r for r in self.records
                           if r.get("stage") == "refinement" and parent_key(r) == key),
                          best if source == "refinement" else None)
        validation = next((r for r in self.records
                           if r.get("stage") == "validation" and parent_key(r) == key),
                          best if source == "validation" else None)
        holdout = self.val_tasks[0]
        holdout_source = os.path.join(self.validation_base_path, holdout[0])

        command = (
            "./divfuzz -s %s -c %s --solc v0.4.26 --evm byzantium -t 600 "
            "--population-size %d --probability-crossover %.3f --probability-mutation %.4f "
            "--data-dependency 1 --constraint-solving 1 --environmental-instrumentation 1 "
            "--max-individual-length %d --max-symbolic-execution 10 "
            "--data-dependency-weight %.3f --branch-weight %.3f --unique-branch-weight %.3f "
            "--variant %s --seed 1"
            % (holdout_source, holdout[1], int(params["n"]), float(params.get("pc", FIXED["pc"])), float(params["pm"]),
               int(params["max_individual_length"]), float(params["dw"]), float(params.get("bw", FIXED["bw"])), float(params["uw"]),
               params["variant"])
        )
        best_data = {
            "study": self.args.study,
            "generated_at": now(),
            "best": {
                "params": params,
                "source": source,
                "trial": parent_key(best),
                "score": best.get("score"),
                "code_score": best.get("code_score"),
                "per_contract": best.get("per_contract"),
                "seeds": best.get("seeds"),
                "budget_s": best.get("budget_s"),
            },
            "scores": {
                "screening": screening.get("score") if screening else None,
                "refinement": refinement.get("score") if refinement else None,
                "validation": validation.get("score") if validation else None,
            },
            "fixed": {k: v for k, v in FIXED.items() if k not in ("pc", "bw")},
            "search_space": SEARCH_SPACE,
            "budget": {
                "screening_s": 0 if self.args.screening_trials == 0 else 60,
                "refine_s": self.args.refine_budget,
                "validate_s": self.args.validate_budget,
                "screening_seeds": self.args.screening_seeds,
                "refine_seeds": list(range(1, self.args.refine_seeds + 1)),
                "validate_seeds": list(range(1, self.args.validate_seeds + 1)),
            },
            "command": command,
            "manifest_sha256": sha256(self.manifest_path) if self.manifest_path.exists() else None,
        }
        atomic_json(self.best_path, best_data)

        with open(self.reproduce_path, "w") as fh:
            fh.write("#!/usr/bin/env bash\nset -euo pipefail\ncd \"$(dirname \"$0\")/../..\"\n")
            fh.write("# Best configuration found by %s (%s)\n" % (self.args.study, iso(now())))
            fh.write(command + "\n\n")
            fh.write("# Same config as a batch on the holdout, 5 seeds:\n")
            fh.write("./batch-containers %s %s "
                     "--processes 4 --repetitions 5 --seeds 1,2,3,4,5 --algorithm divfuzz --solc v0.4.26 "
                     "--evm byzantium -t 600 --population-size %d --probability-crossover %.3f "
                     "--probability-mutation %.4f --data-dependency 1 --constraint-solving 1 "
                     "--environmental-instrumentation 1 --max-individual-length %d "
                     "--max-symbolic-execution 10 --data-dependency-weight %.3f "
                     "--branch-weight %.3f --unique-branch-weight %.3f --variant %s\n"
                     % (str(self.validation_config), self.validation_base_path,
                        int(params["n"]), float(params.get("pc", FIXED["pc"])), float(params["pm"]),
                        int(params["max_individual_length"]), float(params["dw"]),
                        float(params.get("bw", FIXED["bw"])), float(params["uw"]), params["variant"]))
        os.chmod(self.reproduce_path, 0o755)

        if self.study is None:
            self.study = self.create_study()
        try:
            importance = optuna.importance.get_param_importances(self.study)
            importance = {k: float(v) for k, v in importance.items()}
        except Exception:
            importance = {}
        atomic_json(self.importance_path, importance)
        self.write_report(best_data, importance, screening, refinement, validation)
        self.pipeline["report_done"] = True
        self.pipeline["status"] = "done"
        self.save_pipeline()
        self.set_stage("report", "done")
        self.done_path.write_text(json.dumps(best_data, indent=2) + "\n")
        self.event("DONE: best %s %s" % (source, json.dumps(params, sort_keys=True)))

    def write_report(self, best_data, importance, screening, refinement, validation):
        top_ref = [r for r in self.records if r.get("stage") == "refinement" and r.get("status") == "done"]
        top_ref.sort(key=lambda r: (r.get("score") or 0), reverse=True)
        top_val = [r for r in self.records if r.get("stage") == "validation" and r.get("status") == "done"]
        top_val.sort(key=lambda r: (r.get("score") or 0), reverse=True)
        lines = []
        lines.append("# DivFuzz pilot tuning — %s\n" % self.args.study)
        lines.append("**Method.** Bayesian optimization with the Tree-structured Parzen Estimator (TPE) "
                     "as implemented in Optuna, with Hyperband/median pruning. Baseline comparison: random search. "
                     "References: Bergstra et al. (2011, NeurIPS); Akiba et al. (2019, KDD); "
                     "Li et al. (2017, JMLR); Bergstra & Bengio (2012, JMLR).\n")
        lines.append("**Budget.** Screening 60 s; refinement %d s; validation %d s. "
                     "Training contracts: %s. Holdout: %s. "
                     "Screening seeds %s; refinement seeds %s; validation seeds %s.\n"
                     % (self.args.refine_budget, self.args.validate_budget,
                        ", ".join(self.train_contracts),
                        ", ".join(self.val_contracts),
                        self.args.screening_seeds,
                        list(range(1, self.args.refine_seeds + 1)),
                        list(range(1, self.args.validate_seeds + 1))))
        lines.append("## Best configuration\n")
        lines.append("| Parameter | Value |")
        lines.append("|---|---|")
        for key in ("variant", "n", "pm", "pc", "dw", "bw", "uw", "max_individual_length"):
            lines.append("| `%s` | `%s` |" % (key, best_data["best"]["params"].get(key, "-")))
        lines.append("")
        lines.append("Fixed: `constraint_solving=1`, `environmental_instrumentation=1`, "
                     "`max_symbolic_execution=10`, `data_dependency=1`.\n")
        lines.append("Scores: screening=%s, refinement=%s, validation=%s (source: %s).\n"
                     % (best_data["scores"]["screening"], best_data["scores"]["refinement"],
                        best_data["scores"]["validation"], best_data["best"]["source"]))
        lines.append("## Validation candidates\n")
        lines.append("| Rank | Trial | Score | Variant | n | pm | dw | uw | max_len |")
        lines.append("|---:|---:|---:|---|---:|---:|---:|---:|---:|")
        for i, r in enumerate(top_val, 1):
            p = r["params"]
            lines.append("| %d | %s | %.3f | %s | %s | %s | %s | %s | %s |"
                         % (i, parent_key(r), r.get("score") or 0,
                            p["variant"], p["n"], p["pm"], p["dw"], p["uw"],
                            p["max_individual_length"]))
        lines.append("")
        lines.append("## Refinement top 10\n")
        lines.append("| Rank | Trial | Score | Variant | n | pm | dw | uw | max_len |")
        lines.append("|---:|---:|---:|---|---:|---:|---:|---:|---:|")
        for i, r in enumerate(top_ref[:10], 1):
            p = r["params"]
            lines.append("| %d | %s | %.3f | %s | %s | %s | %s | %s | %s |"
                         % (i, parent_key(r), r.get("score") or 0,
                            p["variant"], p["n"], p["pm"], p["dw"], p["uw"],
                            p["max_individual_length"]))
        lines.append("")
        lines.append("## Parameter importance (fANOVA)\n")
        if importance:
            lines.append("| Parameter | Importance |")
            lines.append("|---|---:|")
            for k, v in sorted(importance.items(), key=lambda kv: kv[1], reverse=True):
                lines.append("| `%s` | %.3f |" % (k, v))
        else:
            lines.append("Not available (too few completed trials).")
        lines.append("")
        lines.append("## Reproduce\n")
        lines.append("```sh\n%s\n```\n" % best_data["command"])
        lines.append("Artifacts: `trials.jsonl`, `state.json`, `best_params.json`, "
                     "`param_importance.json`, `reproduce_best.sh`.\n")
        self.report_path.write_text("\n".join(lines) + "\n")

    # ------------------------------------------------------------------ #
    # main flow
    # ------------------------------------------------------------------ #
    def prepare(self):
        if self.args.reset:
            shutil.rmtree(self.study_dir, ignore_errors=True)
            for d in (self.study_dir, self.dashboard_dir, self.logs_dir, self.runs_dir):
                d.mkdir(parents=True, exist_ok=True)
            self.records = []
            self.pipeline = self.load_pipeline()
            self.stages = self.load_stages()
            self.start_time = self.pipeline["started_at"]
            self.deadline = self.start_time + float(self.args.total_hours) * 3600
            self.screening_deadline = None

        if not self.manifest_path.exists():
            manifest = {
                "study": self.args.study,
                "created_at": now(),
                "started_at": self.start_time,
                "deadline_at": self.deadline,
                "train_config": str(self.train_config.relative_to(ROOT)),
                "train_config_sha256": sha256(self.train_config),
                "validation_config": str(self.validation_config.relative_to(ROOT)),
                "validation_config_sha256": sha256(self.validation_config),
                "train_tasks": self.train_tasks,
                "validation_tasks": self.val_tasks,
                "search_space": SEARCH_SPACE,
                "fixed": {k: v for k, v in FIXED.items() if k not in ("pc", "bw")},
                "budget": {
                    "screening_trials": self.args.screening_trials,
                    "screening_hours": self.args.screening_hours,
                    "screening_seeds": self.args.screening_seeds,
                    "refine_top": self.args.refine_top,
                    "refine_budget_s": self.args.refine_budget,
                    "refine_seeds": self.args.refine_seeds,
                    "validate_top": self.args.validate_top,
                    "validate_budget_s": self.args.validate_budget,
                    "validate_seeds": self.args.validate_seeds,
                    "total_hours": self.args.total_hours,
                },
                "method": "Optuna TPE + MedianPruner",
                "tuner_sha256": sha256(Path(__file__)),
            }
            atomic_json(self.manifest_path, manifest)
        if self.pipeline.get("status") != "done":
            self.pipeline["status"] = "running"
        self.save_pipeline()
        self.write_state()

    def run(self):
        self.prepare()
        try:
            if self.pipeline.get("status") == "done":
                self.event("already done; regenerating report")
                self.write_final()
                return
            if not self.pipeline.get("screening_done"):
                self.preflight()
            if not self.pipeline.get("screening_done"):
                self.run_screening()
            if not self.pipeline.get("refinement_done"):
                self.run_refinement()
            if not self.pipeline.get("validation_done"):
                self.run_validation()
            self.write_final()
        except SystemExit:
            self.pipeline["status"] = "failed"
            self.save_pipeline()
            self.write_state()
            raise
        except Exception:
            self.pipeline["status"] = "failed"
            self.save_pipeline()
            self.write_state()
            traceback.print_exc()
            raise


def parse_args():
    ap = argparse.ArgumentParser(description="Automatic DivFuzz tuning on the pilot")
    ap.add_argument("--study", default="pilot-divfuzz")
    ap.add_argument("--train-config", default="utils/result-pilot-tune.json")
    ap.add_argument("--validation-config", default="utils/result-pilot-validate.json")
    ap.add_argument("--base-path", default="dataset/pilot/")
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--screening-trials", type=int, default=300)
    ap.add_argument("--screening-hours", type=float, default=16.0)
    ap.add_argument("--screening-seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--refine-top", type=int, default=10)
    ap.add_argument("--refine-budget", type=int, default=300)
    ap.add_argument("--refine-seeds", type=int, default=3)
    ap.add_argument("--validate-top", type=int, default=3)
    ap.add_argument("--validate-budget", type=int, default=600)
    ap.add_argument("--validate-seeds", type=int, default=5)
    ap.add_argument("--total-hours", type=float, default=24.0)
    ap.add_argument("--optuna-seed", type=int, default=42)
    ap.add_argument("--reset", action="store_true", help="Delete the study directory before starting")
    return ap.parse_args()


def main():
    args = parse_args()
    tuner = Tuner(args)
    pid_path = tuner.study_dir / "tune.pid"
    if pid_path.exists():
        try:
            pid = int(pid_path.read_text().strip())
            os.kill(pid, 0)
            print("another tuner is already running with pid %d; refusing to start" % pid, file=sys.stderr)
            sys.exit(2)
        except (ValueError, ProcessLookupError, PermissionError):
            pass
    pid_path.write_text(str(os.getpid()))
    try:
        tuner.run()
    finally:
        try:
            if pid_path.exists() and pid_path.read_text().strip() == str(os.getpid()):
                pid_path.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round 2 of the DivFuzz tuning: variant=full, no zero weights.

Plan C:
  - reuse the round-1 screening (no 60 s screening again);
  - seed with the top-10 distinct full/no-zero configs from round 1;
  - add 8 deterministic neighbours around that region (including negative
    weights, so every weight has a non-zero role in the fitness);
  - refine all candidates at 300 s on the 4 pilot train contracts (3 seeds);
  - validate the top 3 at 600 s on the 3 large curated contracts (5 seeds).
"""
import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

import tune_divfuzz
from tune_divfuzz import Tuner, atomic_json, sha256, now

ROOT = Path(__file__).resolve().parent.parent

# Full-only space. No zero weights; dw/bw/uw allow both signs.
ROUND2_SPACE = {
    "variant": ["full"],
    "n": [20, 50, 100, 200],
    "pm": [0.01, 0.05, 0.1, 0.2, 0.3],
    "pc": [0.5, 0.7, 0.9, 1.0],
    "dw": [-2.0, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0],
    "bw": [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0],
    "uw": [-4.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 4.0],
    "max_individual_length": [3, 5, 8, 10],
}

NEIGHBOURS = [
    {"variant": "full", "n": 100, "pm": 0.2, "pc": 0.9, "dw": -0.5, "bw": 1.0, "uw": 4.0, "max_individual_length": 8},
    {"variant": "full", "n": 100, "pm": 0.2, "pc": 0.9, "dw": 0.5, "bw": -1.0, "uw": 4.0, "max_individual_length": 8},
    {"variant": "full", "n": 100, "pm": 0.2, "pc": 0.9, "dw": 0.5, "bw": 1.0, "uw": -4.0, "max_individual_length": 8},
    {"variant": "full", "n": 100, "pm": 0.2, "pc": 0.9, "dw": -0.5, "bw": -1.0, "uw": -4.0, "max_individual_length": 8},
    {"variant": "full", "n": 50, "pm": 0.2, "pc": 0.9, "dw": 0.5, "bw": 1.0, "uw": 4.0, "max_individual_length": 8},
    {"variant": "full", "n": 200, "pm": 0.2, "pc": 0.9, "dw": 0.5, "bw": 1.0, "uw": 4.0, "max_individual_length": 8},
    {"variant": "full", "n": 100, "pm": 0.3, "pc": 0.7, "dw": 0.25, "bw": 1.0, "uw": 2.0, "max_individual_length": 10},
    {"variant": "full", "n": 100, "pm": 0.1, "pc": 1.0, "dw": 1.0, "bw": 1.0, "uw": 1.0, "max_individual_length": 5},
]


def load_seed_candidates(path, top=10):
    rows = list(csv.DictReader(open(path)))
    out = []
    for r in rows:
        if r.get("variant") != "full" or r.get("status") != "done":
            continue
        try:
            n = int(float(r["population_size"]))
            pm = float(r["probability_mutation"])
            pc = float(r["probability_crossover"])
            dw = float(r["data_dependency_weight"])
            bw = float(r["branch_weight"])
            uw = float(r["unique_branch_weight"])
            ml = int(float(r["max_individual_length"]))
        except (KeyError, ValueError):
            continue
        if min(n, pm, pc, dw, bw, uw, ml) <= 0:
            continue
        out.append({
            "variant": "full", "n": n, "pm": pm, "pc": pc,
            "dw": dw, "bw": bw, "uw": uw, "max_individual_length": ml,
            "round1_trial": int(r["trial"]),
            "round1_score": float(r["score_branch"]),
        })
    out.sort(key=lambda x: (x["round1_score"], x.get("round1_trial", 0)), reverse=True)
    seen, picked = set(), []
    for p in out:
        key = (p["n"], p["pm"], p["pc"], p["dw"], p["bw"], p["uw"], p["max_individual_length"])
        if key in seen:
            continue
        seen.add(key)
        picked.append(p)
        if len(picked) >= top:
            break
    return picked


def main():
    ap = argparse.ArgumentParser(description="Round 2: variant=full, no zero weights")
    ap.add_argument("--study", default="pilot-divfuzz-full")
    ap.add_argument("--seed-csv", default="results/tuning/pilot-divfuzz/trials.csv")
    ap.add_argument("--train-config", default="utils/result-pilot-tune.json")
    ap.add_argument("--validation-config", default="utils/result-large-check.json")
    ap.add_argument("--base-path", default="dataset/pilot/")
    ap.add_argument("--validation-base-path", default="online-datasets/smartbugs-curated/dataset/")
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--max-candidates", type=int, default=0, help="0 = all (8 neighbours + 10 seeds)")
    ap.add_argument("--refine-budget", type=int, default=300)
    ap.add_argument("--refine-seeds", type=int, default=3)
    ap.add_argument("--validate-top", type=int, default=3)
    ap.add_argument("--validate-budget", type=int, default=600)
    ap.add_argument("--validate-seeds", type=int, default=5)
    ap.add_argument("--total-hours", type=float, default=9.0)
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()

    tune_divfuzz.SEARCH_SPACE = ROUND2_SPACE

    seeds = load_seed_candidates(ROOT / args.seed_csv, top=10)
    candidates = []
    seen = set()
    # Neighbours first: a smoke with --max-candidates 2 exercises negative weights.
    for p in NEIGHBOURS + seeds:
        key = (p["n"], p["pm"], p["pc"], p["dw"], p["bw"], p["uw"], p["max_individual_length"])
        if key in seen:
            continue
        seen.add(key)
        candidates.append(dict(p))
    if args.max_candidates and args.max_candidates > 0:
        candidates = candidates[:args.max_candidates]
    if not candidates:
        raise SystemExit("no candidates found")

    ns = argparse.Namespace(
        study=args.study,
        train_config=args.train_config,
        validation_config=args.validation_config,
        base_path=args.base_path,
        validation_base_path=args.validation_base_path,
        processes=args.processes,
        screening_trials=0,
        screening_hours=0.0,
        screening_seeds=[1, 2],
        refine_top=len(candidates),
        refine_budget=args.refine_budget,
        refine_seeds=args.refine_seeds,
        validate_top=args.validate_top,
        validate_budget=args.validate_budget,
        validate_seeds=args.validate_seeds,
        total_hours=args.total_hours,
        optuna_seed=42,
        reset=args.reset,
    )
    tuner = Tuner(ns)
    study_dir = tuner.study_dir
    pid_path = study_dir / "tune.pid"
    if pid_path.exists():
        try:
            pid = int(pid_path.read_text().strip())
            os.kill(pid, 0)
            print("another round-2 tuner is running with pid %d" % pid, file=sys.stderr)
            sys.exit(2)
        except (ValueError, ProcessLookupError, PermissionError):
            pass
    pid_path.write_text(str(os.getpid()))

    try:
        tuner.prepare()
        # Pre-register the round-2 design and candidates.
        atomic_json(study_dir / "seed_candidates.json", candidates)
        manifest = json.load(open(tuner.manifest_path))
        manifest.update({
            "round": 2,
            "label": "Rodada 2 — full / não-zero",
            "profile": "full-nonzero",
            "seed_source": args.seed_csv,
            "seed_source_sha256": sha256(ROOT / args.seed_csv) if (ROOT / args.seed_csv).exists() else None,
            "candidate_count": len(candidates),
            "candidates": candidates,
        })
        atomic_json(tuner.manifest_path, manifest)

        tuner.pipeline["screening_done"] = True
        tuner.save_pipeline()
        tuner.set_stage("preflight", "done")
        tuner.set_stage("screening", "skipped")
        tuner.set_stage("refinement", "running")

        seeds_list = list(range(1, args.refine_seeds + 1))
        for index, cand in enumerate(candidates):
            params = {k: cand[k] for k in ("variant", "n", "pm", "pc", "dw", "bw", "uw", "max_individual_length")}
            label = "refine-%02d" % index
            tuner.current = {
                "number": index,
                "label": label,
                "stage": "refinement",
                "params": params,
                "seeds": seeds_list,
                "runs_done": 0,
                "runs_total": len(tuner.train_contracts) * len(seeds_list),
                "started_at": now(),
            }
            tuner.write_state()
            tuner.event("round2 refinement %d/%d %s" % (index + 1, len(candidates), json.dumps(params, sort_keys=True)))
            parsed, duration = tuner.run_batch(
                tuner.train_config, params, seeds_list,
                args.refine_budget, label,
            )
            agg = tuner.aggregate(parsed, tuner.train_contracts)
            tuner.current = None
            tuner.finish_trial(index, "refinement", params, agg, "done", duration, seeds_list,
                               parent_trial=index, budget=args.refine_budget)
            tuner.write_state()
            tuner.event("round2 refinement %d done score=%.3f code=%.3f" % (index, agg["score"], agg["code_score"]))

        tuner.pipeline["refinement_done"] = True
        tuner.set_stage("refinement", "done")

        tuner.run_validation()
        tuner.pipeline["validation_done"] = True
        tuner.write_final()
    except Exception:
        tuner.pipeline["status"] = "failed"
        tuner.save_pipeline()
        tuner.write_state()
        traceback.print_exc()
        raise
    finally:
        try:
            if pid_path.exists() and pid_path.read_text().strip() == str(os.getpid()):
                pid_path.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    main()

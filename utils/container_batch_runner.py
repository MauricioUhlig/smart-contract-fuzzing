#!/usr/bin/env python3
"""
Run every (file, contract) task of a batch config in its own isolated container.

Unlike parallel_batch_runner.py (one container, N child processes sharing its
cgroup), this dispatches one `docker compose run` per task, so every run gets the
same hard budget defined by the compose service (FUZZ_CPUS / FUZZ_MEM). Runs at
most --processes containers at a time.

Runs on the HOST (it drives the Docker CLI), not inside the fuzzer image.
"""

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_config(path):
    with open(path) as f:
        return json.load(f)


def get_algorithm(extra_args):
    algorithm = "confuzzius"
    for i, arg in enumerate(extra_args):
        if arg == "--algorithm" and i + 1 < len(extra_args):
            algorithm = extra_args[i + 1]
        elif arg.startswith("--algorithm="):
            algorithm = arg.split("=", 1)[1]
    return algorithm


def collect_tasks(config):
    for file_config in config:
        source_file = file_config.get("file")
        for contract in file_config.get("contracts", []):
            name = contract.get("name")
            if source_file and name:
                yield source_file, name


def _docker_info(fmt):
    try:
        return subprocess.check_output(["docker", "info", "--format", fmt], text=True).strip()
    except Exception:
        return None


def _parse_mem(value):
    value = value.strip().lower()
    multiplier = 1024 ** 3 if value.endswith("g") else 1024 ** 2 if value.endswith("m") else 1
    try:
        return int(float(value.rstrip("gm")) * multiplier)
    except ValueError:
        return None


def run_task(index, base_path, source_file, contract_name, repetition, batch_id, extra_args, timeout):
    algorithm = get_algorithm(extra_args)
    stem = source_file.replace("/", "-").replace(".sol", "")
    result = ROOT / "results" / algorithm / f"{stem}-{contract_name}-{batch_id}-run{repetition:02d}.json"
    result.parent.mkdir(parents=True, exist_ok=True)
    log_path = result.with_suffix(".log")

    name = "divfuzz-batch-" + uuid.uuid4().hex[:10]
    cmd = [
        "docker", "compose", "run", "--rm", "--no-deps", "--name", name, "fuzzer",
        "--source", os.path.join(base_path, source_file),
        "--contract", contract_name,
        "-r", str(result.relative_to(ROOT)),
        *extra_args,
    ]

    start = time.time()
    with open(log_path, "w") as log_file:
        try:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=log_file, stderr=subprocess.STDOUT, timeout=timeout)
            ok = proc.returncode == 0 and result.exists()
            error = None if ok else f"exit code {proc.returncode} (see {log_path.name})"
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            ok, error = False, f"timeout after {timeout}s"

    return {
        "source_file": source_file,
        "contract": contract_name,
        "repetition": repetition,
        "success": ok,
        "error": error,
        "seconds": time.time() - start,
        "log": log_path.name,
    }


def main():
    parser = argparse.ArgumentParser(description="One container per contract (isonomic resources)")
    parser.add_argument("json_file", help="Batch config produced by ./parse")
    parser.add_argument("base_path", help="Prefix for the config's relative source paths")
    parser.add_argument("--processes", "-p", type=int, help="Max concurrent containers (default: VM CPUs / FUZZ_CPUS)")
    parser.add_argument("--repetitions", "-R", type=int, default=1, help="Runs per contract, isolated in distinct files (default: 1)")
    parser.add_argument("--timeout", type=int, default=21600, help="Wall-clock timeout per task in seconds (default: 21600)")
    args, extra_args = parser.parse_known_args()

    config = load_config(args.json_file)
    tasks = [(src, name, rep)
             for src, name in collect_tasks(config)
             for rep in range(args.repetitions)]
    if not tasks:
        print("No valid tasks found in configuration")
        sys.exit(1)

    per_run_cpus = int(os.environ.get("FUZZ_CPUS", "2"))
    per_run_mem = os.environ.get("FUZZ_MEM", "3g")
    vm_cpus = _docker_info("{{.NCPU}}")
    workers = args.processes or max(1, (int(vm_cpus) // per_run_cpus) if vm_cpus else 1)
    workers = min(workers, len(tasks))

    if shutil.which("docker") is None:
        print("docker not found in PATH")
        sys.exit(1)
    # Build the image / create the compose network once, so parallel runs don't race doing it.
    warmup = subprocess.run(["docker", "compose", "run", "--rm", "--no-deps", "--entrypoint", "true", "fuzzer"],
                            cwd=ROOT, capture_output=True, text=True)
    if warmup.returncode != 0:
        print(warmup.stdout)
        print(warmup.stderr)
        sys.exit(1)

    print(f"{len(tasks)} tasks | {workers} at a time | {args.repetitions} run(s)/contract | "
          f"per-run cpus={per_run_cpus} mem={per_run_mem} (VM cpus={vm_cpus or '?'})")
    vm_mem = _docker_info("{{.MemTotal}}")
    wanted_mem = _parse_mem(per_run_mem)
    if vm_mem and wanted_mem and workers * wanted_mem > int(vm_mem):
        print(f"WARNING: {workers} x {per_run_mem} exceeds VM memory ({int(vm_mem) // 1024**3} GiB); "
              f"lower --processes or raise the colima memory")

    batch_id = time.strftime("%Y%m%d-%H%M%S")
    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(run_task, i, args.base_path, src, name, rep, batch_id, extra_args, args.timeout): (src, name)
            for i, (src, name, rep) in enumerate(tasks)
        }
        for future in concurrent.futures.as_completed(futures):
            r = future.result()
            status = "ok" if r["success"] else "FAILED"
            print(f"[{status}] {r['source_file']} -> {r['contract']} run{r['repetition']:02d} "
                  f"({r['seconds']:.1f}s) {r['error'] or ''}".rstrip())
            failures += 0 if r["success"] else 1

    print(f"\nSummary: {len(tasks) - failures}/{len(tasks)} succeeded")
    sys.exit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()

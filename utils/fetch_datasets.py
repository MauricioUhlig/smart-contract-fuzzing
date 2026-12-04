#!/usr/bin/env python3
"""
Fetch external datasets at the commits pinned in datasets.lock.json.

Usage (host-side; needs git + python3):
    ./fetch-datasets                 # fetch/checkout the pinned commit + regenerate P1/P2 config
    ./fetch-datasets --check         # verify only (no writes)
    ./fetch-datasets --update        # bump the lock to the remote main tip (asks for confirmation)
    ./fetch-datasets --no-config     # do not regenerate the batch config

The dataset itself lives in online-datasets/ (gitignored); the lock file is versioned.
"""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / "datasets.lock.json"


def die(msg):
    print("error: " + msg, file=sys.stderr)
    sys.exit(1)


def load_lock():
    if not LOCK.exists():
        die(f"missing {LOCK}")
    return json.loads(LOCK.read_text())


def save_lock(data):
    LOCK.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def git(dest, *args):
    return subprocess.run(
        ["git", "-C", str(dest), *args], check=True, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ).stdout.strip()


def remote_branch_sha(url, branch="main"):
    out = subprocess.check_output(["git", "ls-remote", url, f"refs/heads/{branch}"], text=True)
    for line in out.splitlines():
        sha, ref = line.split()
        if ref == f"refs/heads/{branch}":
            return sha
    die(f"branch {branch} not found at {url}")


def head_sha(dest):
    if not (dest / ".git").exists():
        return None
    return git(dest, "rev-parse", "HEAD")


def commit_date(dest, sha):
    out = subprocess.run(
        ["git", "-C", str(dest), "show", "-s", "--format=%cs", sha],
        check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ).stdout
    return out.strip()


def ensure_repo(entry):
    dest = ROOT / entry["dest"]
    commit = entry["commit"]
    url = entry["url"]

    if (dest / ".git").exists():
        if head_sha(dest) == commit:
            print(f"[{entry['name']}] already at {commit[:12]}")
            return dest
        print(f"[{entry['name']}] fetching {commit[:12]} ...")
        git(dest, "fetch", "--prune", "origin")
        try:
            git(dest, "checkout", "--force", commit)
        except subprocess.CalledProcessError:
            # The pinned commit may not be reachable from the fetched refs.
            subprocess.run(["git", "-C", str(dest), "fetch", "origin", commit], check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            git(dest, "checkout", "--force", commit)
    else:
        if dest.exists() and any(dest.iterdir()):
            die(f"{dest} exists but is not a git checkout; move it away first")
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{entry['name']}] cloning {url} ...")
        subprocess.run(["git", "clone", "-q", url, str(dest)], check=True)
        git(dest, "checkout", "--force", commit)

    actual = head_sha(dest)
    if actual != commit:
        die(f"{dest}: HEAD is {actual}, expected {commit}")
    return dest


def dataset_stats(entry, dest):
    dataset_dir = dest / entry["dataset_dir"]
    sol = sorted(dataset_dir.rglob("*.sol"))
    cats = Counter(p.relative_to(dataset_dir).parts[0] for p in sol if len(p.relative_to(dataset_dir).parts) > 1)
    ann_rel = entry.get("annotation_manifest")
    annotations = None
    if ann_rel:
        ann_path = dest / ann_rel
        if ann_path.exists():
            annotations = json.loads(ann_path.read_text())
    return sol, cats, annotations


def verify(entry, dest):
    commit = entry["commit"]
    actual = head_sha(dest)
    if actual != commit:
        die(f"{entry['name']}: HEAD {actual} != pinned {commit}")

    sol, cats, annotations = dataset_stats(entry, dest)
    if len(sol) != entry["expected_sol"]:
        die(f"{entry['name']}: found {len(sol)} .sol, expected {entry['expected_sol']}")
    if dict(cats) != entry["categories"]:
        die(f"{entry['name']}: category counts differ:\n  got={dict(cats)}\n  lock={entry['categories']}")

    if annotations is not None and len(annotations) != entry["expected_sol"]:
        die(f"{entry['name']}: {len(annotations)} annotation entries != {entry['expected_sol']}")

    return sol, cats, annotations


def regenerate_config(entry, dest):
    dataset_dir = dest / entry["dataset_dir"]
    parser = ROOT / "utils" / "solidity_parser.py"
    out = ROOT / "utils" / "result-smartbugs-curated.json"
    subprocess.run(
        [sys.executable, str(parser), str(dataset_dir), "--json", "--entrypoints", "--output", str(out)],
        check=True,
    )
    cfg = json.loads(out.read_text())
    tasks = sum(len(e.get("contracts", [])) for e in cfg)
    print(f"[{entry['name']}] config {out.relative_to(ROOT)}: {len(cfg)} files / {tasks} tasks (--entrypoints)")
    return len(cfg), tasks


def fmt_stats(entry, sol, cats, annotations):
    print(f"dataset: {entry['name']} @ {entry['commit']}")
    print(f"  files: {len(sol)}")
    print("  categories: " + ", ".join(f"{k}={v}" for k, v in sorted(cats.items())))
    if annotations is not None:
        total = sum(len(a.get("vulnerabilities", [])) for a in annotations)
        annotated = sum(1 for a in annotations if a.get("vulnerabilities"))
        print(f"  annotations: {total} (in {annotated} files, manifest={entry.get('annotation_manifest')})")


def choose_entry(lock, name):
    if name not in lock:
        die(f"dataset {name!r} not in {LOCK.name}; known: {', '.join(lock)}")
    entry = dict(lock[name])
    entry["name"] = name
    return entry


def update_lock(entry, lock):
    remote = remote_branch_sha(entry["url"])
    current = entry["commit"]
    print(f"current: {current}")
    print(f"main:    {remote}")
    if remote == current:
        print("already up to date")
        return False
    try:
        answer = input("update the pinned commit to the main tip? type 'yes': ").strip()
    except EOFError:
        answer = ""
    if answer != "yes":
        print("update cancelled")
        sys.exit(1)

    # Clone/fetch so we can read the commit date and refresh the counts before rewriting the lock.
    dest = ensure_repo({**entry, "commit": remote})
    date = commit_date(dest, remote)
    sol, cats, _ = dataset_stats(entry, dest)
    entry["commit"] = remote
    entry["commit_date"] = date
    entry["expected_sol"] = len(sol)
    entry["categories"] = dict(sorted(cats.items()))
    lock[entry["name"]] = {k: v for k, v in entry.items() if k != "name"}
    save_lock(lock)
    print(f"lock updated to {remote} ({date}); files={len(sol)}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Fetch external datasets pinned in datasets.lock.json")
    parser.add_argument("--dataset", default="smartbugs-curated", help="Dataset name in the lock file")
    parser.add_argument("--check", action="store_true", help="Verify only (no writes)")
    parser.add_argument("--update", action="store_true", help="Bump the pinned commit to the remote main tip")
    parser.add_argument("--no-config", action="store_true", help="Do not regenerate utils/result-smartbugs-curated.json")
    args = parser.parse_args()

    lock = load_lock()
    entry = choose_entry(lock, args.dataset)

    if args.update:
        update_lock(entry, lock)
        entry = choose_entry(lock, args.dataset)

    if args.check:
        dest = ROOT / entry["dest"]
        if not (dest / ".git").exists():
            die(f"{dest} missing; run ./fetch-datasets first")
        sol, cats, annotations = verify(entry, dest)
        fmt_stats(entry, sol, cats, annotations)
        print("check OK")
        return

    dest = ensure_repo(entry)
    sol, cats, annotations = verify(entry, dest)
    fmt_stats(entry, sol, cats, annotations)

    if not args.no_config:
        regenerate_config(entry, dest)


if __name__ == "__main__":
    main()

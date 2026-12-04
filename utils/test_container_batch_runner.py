#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Self-check for the per-repetition seed policy (N1).

Run from the repo root: python3 utils/test_container_batch_runner.py
It does not start Docker: subprocess.run is stubbed.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import utils.container_batch_runner as cbr


class FakeState:
    def __init__(self):
        self.events = []

    def start(self, *args):
        self.events.append(("start", args))

    def finish(self, *args):
        self.events.append(("finish", args))


def test_strip_seed():
    assert cbr._strip_seed(["--seed", "42", "-t", "60"]) == ["-t", "60"]
    assert cbr._strip_seed(["--seed=7", "-g", "20"]) == ["-g", "20"]
    assert cbr._strip_seed(["-t", "60"]) == ["-t", "60"]


def test_batch_state_seeds(tmp):
    cbr.ROOT = Path(tmp)
    tasks = [("a.sol", "A", rep) for rep in range(3)]
    state = cbr.BatchState("divfuzz", "bid", {"seeds": [1, 2, 3]}, tasks)
    data = json.loads(state.path.read_text())
    assert data["seeds"] == [1, 2, 3], data["seeds"]
    assert [t["seed"] for t in data["tasks"]] == [1, 2, 3], data["tasks"]


def test_run_task_seed_wins(tmp):
    cbr.ROOT = Path(tmp)
    captured = {}

    class Proc:
        returncode = 0

    def fake_run(cmd, cwd=None, stdout=None, stderr=None, timeout=None):
        captured["cmd"] = cmd
        result_rel = cmd[cmd.index("-r") + 1]
        result_path = Path(cwd) / result_rel
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text("{}")
        return Proc()

    original = cbr.subprocess.run
    cbr.subprocess.run = fake_run
    try:
        result = cbr.run_task(0, "/base", "a.sol", "A", 2, "bid",
                              ["--seed", "42", "-t", "60"], 10, FakeState())
    finally:
        cbr.subprocess.run = original

    cmd = captured["cmd"]
    seeds = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--seed"]
    assert seeds == ["3"], seeds
    assert cmd[-2:] == ["--seed", "3"], cmd[-2:]
    assert result["seed"] == 3, result
    assert "run03.json" in cmd[cmd.index("-r") + 1], cmd[cmd.index("-r") + 1]


def demo():
    test_strip_seed()
    with tempfile.TemporaryDirectory() as tmp:
        test_batch_state_seeds(tmp)
    with tempfile.TemporaryDirectory() as tmp:
        test_run_task_seed_wins(tmp)
    print("container_batch_runner seeds OK")


if __name__ == "__main__":
    demo()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Self-check for the DivFuzz ablation variant -> operator mapping.

Run from the repo root: python3 fuzzer/test_variant_ops.py
The mapping check is pure; the operator-class check needs the fuzzer deps
(solcx/py-evm) and is skipped when they are not installed.
"""

import types

from utils.variant_ops import resolve_variant, variant_flags


EXPECTED = {
    "full": (True, True, True),
    "u": (True, False, False),
    "x": (False, False, True),
    "s": (False, True, False),
    "base": (False, False, False),
}


def _args(**kwargs):
    return types.SimpleNamespace(**kwargs)


def demo():
    # --- pure variant -> flag mapping ---
    for variant, (unique, div_sel, div_x) in EXPECTED.items():
        flags = variant_flags(variant)
        assert flags["unique"] is unique, (variant, flags)
        assert flags["div_selection"] is div_sel, (variant, flags)
        assert flags["div_crossover"] is div_x, (variant, flags)
        assert flags["div_mutation"] is True, (variant, flags)

    # `--diversity 1` is an alias of full; nothing set keeps the legacy path.
    assert resolve_variant(_args(variant=None, diversity=0)) is None
    assert resolve_variant(_args(variant=None, diversity=1)) == "full"
    assert resolve_variant(_args(variant="x", diversity=0)) == "x"

    # --- variant -> operator classes (needs fuzzer deps) ---
    try:
        from utils.variant_ops import build_variant_operators
        from engine.operators import (
            DataDependencyLinearRankingSelection,
            DataDependencyCrossover,
            DiversityLinearRankingSelection,
            DiversityCrossover,
            DiversityMutation,
        )
    except ModuleNotFoundError as exc:
        print(f"variant flags OK (operator check skipped: {exc})")
        return

    env = object()
    for variant, (unique, div_sel, div_x) in EXPECTED.items():
        selection, crossover, mutation, _ = build_variant_operators(variant, env)
        assert isinstance(selection, DiversityLinearRankingSelection if div_sel
                          else DataDependencyLinearRankingSelection), variant
        assert isinstance(crossover, DiversityCrossover if div_x
                          else DataDependencyCrossover), variant
        assert isinstance(mutation, DiversityMutation), variant

    print("variant_ops OK")


if __name__ == "__main__":
    demo()

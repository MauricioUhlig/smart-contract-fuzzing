#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Self-check for the DivFuzz ablation variant -> operator mapping and fitness.

Run from the repo root: python3 fuzzer/test_variant_ops.py
The mapping check is pure; the operator-class check needs the fuzzer deps
(solcx/py-evm) and is skipped when they are not installed.
"""

import types

from utils.variant_ops import resolve_variant, variant_flags


# variant: (unique, div_selection, div_crossover, div_mutation)
EXPECTED = {
    "full": (True, True, True, True),
    "m": (False, False, False, True),
    "u": (True, False, False, False),
    "x": (False, False, True, False),
    "s": (False, True, False, False),
    "base": (False, False, False, False),
}


def _args(**kwargs):
    return types.SimpleNamespace(**kwargs)


def _check_fitness():
    from engine.fitness import divfuzz_fitness_value

    # U off -> exactly the ConFuzzius additive fitness (d*f_delta + b*f_beta).
    assert divfuzz_fitness_value(3, 5, 7, d=1, b=1, u=2, use_unique=False) == 8
    # u = 0 with U on is the same as U off.
    assert divfuzz_fitness_value(3, 5, 7, d=1, b=1, u=0, use_unique=True) == 8
    # U on -> additive, not multiplicative: + u*(f_mu+1), never scaled branch term.
    assert divfuzz_fitness_value(3, 5, 7, d=1, b=1, u=2, use_unique=True) == 3 + 5 + 2 * (7 + 1)
    assert divfuzz_fitness_value(3, 5, 7, d=0.5, b=3, u=2, use_unique=True) == 1.5 + 15 + 16


def demo():
    # --- pure variant -> flag mapping ---
    for variant, (unique, div_sel, div_x, div_mut) in EXPECTED.items():
        flags = variant_flags(variant)
        assert flags["unique"] is unique, (variant, flags)
        assert flags["div_selection"] is div_sel, (variant, flags)
        assert flags["div_crossover"] is div_x, (variant, flags)
        assert flags["div_mutation"] is div_mut, (variant, flags)

    # `--diversity 1` is an alias of full; nothing set keeps the legacy path.
    assert resolve_variant(_args(variant=None, diversity=0)) is None
    assert resolve_variant(_args(variant=None, diversity=1)) == "full"
    assert resolve_variant(_args(variant="x", diversity=0)) == "x"

    # Fitness check needs the engine package (fuzzer deps); skip on a bare host.
    try:
        _check_fitness()
    except ModuleNotFoundError as exc:
        print(f"variant flags OK (fitness check skipped: {exc})")
        return

    # --- variant -> operator classes (needs fuzzer deps) ---
    try:
        from utils.variant_ops import build_variant_operators
        from engine.operators import (
            LinearRankingSelection,
            DataDependencyLinearRankingSelection,
            DataDependencyCrossover,
            DiversityLinearRankingSelection,
            DiversityCrossover,
            Mutation,
            DiversityMutation,
        )
    except ModuleNotFoundError as exc:
        print(f"variant flags + fitness OK (operator check skipped: {exc})")
        return

    env = _args(args=_args(data_dependency=1))
    for variant, (unique, div_sel, div_x, div_mut) in EXPECTED.items():
        selection, crossover, mutation, _ = build_variant_operators(variant, env)
        assert isinstance(selection, DiversityLinearRankingSelection if div_sel
                          else DataDependencyLinearRankingSelection), variant
        assert isinstance(crossover, DiversityCrossover if div_x
                          else DataDependencyCrossover), variant
        assert isinstance(mutation, DiversityMutation if div_mut else Mutation), variant

    # base must mirror ConFuzzius when data-dependency is disabled.
    env_no_dd = _args(args=_args(data_dependency=0))
    selection, _, _, _ = build_variant_operators("base", env_no_dd)
    assert isinstance(selection, LinearRankingSelection)

    # Small population guard: a missing mother must not crash cross().
    from engine.components import Individual
    father = Individual(generator=None)
    father.chromosome = [{"arguments": ["0x0"]}]
    c1, c2 = DiversityCrossover(pc=0.9).cross(father, None)
    assert isinstance(c1, Individual) and isinstance(c2, Individual)

    print("variant_ops + fitness OK")


if __name__ == "__main__":
    demo()

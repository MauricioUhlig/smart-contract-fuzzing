#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Ablation variants for the DivFuzz engine (M/U/S/X toggled 1:1).

M = add/remove-gene mutation (DiversityMutation)
U = uniqueness term in the fitness (``f_mu``)
S = selection by phenotypic distance (``D_ph``)
X = interleaving crossover (DiversityCrossover)

Only the mechanism named by the variant is on: ``base`` is exactly the
ConFuzzius operators/fitness (all off), ``m`` isolates the mutation, etc.
"""

from utils import settings

KNOWN_VARIANTS = ("full", "u", "x", "s", "m", "base")


def resolve_variant(args):
    """Return the effective variant name, or None for the legacy (pre-ablation) path."""
    variant = getattr(args, "variant", None)
    if variant is None and getattr(args, "diversity", 0):
        # `--diversity 1` is kept as an alias of `--variant full`.
        variant = "full"
    return variant


def variant_flags(variant):
    """Map a variant name to the M/U/S/X switches (1:1 ablation)."""
    if variant not in KNOWN_VARIANTS:
        raise ValueError("unknown DivFuzz variant: %r" % (variant,))
    return {
        "unique": variant in ("full", "u"),
        "div_selection": variant in ("full", "s"),
        "div_crossover": variant in ("full", "x"),
        "div_mutation": variant in ("full", "m"),
    }


def build_variant_operators(variant, env):
    """Build the selection/crossover/mutation operators for a variant."""
    from engine.operators import (
        LinearRankingSelection,
        DataDependencyLinearRankingSelection,
        DataDependencyCrossover,
        DiversityLinearRankingSelection,
        DiversityCrossover,
        Mutation,
        DiversityMutation,
    )

    flags = variant_flags(variant)

    if flags["div_selection"]:
        selection = DiversityLinearRankingSelection(env=env)
    elif getattr(env.args, "data_dependency", 0):
        selection = DataDependencyLinearRankingSelection(env=env)
    else:
        # Same selection ConFuzzius uses when data-dependency is disabled.
        selection = LinearRankingSelection()

    if flags["div_crossover"]:
        crossover = DiversityCrossover(pc=settings.PROBABILITY_CROSSOVER)
    else:
        crossover = DataDependencyCrossover(pc=settings.PROBABILITY_CROSSOVER, env=env)

    if flags["div_mutation"]:
        mutation = DiversityMutation(pm=settings.PROBABILITY_MUTATION)
    else:
        mutation = Mutation(pm=settings.PROBABILITY_MUTATION)

    return selection, crossover, mutation, flags

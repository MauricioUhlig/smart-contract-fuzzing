#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Ablation variants for the DivFuzz engine (U/S/X toggled 1:1).

U = uniqueness term in the fitness (``f_mu``)
S = selection by phenotypic distance (``D_ph``)
X = interleaving crossover (DiversityCrossover)

Mutation (add/remove genes) is kept ON in every DivFuzz variant, so it is a
constant mechanism and not part of the ablation itself.
"""

from utils import settings

KNOWN_VARIANTS = ("full", "u", "x", "s", "base")


def resolve_variant(args):
    """Return the effective variant name, or None for the legacy (pre-ablation) path."""
    variant = getattr(args, "variant", None)
    if variant is None and getattr(args, "diversity", 0):
        # `--diversity 1` is kept as an alias of `--variant full`.
        variant = "full"
    return variant


def variant_flags(variant):
    """Map a variant name to the U/S/X/mutation switches."""
    if variant not in KNOWN_VARIANTS:
        raise ValueError("unknown DivFuzz variant: %r" % (variant,))
    return {
        "unique": variant in ("full", "u"),
        "div_selection": variant in ("full", "s"),
        "div_crossover": variant in ("full", "x"),
        "div_mutation": variant in ("full", "u", "x", "s", "base"),
    }


def build_variant_operators(variant, env):
    """Build the selection/crossover/mutation operators for a variant."""
    from engine.operators import (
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
    else:
        selection = DataDependencyLinearRankingSelection(env=env)

    if flags["div_crossover"]:
        crossover = DiversityCrossover(pc=settings.PROBABILITY_CROSSOVER)
    else:
        crossover = DataDependencyCrossover(pc=settings.PROBABILITY_CROSSOVER, env=env)

    if flags["div_mutation"]:
        mutation = DiversityMutation(pm=settings.PROBABILITY_MUTATION)
    else:
        mutation = Mutation(pm=settings.PROBABILITY_MUTATION)

    return selection, crossover, mutation, flags

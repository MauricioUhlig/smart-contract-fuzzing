# DivFuzz engine — usage notes

DivFuzz is a hybrid fuzzer (genetic algorithm + symbolic execution) built on the
ConFuzzius core. It keeps the ConFuzzius search and adds **explicit diversity**
through four toggleable mechanisms. With all four off it is ConFuzzius.

The authoritative definition lives in `AGENTS.md` (section "DivFuzz — definition,
mechanisms and variants"). This file is only an operational quick reference.

## Mechanisms

- **M** — add/remove-gene mutation (`DiversityMutation`).
- **U** — uniqueness term in the fitness (`f_μ`): branches covered only by that individual.
- **S** — selection by phenotypic distance (`D_ph`, `DiversityLinearRankingSelection`).
- **X** — interleaving crossover (`DiversityCrossover`).

## Fitness (canonical, additive)

```
Φ = d·f_δ + b·f_β + u·(f_μ + 1)
```

- `f_δ`: data-dependency fitness (only when `--data-dependency 1`);
- `f_β`: branch fitness;
- `f_μ`: unique-branch count; the third term is **absent** when U is off.
- With U off: `Φ = d·f_δ + b·f_β` = the ConFuzzius fitness (so `base` is ConFuzzius).

Defaults: `d = 1`, `b = 1`, `u = 2`, `p_c = 0.9`, `p_m = 0.1`, automatic population
`2 × (number of ABI functions + fallback)`.

## Variants (1:1 ablation, same parameters in all)

| Variant | M | U | S | X |
|---|:--:|:--:|:--:|:--:|
| `base` | no | no | no | no |
| `m` | yes | no | no | no |
| `u` | no | yes | no | no |
| `s` | no | no | yes | no |
| `x` | no | no | no | yes |
| `full` | yes | yes | yes | yes |

`--diversity 1` is an alias of `--variant full`. `base` reproduces ConFuzzius with
the same seed in generation-bounded runs (`-g`); with `-t` runs are wall-clock and
not bit-identical, only the search procedure/fitness/operators are equivalent.

## Flags

```
--algorithm divfuzz          use the DivFuzz engine
--variant {full,u,s,x,m,base} ablation variant
--diversity {0,1}            1 = full
-dw  / --data-dependency-weight   d
-bw  / --branch-weight            b
-uw  / --unique-branch-weight     u (default 2)
--data-dependency {0,1}      include the f_δ term (use 1 for the experiments)
-g / -t                      generations (deterministic) or seconds (wall-clock)
-n  / -pc / -pm              population size, crossover and mutation probability
--seed N                     one global seed (default 42)
-r <folder>                  one JSON file per run
```

## Examples

```sh
# full DivFuzz (U+S+X+M)
./divfuzz -s examples/RemiCoin/contracts/RemiCoin.sol -c RemiCoin \
    --solc v0.4.26 --evm byzantium --variant full --data-dependency 1 -g 20

# one mechanism at a time
./divfuzz -s examples/TokenSale/contracts/TokenSale.sol -c TokenSale \
    --solc v0.4.26 --evm byzantium --variant m --data-dependency 1 -t 600

# DivFuzz-0 (same as ConFuzzius)
./divfuzz -s examples/ILF/grid.sol -c Grid \
    --solc v0.4.26 --evm byzantium --variant base --data-dependency 1 -g 10
```

## Execution loop

For each generation: compute fitness from the current (already executed)
population, breed the new generation, then execute it. This matches the
ConFuzzius order (`setup` executes the initial population once).

## Output

One JSON per run under the `-r` folder. Besides coverage/transactions/generations
it records `seed`, `algorithm`, `run_id`, `population_size`, `config` (`commit`,
`p_c`, `p_m`, `--data-dependency`, `d/b/u`, `l`, solver timeout) and, for DivFuzz,
`variant`, `uniqueness`, `mechanisms` (M/U/S/X flags) and `selection_diversity`
(CPU seconds of the `D_ph` distance search, per generation).

## Profiling

Run with `PROFILING=1` to write `divfuzz_engine_run.prof` (current directory):

```sh
PROFILING=1 ./divfuzz -s examples/RemiCoin/contracts/RemiCoin.sol -c RemiCoin \
    --solc v0.4.26 --evm byzantium --variant full --data-dependency 1 -g 20
python3 -c "import pstats; pstats.Stats('divfuzz_engine_run.prof').sort_stats('tottime').print_stats(20)"
```

Only implementation-level optimizations (same algorithm) are allowed; document
both versions in the text.

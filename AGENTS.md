# AGENTS.md

Context for AI coding agents working on this repository. Read this before changing code.

## What this is

**DivFuzz** — a diversity-based hybrid fuzzer for Ethereum smart contracts, built on top of
[Confuzzius](https://github.com/mauriciojuhlig/confuzzius). It combines a genetic algorithm
(GA) with symbolic execution, and adds a "DivFuzz" diversity engine that rewards individuals
for covering branches the rest of the population misses.

This is a research artifact (paper codebase). Expect long-running fuzzing jobs, JSON result
artifacts, and report/plot generation scripts rather than a packaged library.

> **Binding spec:** the authoritative definition of DivFuzz — fitness formula, shared
> parameters, mechanisms and ablation variants — is in
> [DivFuzz — definition, mechanisms and variants](#divfuzz--definition-mechanisms-and-variants-authoritative).
> Anything that departs from it must be questioned and needs explicit approval first.

**Documentation / source of truth.** Human-facing documentation — meeting notes, experiment
records, results/reports, chats and archived evidence — lives in the Obsidian vault
**`../docs/divfuzz`** (vault name `divfuzz`). Treat that vault as a **co-source of truth**
alongside this file: for narrative, experiments, results and project structure it is
authoritative. This repository keeps only the code and operational docs (`README.md`,
`AGENTS.md`); do not duplicate the narrative here. The vault **must be kept updated**: every
new experiment, result, or structural change has to be recorded there in the same change (see
[Keeping this file and the vault current](#keeping-this-file-and-the-vault-current)).

## DivFuzz — definition, mechanisms and variants (authoritative)

**Rule:** all work in this repository (code, experiment, parameter, analysis, result text) must
follow the characteristics below. Any proposal that departs from them must be **questioned
before it is made** and requires **explicit approval** of the change. DivFuzz is not tuned to
make it "win": a negative result, measured rigorously and explained, is valid and goes into the
text. There is no parameter tuning without a recorded justification.

### What it is

DivFuzz is a hybrid fuzzer (GA + symbolic execution) for Ethereum contracts built on top of
ConFuzzius. It keeps the ConFuzzius core and adds **explicit diversity** through four
mechanisms, each toggleable 1:1 in the ablation:

- **U** — uniqueness in the fitness (`f_μ`): rewards branches covered only by that individual;
- **S** — selection by phenotypic distance (`D_ph`);
- **X** — interleaving crossover;
- **M** — add/remove-gene mutation.

With all four **off**, DivFuzz is ConFuzzius.

### Fitness function (additive form — canonical)

```
Φ = d·f_δ + b·f_β + u·(f_μ + 1)
```

- `f_δ`: data-dependency fitness (write→read pairs covered);
- `f_β`: branch fitness (branches not yet visited);
- `f_μ`: number of branches covered **only** by this individual (unique contribution);
- The form is **additive**, not multiplicative — it is the published formula. With `u = 0` it
  becomes exactly the ConFuzzius fitness, which is what the ablation needs.

### Parameters

- **Shared (same in ConFuzzius and DivFuzz), ConFuzzius defaults:** `d = 1`, `b = 1`,
  `p_c = 0.9`, `p_m = 0.1`, `l = 5`, `k = 10`, Z3 = 100 ms, automatic population
  `2 × (number of ABI functions + fallback)`, `--data-dependency 1`. The effective population
  value must be recorded in the JSON.
- **DivFuzz-specific:** `u = 2` (frozen), selection by `D_ph`, interleaving crossover and
  add/remove mutation (in the full variant).
- The Table I values from the paper (`d = 0.6`, `p_m = 0.2`, `p_s = 100`) were **preliminary
  calibration** and do **not** define the current protocol; the paper numbers do not enter the
  dissertation as a result (they appear only as a preliminary version, with the revised
  protocol).

### Variants (1:1 ablation; same parameters in all)

| Variant | M (add/remove mutation) | U (`f_μ`) | S (`D_ph`) | X (interleaving) | `u` |
|---|:--:|:--:|:--:|:--:|:--:|
| `base` (DivFuzz-0) | no | no | no | no | 0 |
| `m` | yes | no | no | no | — |
| `u` | no | yes | no | no | 2 |
| `s` | no | no | yes | no | — |
| `x` | no | no | no | yes | — |
| `full` (DivFuzz) | yes | yes | yes | yes | 2 |

- Only the mechanism changes between variants; `p_c`, `p_m`, `d`, `b` etc. stay the same in all.
- `base` (all off, including M) must be **equal to ConFuzzius**; confirm with the same seed on
  2–3 contracts before treating it as a synonym.
- `--diversity 1` is an alias of `--variant full`.
- **Main** comparison (E1): ConFuzzius (defaults) × `full`. The one that measures **only** the
  effect of diversity: `full` × `base`.

### Current code status

The code now follows the standard above: the fitness is **additive** (`d·f_δ + b·f_β + u·(f_μ+1)`,
with the uniqueness term absent when U is off), `base` has **all mechanisms off** (plain mutation,
same operators as ConFuzzius) and `m` isolates the add/remove mutation, and `f_μ` enters selection
through `fitness_lookup`. The DivFuzz loop now breeds and then executes the new generation (same
order as ConFuzzius), so `base` reproduces ConFuzzius with the same seed — validated on RemiCoin,
TokenSale and Grid (`-g 10`, same seed): identical generation series, transactions and coverage
(only timing fields differ). With `-t`, runs are wall-clock and not exactly reproducible, so
equality is not expected there; the equivalence is of the search procedure/fitness/operators.
No open code deviations.

## Keeping this file and the vault current

This file is a living document. Update it in the **same change** whenever you touch any of the
following, so it never drifts from the code:

- the fitness formula, mechanisms, or ablation variants (and their defaults);
- CLI flags, shared parameters, or the effective-population rule;
- the result JSON schema (any field an agent/report depends on);
- the "Current code deviations" list — remove an item as soon as it is fixed, and only list
  deviations that still exist.

The **Obsidian vault** (`../docs/divfuzz`, vault name `divfuzz`) must be updated in the same
change as well. It is a co-source of truth for narrative, experiments, results and structure, so
**every experiment, result, or structural change gets a (dated) note there**:

- new/updated experiment → note in `40 Experimentos/` (design, config, result, evidence links);
- result/report → note in `50 Resultados e relatórios/` and a link from the experiment;
- structural/decision change → dated note in `20 Diário de trabalho/` and/or
  `30 Reuniões e conversas/`, plus `03 Decisões` when approved;
- chats, raw data, backups → `70 Evidências/` (immutable) with the checksums manifest updated.

If this file, the vault and the code disagree, the authoritative DivFuzz section above is the
source of truth for behavior: either fix the code to match it, or — if the code change is
intended — get explicit approval first and update both this file and the vault in the same
change. Do not leave a stale note in either place.

## Tech stack

- **Language**: Python 3 (written against ~3.8; see `fuzzer/requirements.txt`).
- **EVM emulation**: `py-evm==0.3.0a1`.
- **Solver**: `z3-solver==4.8.5.0` (also installed system-wide, see Installation).
- **Solidity compiler**: `solc` via `py-solc-x==1.1.1` (default in examples: `v0.4.26`, `--evm byzantium`).
- **Reports**: a Go program (`utils/generate-report-csv.go`) emits CSV aggregates, then Python
  (`utils/plot.py`) draws matplotlib/seaborn plots. `utils/report.py` is a pandas-based analyzer.
- **Container**: `Dockerfile` (`python:3.8-bullseye`, pinned to `linux/amd64`) installs the pip
  deps and bakes `solc v0.4.26` into `~/.solcx`. `docker-compose.yml` mounts the repo at `/app`;
  the `fuzz`/`confuzzius`/`divfuzz` wrappers run it.

No test framework, linter, or build system is configured. There is no `setup.py`/`pyproject.toml`.

## Repository layout

```
fuzzer/                  # the fuzzer (run from repo root: python3 fuzzer/main.py ...)
  main.py                # CLI entrypoint, arg parsing, top-level Fuzzer driver
  engine/                # evolutionary engines + operators
    engine.py            # classic GA engine (Confuzzius)
    divfuzz_engine.py    # DivFuzz diversity engine
    components/          # Generator, Individual, Population
    operators/           # selection / crossover / mutation (incl. diversity_* variants)
    fitness/             # fitness_function + branch/data-dependency coverage
    analysis/            # symbolic taint analysis, execution-trace analysis
    environment/         # FuzzingEnvironment (shared run state)
    plugin_interfaces/   # abstract Selection / Crossover / Mutation / Analysis
  evm/                   # InstrumentedEVM (py-evm wrapper) + storage emulation + .block fixtures
  detectors/             # vulnerability detectors (reentrancy, overflow, selfdestruct, ...)
  utils/                 # settings.py, utils.py, source_map.py, control_flow_graph.py
  COLLABORATIVE_USAGE.md # DivFuzz engine usage notes (see caveat below)
  requirements.txt
utils/                   # orchestration + reporting (NOT part of the fuzzer package)
  batch_invoker.py       # sequential batch runner over a JSON config
  parallel_batch_runner.py # threaded multicore batch runner
  solidity_parser.py     # extract {file, contracts} config from a folder of .sol files
                         #   --entrypoints: keep the inheritance-leaf contract (or all if ambiguous)
  container_batch_runner.py # host-side: one `docker compose run` container per contract
                         #   writes per-task progress to results/_dashboard/*.state
  dashboard.py           # host-side web dashboard (progress, failures, resources, logs)
  report.py              # pandas coverage analysis
  generate-report-csv.go # aggregate result JSONs -> CSV (Go)
  plot.py                # plot CSVs -> PNG
  report.sh              # one-shot: go run generate-report-csv.go && python3 plot.py
  vulnerability_report*.py
examples/                # sample contracts/projects (RemiCoin, TokenSale, SWC, Harvey, ILF, ...)
dataset/pilot/           # local pilot/test subset (136 files); NOT the official P1/P2 dataset
results/                 # fuzzing output JSONs, split by algorithm: results/<algo>/<file>.json
conference_results_*/    # generated report artifacts (CSVs, PNGs)
online-datasets/         # downloaded datasets (gitignored; pinned via datasets.lock.json)
datasets.lock.json       # pinned external dataset commits (SmartBugs Curated)
fetch-datasets           # host wrapper: fetch/check/update pinned datasets
Dockerfile               # python:3.8-bullseye (linux/amd64) + pip deps + solc v0.4.26 in ~/.solcx
docker-compose.yml       # service `fuzzer`, repo mounted at /app
.dockerignore            # keeps results/, online-datasets, .git out of the build context
fuzz                     # docker wrapper: `docker compose run --rm fuzzer ...` (pass --algorithm)
confuzzius               # ./fuzz --algorithm confuzzius
divfuzz                  # ./fuzz --algorithm divfuzz
parse                    # docker wrapper: utils/solidity_parser.py (folder -> batch config)
batch                    # docker wrapper: utils/batch_invoker.py (sequential batch)
batch-parallel           # docker wrapper: utils/parallel_batch_runner.py (threaded batch)
batch-containers         # host-side: utils/container_batch_runner.py (1 container per contract)
```

## External datasets (pinned)

The official P1/P2 dataset is **SmartBugs Curated**. It is not versioned here (it lives
under the gitignored `online-datasets/`); its commit is pinned in `datasets.lock.json` so a
re-download is reproducible:

- URL: `https://github.com/smartbugs/smartbugs-curated`
- Pinned commit: `230e649123477eff332742a59a1c7cc6dc286cab` (2024-06-16, Apache-2.0)
- Location: `online-datasets/smartbugs-curated/dataset/` (143 `.sol`, 10 categories)
- Annotations (ground truth): `online-datasets/smartbugs-curated/vulnerabilities.json`
  (143 files, 207 vulnerability entries, 222 marked lines)
- Per-file solc: `online-datasets/smartbugs-curated/versions.csv` (142 files compiled with
  0.4.x; 1 with 0.5.0 — `reentrancy/reentrancy_insecure.sol`, pragma `^0.5.0`, which
  `--solc v0.4.26` cannot compile; handle it as an explicit exception)

Fetch/verify on the host (needs `git` + `python3`, **outside** Docker):

```sh
./fetch-datasets            # clone/checkout pinned commit + regenerate utils/result-smartbugs-curated.json
./fetch-datasets --check    # verify only
./fetch-datasets --update   # bump the pin to main; asks for confirmation ('yes'), never follows main implicitly
```

P1/P2 use `--entrypoints`: `utils/result-smartbugs-curated.json` is generated from the
pinned tree and currently has **143 files / 202 contract tasks**, with base path
`online-datasets/smartbugs-curated/dataset/`.

`dataset/pilot/` (136 files / 177 entrypoint tasks) is only the local pilot/test subset —
do not use it for P1/P2. Its entries still require `@vulnerable_at_lines` to be handled
case by case (95/136 annotated).

## Installation

```sh
# system deps
sudo apt install solc              # or build solc 0.4.26 from releases
# z3 4.8.5 built with --python (see README.md), or pip install z3-solver==4.8.5.0
cd fuzzer && pip install -r requirements.txt
```

`Dockerfile` bundles all of this (Python, z3, solc). On macOS prefer it over a native install:

```sh
docker compose build          # once, or after Dockerfile changes
docker compose run --rm fuzzer -s examples/RemiCoin/contracts/RemiCoin.sol -c RemiCoin \
    --solc v0.4.26 --evm byzantium -g 20
```

The image is pinned to `linux/amd64` because the v0.4.26 solc static binary has no arm64
build. On Apple Silicon, colima installs `qemu-x86_64` binfmt on `colima start` (add
`--vz-rosetta` for faster amd64 emulation).

## Running

Single-contract fuzzing (from the **repo root** — `main.py` relies on `fuzzer/` being the
script dir on `sys.path`):

```sh
# Confuzzius GA
python3 fuzzer/main.py -s examples/RemiCoin/contracts/RemiCoin.sol -c RemiCoin \
    --solc v0.4.26 --evm byzantium -g 20 --algorithm confuzzius

# DivFuzz diversity engine
python3 fuzzer/main.py -s examples/TokenSale/contracts/TokenSale.sol -c TokenSale \
    --solc v0.4.26 --evm byzantium --algorithm divfuzz -dw 1.2 -bw 0.8 -t 30
```

Through Docker (same flags; each call is its own container, safe to run in parallel):

```sh
./confuzzius -s examples/RemiCoin/contracts/RemiCoin.sol -c RemiCoin \
    --solc v0.4.26 --evm byzantium -g 20
./divfuzz -s examples/TokenSale/contracts/TokenSale.sol -c TokenSale \
    --solc v0.4.26 --evm byzantium -t 30 -dw 1.2 -bw 0.8 --diversity 1
# parallel: give each run a distinct -r so the stale-file cleanup can't race
./divfuzz -s a.sol -c A -t 60 -r results/divfuzz & \
./confuzzius -s b.sol -c B -t 60 -r results/confuzzius & wait
```

`./fuzz` is the no-default-algorithm wrapper. Each wrapper is just
`docker compose run --rm --no-deps fuzzer "$@"`, with the repo mounted at `/app`.

Key flags (`fuzzer/main.py:launch_argument_parser`):
- `-s/--source` **or** `-a/--abi` (mutually exclusive, one required)
- `-c/--contract` name (source mode) or `0x...` address (ABI/remote mode)
- `-g/--generations` **or** `-t/--timeout` (mutually exclusive)
- `-n/--population-size`, `-pc`, `-pm`
- `--algorithm {confuzzius,divfuzz}`
- `--data-dependency 0|1`, `--diversity 0|1` (alias of `--variant full`),
  `--constraint-solving 0|1`, `--environmental-instrumentation 0|1`
- `--variant {full,u,s,x,m,base}` — 1:1 ablation (only with `--algorithm divfuzz`); see the
  authoritative section above. `base` = DivFuzz-0 = all off (must match ConFuzzius).
- DivFuzz weights: `-dw/--data-dependency-weight` = `d`, `-bw/--branch-weight` = `b`,
  `-uw/--unique-branch-weight` = `u` (divfuzz uses `u = 2`; with the additive formula, `u = 0`
  ⇒ ConFuzzius fitness).
- `-r/--results` output folder or `.json`; `--seed` (int, default `settings.SEED = 42`,
  recorded in each result as `seed`); `--cfg` (emit CFG PDF); `-v`

VS Code launch configs (`.vscode/launch.json`) are the canonical examples for Confuzzius,
DivFuzz, batch runners, and reports.

## Batch fuzzing

1. `utils/solidity_parser.py <folder> --json --output config.json` extracts a config:
   `[{"file": "...", "contracts": [{"name": "...", "annotations": {...}}]}]`.
   `--entrypoints` keeps only the inheritance-leaf contract of each file (a contract that is not
   the base of any other in that file); if the rule cannot single one out (0 or multiple leaves,
   e.g. independent contracts), it keeps **all** contracts of the file. It is generic — no
   filename or annotation heuristics.
2. Run it:
   ```sh
   # sequential
   python3 utils/batch_invoker.py config.json --algorithm divfuzz --solc v0.4.26 --evm byzantium ...
   # parallel (threads; each task is a subprocess)
   python3 utils/parallel_batch_runner.py config.json <base_path> --algorithm divfuzz ...
   ```
   Both pass the folder `results/<algorithm>` to `-r`; the fuzzer writes one uniquely named
   file per execution (see Results format), so repeated runs are never overwritten. Extra args
   are forwarded verbatim to `fuzzer/main.py`.
3. Through Docker (the batch scripts spawn `python3 fuzzer/main.py` as a subprocess, so they
   must run *inside* the container — the wrappers override the image entrypoint):
   ```sh
   ./parse examples --json --output utils/result-small.json
   ./batch utils/result-small.json --algorithm divfuzz --solc v0.4.26 --evm byzantium -g 20
   ./batch-parallel --processes 4 utils/result.json dataset/pilot/ \
       --algorithm divfuzz --solc v0.4.26 --evm byzantium -t 600
   ```
   `batch_invoker.py` hardcodes the `examples/` prefix on config paths; `parallel_batch_runner.py`
   takes an explicit `base_path`. Note that one `batch-parallel` container shares its single
   CPU/memory budget across all `--processes` workers — scale the container budget
   (`FUZZ_CPUS`/`FUZZ_MEM`) with the worker count, or use `./batch-containers` when each run
   needs its own hard cap.
4. `./batch-containers` (host-side, drives the Docker CLI) runs **one container per contract**,
   up to `--processes` at a time. This is the isonomic batch: every run gets the compose
   `cpus`/`mem_limit`. Each run needs ~1 core and <200 MB, so `FUZZ_CPUS=1` + `FUZZ_MEM=256m`
   is enough; run `--processes 4` (or more) in parallel. Full isonomy needs
   `processes × FUZZ_CPUS <= VM CPUs`; with fewer cores the containers share the CPU
   (on macOS/colima: `colima start --cpu 4 --memory 4` for 4 parallel; on native Linux
   docker sees all host cores, so just keep `processes <= nproc` — no VM/colima).
   Default concurrency = `VM CPUs / FUZZ_CPUS`; it warns when
   `--processes × FUZZ_MEM` exceeds VM memory. `--repetitions N` runs each contract N times,
   each into its own result file (`results/<algorithm>/<source>-<contract>-<batch-id>-runNN.json`) plus a
   `.log` per task (logs are gitignored via `*.log`). This is the way to collect samples for
   mean/std in the paper. Example:
   ```sh
   # local pilot subset
   FUZZ_CPUS=1 FUZZ_MEM=256m ./batch-containers --processes 4 --repetitions 10 \
       utils/result.json dataset/pilot/ \
       --algorithm divfuzz --solc v0.4.26 --evm byzantium -t 600

   # official P1/P2 (pinned SmartBugs Curated, --entrypoints; run ./fetch-datasets first)
   FUZZ_CPUS=1 FUZZ_MEM=256m ./batch-containers --processes 4 --repetitions 5 \
       utils/result-smartbugs-curated.json online-datasets/smartbugs-curated/dataset/ \
       --algorithm divfuzz --solc v0.4.26 --evm byzantium -t 600
   ```

## Results format

Each result file is a JSON object keyed by contract name, with:
`errors`, `generations` (list of `{generation, time, total_transactions,
unique_transactions, code_coverage, branch_coverage}`, where **`time` is cumulative seconds
since the run started**, not a per-generation delta), `transactions`, `code_coverage`,
`branch_coverage`, `execution_time`, `memory_consumption`, `address_under_test`, `seed`,
`tag`, `algorithm`, `run_id`, `population_size`, and `config` (effective `commit`,
`probability_crossover`, `probability_mutation`, `data_dependency`, the `d/b/u` weights,
`max_individual_length`, `solver_timeout`). DivFuzz runs also record `variant`, `uniqueness`
and `mechanisms` (M/U/S/X flags), plus `selection_diversity` (`time` = CPU seconds of the `D_ph`
distance search, per generation). The report pipeline and Go
generator read the legacy fields — keep them stable.

**One file per execution.** When `-r` is a folder, the filename is
`<folder>/<tag-><contract>-<run_id>.json` (`run_id` = timestamp+random, minted in
`main.py:main`). Repeated runs of the same contract therefore never overwrite each other. An
explicit `-r ...json` file is still a single-target overwrite. Keep every run: the report
generator treats **each file as one independent run** and averages across runs.

## Reporting pipeline

```sh
cd utils && ./report.sh [results_folder] [output_dir] [interval] [maxtime]
# = go run generate-report-csv.go -folder=... -output=... -interval=2 -maxtime=600
#   + python3 plot.py --output_dir=... --max_time=...
```

`report.py` and `vulnerability_report*.py` are standalone analyzers.

## Key concepts (where to look)

- **Fitness**: `fuzzer/engine/fitness/__init__.py` — branch coverage (+ optional data-dependency
  term). DivFuzz adds the unique-branch term `f_μ` in `divfuzz_engine.py`; the canonical
  formula is **additive** (`d·f_δ + b·f_β + u·(f_μ+1)`, see the DivFuzz spec above).
- **Engines**: `engine.py` (GA), `divfuzz_engine.py` (diversity). Both call
  `fittest()/breed()`-style hooks and append `ExecutionTraceAnalyzer`.
- **Operators**: built by `utils/variant_ops.py:build_variant_operators` for a
  `--variant`; the plain operators are the ConFuzzius ones.
- **Environment**: `engine/environment/` holds `FuzzingEnvironment` shared across the run.
- **Detectors**: `detectors/__init__.py` (`DetectorExecutor`) wires all vulnerability detectors.
- **Settings/defaults**: `fuzzer/utils/settings.py` (VMs, gas, population, timeouts, RPC).

## Gotchas / conventions

- Run `main.py` from the repo root or with `fuzzer/` on `PYTHONPATH`; its imports are
  `from evm ...`, `from engine ...` (relative to the `fuzzer/` package directory).
- Python deps are old and pinned; newer Python (3.12+) may break `py-evm==0.3.0a1` /
  `eth-*`. Prefer the Docker image or a 3.8 virtualenv.
- `fuzzer/COLLABORATIVE_USAGE.md` is the DivFuzz usage quick reference (mechanisms, flags,
  variants, profiling); it matches `main.py`. Verify flags in `launch_argument_parser` before
  using them.
- Profiling: set `PROFILING=1` to write `engine_run.prof` (Confuzzius engine) or
  `divfuzz_engine_run.prof` (DivFuzz engine) in the current directory.
- Operator selection in `Fuzzer.run` goes through `utils/variant_ops.py`
  (`resolve_variant` + `build_variant_operators`) for `--algorithm divfuzz`; Confuzzius uses
  its plain operators. Do **not** re-add the old sequential `if data_dependency / if diversity`
  branches — they bypass the ablation variants and contradict the spec.
- `variant_ops.variant_flags` implements the 1:1 ablation: only the named mechanism is on
  (`m` = add/remove mutation, `u` = uniqueness, `s` = `D_ph`, `x` = interleaving, `full` = all,
  `base` = none = ConFuzzius). `base` uses the same operators as the ConFuzzius path (plain
  mutation; `LinearRankingSelection` when `--data-dependency 0`).
- `-r` with a folder writes a **new file per run** (`<tag-><contract>-<run_id>.json`) and
  never deletes/reuses an existing one. Only an explicit `-r ...json` target is overwritten
  (`main.py:main`).
- `.gitignore` allows `results/` to be committed (the ignore is commented out) — be deliberate
  about adding large result trees. Scratch output under `results/_*/` and
  `docker-compose.override.yml` are ignored.
- `py-solc-x==1.1.1` still queries the retired `solc-bin.ethereum.org`; `install_solc` only
  works in the container because the `Dockerfile` pre-places `~/.solcx/solc-v0.4.26`. Add more
  versions the same way (download the release asset to `~/.solcx/solc-v<ver>`, `chmod +x`),
  don't rely on `install_solc`.
- Parallel Docker runs are isolated containers and `-r <folder>` now gives each run a unique
  filename, so concurrent runs (even of the same contract) do not overwrite. Only an explicit
  `-r <file>.json` shared by several concurrent runs can collide.
- **Seed/determinism**: both algorithms use one global Python RNG, seeded once with
  `settings.SEED` (default `42`) or `--seed N` (int; `0` is valid) and re-seeded per
  contract in `Fuzzer.run`. `Individual.hash` is a stable sha1 and the generator's
  function buffer is sorted, so `PYTHONHASHSEED` no longer affects ordering; batch
  runners export `PYTHONHASHSEED=0`. With `-g`, runs are reproducible on small
  contracts; residual variation on complex ones comes from the z3 solver timeout
  (`settings.SOLVER_TIMEOUT`, 100 ms) returning `unknown`, plus timing fields. `-t`
  is wall-clock and never deterministic. The z3 solver also gets `random_seed`.
- No automated tests exist. Verify changes by running the fuzzer on a small example
  (e.g. `examples/RemiCoin`) with low `-g`/`-t` and inspecting the emitted JSON + logs.

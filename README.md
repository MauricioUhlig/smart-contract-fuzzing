DivFizz
===========

A diversity-based hybrid fuzzer for Ethereum smart contracts, based on Confuzzis.

## Running in Docker (recommended on macOS)

Everything (Python 3.8, py-evm, z3, solc v0.4.26) lives in an isolated amd64 container,
so nothing is installed on the host. The image is pinned to `linux/amd64` because the
v0.4.26 solc static binary has no arm64 build; on Apple Silicon enable amd64 emulation
first (`colima start` installs `qemu-x86_64` binfmt automatically; add `--vz-rosetta`
to `colima start` for faster emulation).

```shell
docker compose build            # build the image once (or after Dockerfile changes)
```

Each fuzzer container is capped at 1 vCPU / 256 MB. To run N containers in parallel
with 1 real vCPU each, the host needs at least N CPUs: on native Linux Docker sees all
host cores (just keep N <= `nproc`, no VM/colima); on macOS/colima size the VM, e.g.
`colima start --cpu 4 --memory 4` for 4 parallel runs.

Run the fuzzer exactly like `python3 fuzzer/main.py`, through the wrappers (the repo is
mounted at `/app`, so results and edits persist on the host):

```shell
./confuzzius -s examples/RemiCoin/contracts/RemiCoin.sol -c RemiCoin \
    --solc v0.4.26 --evm byzantium -g 20
./divfuzz -s examples/TokenSale/contracts/TokenSale.sol -c TokenSale \
    --solc v0.4.26 --evm byzantium -t 30 -dw 1.2 -bw 0.8 --diversity 1
```

Each invocation is its own container, so tests can run in parallel:

```shell
./divfuzz -s a.sol -c A -t 60 -r results/divfuzz &
./confuzzius -s b.sol -c B -t 60 -r results/confuzzius &
wait
```

`./fuzz` is the wrapper without a default algorithm (pass `--algorithm` yourself).

## Datasets (pinned)

The paper's official dataset is **SmartBugs Curated**. It is not versioned here; the commit
is pinned in `datasets.lock.json` and the tree is fetched into the gitignored
`online-datasets/`:

- URL: `https://github.com/smartbugs/smartbugs-curated`
- Pinned commit: `230e649123477eff332742a59a1c7cc6dc286cab` (2024-06-16, Apache-2.0)

```shell
./fetch-datasets            # clone/checkout pinned commit + regenerate utils/result-smartbugs-curated.json
./fetch-datasets --check    # verify only
./fetch-datasets --update   # bump the pin to main (asks for confirmation)
```

P1/P2 use `--entrypoints`: `utils/result-smartbugs-curated.json` has 143 files / 202 contract
tasks, with base path `online-datasets/smartbugs-curated/dataset/`. `dataset/pilot/` is only
the local pilot/test subset.

## Reproducibility (seed)

Both algorithms share one global Python RNG, seeded once per run. The default is
`SEED = 42` in `fuzzer/utils/settings.py`; pass `--seed N` (integer) to override it.
The resolved seed is recorded in every result JSON under `seed`.

```shell
./divfuzz ... --seed 42
./confuzzius ... --seed 42   # same seed across algorithms for paired comparisons
```

With a fixed seed, coverage/branches/transactions are reproducible for small contracts.
Residual variation can still appear on complex contracts because the z3 solver timeout
(`settings.SOLVER_TIMEOUT`, 100 ms) may return `unknown` depending on CPU load. Timing
fields (`execution_time`, `memory_consumption`, `transactions.per_second`,
`generations[].time`, detector `errors[].time`) always vary. `-t` (wall-clock timeout)
is inherently non-deterministic; use `-g` for strictly comparable runs. The batch runners
export `PYTHONHASHSEED=0`; for direct runs, set it too if you need byte-stable set order.

## Running on a remote host (homelab)

When the `homelab` server (x86_64 Ubuntu, Docker installed) is reachable, runs can be
offloaded to it instead of the local Docker VM. Its SSH key is already configured, so
`ssh homelab` works without a password. No amd64 emulation is needed there.

```shell
# push the repo (results/online-datasets stay local; .git optional)
rsync -az --exclude results --exclude online-datasets --exclude .git \
    ./ homelab:smart-contract-fuzzing/

# online-datasets is not rsynced: fetch the pinned dataset on the server
ssh homelab 'cd smart-contract-fuzzing && ./fetch-datasets'

# build the image once on the server
ssh homelab 'cd smart-contract-fuzzing && docker compose build'

# run exactly as locally
ssh homelab 'cd smart-contract-fuzzing && ./divfuzz \
    -s examples/TokenSale/contracts/TokenSale.sol -c TokenSale \
    --solc v0.4.26 --evm byzantium -t 30 -dw 1.2 -bw 0.8 --diversity 1'

# results are written on the server; pull them back when done
rsync -az homelab:smart-contract-fuzzing/results/ ./results/
```

The server currently has 4 cores, so cap `./batch-containers --processes` at 4.

With `-r <folder>` every execution writes its own
`<folder>/<tag-><contract>-<run_id>.json`, so running the same contract N times keeps N files
(average/std across runs). For isonomic batches (one container per contract, `--repetitions N`):

```shell
FUZZ_CPUS=1 FUZZ_MEM=256m ./batch-containers --processes 4 --repetitions 10 \
    utils/result.json dataset/pilot/ \
    --algorithm divfuzz --solc v0.4.26 --evm byzantium -t 600
```
Each run needs ~1 core and <200 MB; 4 processes run in parallel. Full isonomy
needs `processes × FUZZ_CPUS <= VM CPUs`.

## Installation Instructions

### 1. Install Requirements

#### 1.1 Solidity Compiler

``` shell
sudo add-apt-repository ppa:ethereum/ethereum
sudo apt-get update
sudo apt-get install solc
```

#### 1.2 Z3 Prover

Download the [source code of version z3-4.8.5](https://github.com/Z3Prover/z3/releases/tag/Z3-4.8.5)

Install z3 using Python bindings

``` shell
python scripts/mk_make.py --python
cd build
make
sudo make install
```

### 2. Install Fuzzer

``` shell
cd fuzzer
pip install -r requirements.txt
```

## Running Instructions

```
 ██████████    ███              ███████████                                 
░░███░░░░███  ░░░              ░░███░░░░░░█                                 
 ░███   ░░███ ████  █████ █████ ░███   █ ░  █████ ████  █████████  █████████
 ░███    ░███░░███ ░░███ ░░███  ░███████   ░░███ ░███  ░█░░░░███  ░█░░░░███ 
 ░███    ░███ ░███  ░███  ░███  ░███░░░█    ░███ ░███  ░   ███░   ░   ███░  
 ░███    ███  ░███  ░░███ ███   ░███  ░     ░███ ░███    ███░   █   ███░   █
 ██████████   █████  ░░█████    █████       ░░████████  █████████  █████████
░░░░░░░░░░   ░░░░░    ░░░░░    ░░░░░         ░░░░░░░░  ░░░░░░░░░  ░░░░░░░░░ 

usage: main.py [-h] (-s SOURCE | -a ABI) [-c CONTRACT] [-b BLOCKCHAIN_STATE]
               [--solc SOLC_VERSION] [--evm EVM_VERSION]
               [--algorithm {confuzzius,divfuzz}]
               [-g GENERATIONS | -t GLOBAL_TIMEOUT]
               [-n POPULATION_SIZE] [-pc PROBABILITY_CROSSOVER]
               [-pm PROBABILITY_MUTATION]
               [-dw DATA_DEPENDENCY_WEIGHT] [-bw BRANCH_WEIGHT]
               [-uw UNIQUE_BRANCH_WEIGHT]
               [-r RESULTS] [--tag TAG] [--seed SEED] [--cfg]
               [--rpc-host RPC_HOST] [--rpc-port RPC_PORT]
               [--data-dependency DATA_DEPENDENCY]
               [--diversity DIVERSITY]
               [--constraint-solving CONSTRAINT_SOLVING]
               [--environmental-instrumentation ENVIRONMENTAL_INSTRUMENTATION]
               [--max-individual-length MAX_INDIVIDUAL_LENGTH]
               [--max-symbolic-execution MAX_SYMBOLIC_EXECUTION]
               [-v]

optional arguments:
  -h, --help            show this help message and exit
  -s SOURCE, --source SOURCE
                        Solidity smart contract source code file (.sol).
  -a ABI, --abi ABI     Smart contract ABI file (.json).
  -c CONTRACT, --contract CONTRACT
                        Contract name to be fuzzed (if Solidity source code
                        file provided) or blockchain contract address (if ABI
                        file provided).
  -b BLOCKCHAIN_STATE, --blockchain-state BLOCKCHAIN_STATE
                        Initialize fuzzer with a blockchain state by providing
                        a JSON file (if Solidity source code file provided) or
                        a block number (if ABI file provided).
  --solc SOLC_VERSION   Solidity compiler version (default: latest installed
                        version). Installed compiler versions are listed.
  --evm EVM_VERSION     Ethereum VM (default: 'petersburg'). Available VM's:
                        'homestead', 'byzantium' or 'petersburg'.
  --algorithm {confuzzius,divfuzz}
                        Optimization algorithm: 'confuzzius' (Adaptative
                        Genetic Algorithm, default) or 'divfuzz'
                        (divfuzz based).
  -g GENERATIONS, --generations GENERATIONS
                        Number of generations (default: 10).
  -t GLOBAL_TIMEOUT, --timeout GLOBAL_TIMEOUT
                        Number of seconds for fuzzer to stop.
  -n POPULATION_SIZE, --population-size POPULATION_SIZE
                        Size of the population.
  -pc PROBABILITY_CROSSOVER, --probability-crossover PROBABILITY_CROSSOVER
                        Probability of crossover (default: 0.8).
  -pm PROBABILITY_MUTATION, --probability-mutation PROBABILITY_MUTATION
                        Probability of mutation (default: 0.2).
  -dw DATA_DEPENDENCY_WEIGHT, --data-dependency-weight DATA_DEPENDENCY_WEIGHT
                        Weight of data dependency in the fitness score
                        (default: 1.0, used only with --algorithm divfuzz).
  -bw BRANCH_WEIGHT, --branch-weight BRANCH_WEIGHT
                        Weight of uncovered branches in the fitness score
                        (default: 1.0, used only with --algorithm divfuzz).
  -uw UNIQUE_BRANCH_WEIGHT, --unique-branch-weight UNIQUE_BRANCH_WEIGHT
                        Weight of unique branch coverage in the fitness score
                        (default: 1.0, used only with --algorithm divfuzz).
  -r RESULTS, --results RESULTS
                        Folder or JSON file where results should be stored.
  --tag TAG             Tag to prefix the result file name.
  --seed SEED           Initialize the random number generator with a given
                        seed (default: 42).
  --cfg                 Build control-flow graph and highlight code coverage.
  --rpc-host RPC_HOST   Ethereum client RPC hostname.
  --rpc-port RPC_PORT   Ethereum client RPC port.
  --data-dependency DATA_DEPENDENCY
                        Enable/disable data dependency analysis:
                        0 - Disable, 1 - Enable (default: 0).
  --diversity DIVERSITY
                        Enable/disable diversity analysis:
                        0 - Disable, 1 - Enable (default: 0).
  --constraint-solving CONSTRAINT_SOLVING
                        Enable/disable constraint solving:
                        0 - Disable, 1 - Enable (default: 1).
  --environmental-instrumentation ENVIRONMENTAL_INSTRUMENTATION
                        Enable/disable environmental instrumentation:
                        0 - Disable, 1 - Enable (default: 1).
  --max-individual-length MAX_INDIVIDUAL_LENGTH
                        Maximal length of an individual (default: 5).
  --max-symbolic-execution MAX_SYMBOLIC_EXECUTION
                        Maximum number of symbolic execution calls before
                        resetting the population (default: 10).
  -v, --version         show program's version number and exit
```

#### Local Fuzzing (Off-Chain)

``` shell
python3 fuzzer/main.py -s examples/RemiCoin/contracts/RemiCoin.sol -c RemiCoin --solc v0.4.26 --evm byzantium -g 20 --algorithm confuzzius
```


#### Example with divfuzz Diversity Algorithm

``` shell
python3 fuzzer/main.py -s examples/TokenSale/contracts/TokenSale.sol -c TokenSale --solc v0.4.26 --evm byzantium --algorithm divfuzz -dw 1.2 -bw 0.8 -t 30
```

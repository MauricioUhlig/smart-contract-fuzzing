# Playbook: experimento DivFuzz vs Confuzzius (N repetições por contrato)

Roteiro reproduzível, derivado do trace de execução em
`dataset/curated/unsafe_delegatecall` (3 contratos × 3 repetições × 2 algoritmos).
Usa os wrappers Docker (`./parse`, `./divfuzz`, `./confuzzius`) e grava cada execução em
um arquivo próprio, para que o relatório calcule média/desvio entre as rodadas.

## 0. Variáveis

Ajuste estas variáveis; o resto do playbook usa elas.

```sh
FOLDER=dataset/curated/unsafe_delegatecall   # pasta com os .sol (relativa ao repo)
EXPERIMENT=unsafe_delegatecall               # nome do experimento (pasta de saída)
REPS=3                                        # execuções por contrato
TIMEOUT=60                                    # -t do fuzzer (segundos)
TAG=$EXPERIMENT                               # prefixo dos arquivos de resultado
RESULTS=results/$EXPERIMENT                   # saída isolada deste experimento
SOLC=v0.4.26
EVM=byzantium

# Isonomia: cada execução = 1 container com estes limites.
# Garanta REPS/concorrência × FUZZ_CPUS <= CPUs da VM e o mesmo para memória.
FUZZ_CPUS=1
FUZZ_MEM=1g
PARALLEL=2                                    # containers simultâneos (xargs -P)
```

## 1. Pré-requisitos

```sh
colima start            # VM tem que suportar amd64 (binfmt). Ajuste CPU/RAM se necessário.
docker compose build    # constrói a imagem divfuzz:latest (uma vez, ou após mudar o Dockerfile)
```

Checagem de capacidade: `REPS` não importa para concorrência; o que importa é
`PARALLEL × FUZZ_CPUS <= CPUs da VM`. Veja com `docker info --format '{{.NCPU}}'`.

## 2. Limpar o cache deste experimento

Cuidado: isto apaga só `$RESULTS`. Os resultados de outros experimentos
(`results/divfuzz`, `results/confuzzius`, etc.) **não** são tocados.

```sh
rm -rf "$RESULTS"
mkdir -p "$RESULTS/logs"
```

## 3. Preparar os contratos

```sh
./parse "$FOLDER" --json --output "utils/result-$EXPERIMENT.json"

# opcional: só o contrato de entrada (folha de herança). Se a regra for ambígua
# (0 ou >1 folhas), mantém TODOS os contratos do arquivo. Genérico: não usa
# nome de arquivo nem anotações.
./parse "$FOLDER" --json --entrypoints --output "utils/result-$EXPERIMENT.json"
```

Gera `utils/result-$EXPERIMENT.json` no formato
`[{"file": "<relativo a FOLDER>", "contracts": [{"name": "..."}]}]`.

Quantos contratos serão executados:

```sh
python3 -c "import json;d=json.load(open('utils/result-$EXPERIMENT.json'));print(sum(len(e['contracts']) for e in d),'contratos em',len(d),'arquivos')"
```

## 4. Montar a lista de tarefas (arquivo, contrato, índice)

```sh
python3 - <<EOF > /tmp/$EXPERIMENT-tasks.tsv
import json
cfg = json.load(open("utils/result-$EXPERIMENT.json"))
rows = [(e["file"], c["name"]) for e in cfg for c in e["contracts"]]
rows = [r for r in rows for _ in range($REPS)]
for i, (f, n) in enumerate(rows):
    print(f"{f}\t{n}\t{i}")
EOF
wc -l /tmp/$EXPERIMENT-tasks.tsv
```

## 5. Rodar DivFuzz (N repetições por contrato)

Parâmetros do "Parallel Batch runner" do VS Code. O wrapper `./divfuzz` já injeta
`--algorithm divfuzz`, então não repita a flag.

```sh
FUZZ_CPUS=$FUZZ_CPUS FUZZ_MEM=$FUZZ_MEM xargs -P $PARALLEL -n 3 sh -c '
  ./divfuzz -s "'"$FOLDER"'/$0" -c "$1" \
    -r "'"$RESULTS"'/divfuzz" --tag "'"$TAG"'" \
    --solc "'"$SOLC"'" --evm "'"$EVM"'" -t "'"$TIMEOUT"'" \
    --population-size 100 --probability-crossover 0.9 --probability-mutation 0.20 \
    --data-dependency-weight 0.6 --branch-weight 1 --unique-branch-weight 2.0 --diversity 1 \
    > "'"$RESULTS"'/logs/div_$2.log" 2>&1
  echo "[div] $0 -> $1 (#$2) exit=$?"
' < /tmp/$EXPERIMENT-tasks.tsv
```

## 6. Rodar Confuzzius (N repetições por contrato)

Confuzzius usa `--data-dependency 1` (config "Confuzzius - Original"); os pesos
`-dw/-bw/-uw` e `--diversity` são específicos do DivFuzz e não se aplicam aqui.

```sh
FUZZ_CPUS=$FUZZ_CPUS FUZZ_MEM=$FUZZ_MEM xargs -P $PARALLEL -n 3 sh -c '
  ./confuzzius -s "'"$FOLDER"'/$0" -c "$1" \
    -r "'"$RESULTS"'/confuzzius" --tag "'"$TAG"'" \
    --solc "'"$SOLC"'" --evm "'"$EVM"'" -t "'"$TIMEOUT"'" \
    --population-size 100 --probability-crossover 0.9 --probability-mutation 0.20 \
    --data-dependency 1 \
    > "'"$RESULTS"'/logs/conf_$2.log" 2>&1
  echo "[conf] $0 -> $1 (#$2) exit=$?"
' < /tmp/$EXPERIMENT-tasks.tsv
```

## 7. Verificar as saídas

Cada execução grava um JSON próprio: `results/$EXPERIMENT/<algo>/$TAG-<contract>-<run_id>.json`.
Nada é sobrescrito, mesmo rodando o mesmo contrato várias vezes.

```sh
echo "divfuzz:   $(ls -1 "$RESULTS"/divfuzz/*.json | wc -l)"
echo "confuzzius:$(ls -1 "$RESULTS"/confuzzius/*.json | wc -l)"
# esperado: contratos × REPS em cada
```

Resumo rápido por execução (cobertura final, seed, gerações):

```sh
python3 - <<EOF
import json, glob, os
for algo in ("divfuzz", "confuzzius"):
    print(f"== {algo} ==")
    for f in sorted(glob.glob("$RESULTS/"+algo+"/*.json")):
        d = json.load(open(f)); name = list(d)[0]; r = d[name]
        g = r["generations"][-1] if r["generations"] else {}
        print(f"  {os.path.basename(f)[:46]:46s} {name:12s} code={g.get('code_coverage',0):6.2f} "
              f"branch={g.get('branch_coverage',0):6.2f} gens={len(r['generations'])} seed={r['seed']:.4f}")
EOF
```

## 8. Gerar o relatório (média ± desvio entre as rodadas)

O gerador trata **cada arquivo como uma execução independente**.

```sh
OUT=conference_results_$EXPERIMENT

# 8.1 agregação -> CSV com mean/std/min/max por tempo
go run utils/generate-report-csv.go \
  -folder="$RESULTS" -output="$OUT" \
  -interval=5 -maxtime=$TIMEOUT

# 8.2 plots (host pode não ter pandas; roda num container nativo)
docker run --rm -v "$PWD:/app" -w /app -e MPLBACKEND=Agg python:3.12-slim \
  sh -c "pip install -q pandas matplotlib seaborn && \
  python3 utils/plot.py --output_dir=$OUT --max_time=$TIMEOUT"
```

Saídas em `$OUT/`: `aggregated_smooth_data.csv`,
`code_coverage_with_std.png`, `contract_size_comparison_with_std.png`,
`detailed_coverage_with_std.png`.

Resumo dos valores finais (global) direto do CSV:

```sh
python3 - <<EOF
import csv
rows = list(csv.DictReader(open("$OUT/aggregated_smooth_data.csv")))
for cov in ("code", "branch"):
    print(f"== {cov} (global) ==")
    for algo in sorted({r["algorithm"] for r in rows}):
        rr = [r for r in rows if r["algorithm"] == algo and r["coverage_type"] == cov and r["category"] == "global"]
        if not rr: continue
        last = max(rr, key=lambda r: float(r["time_elapsed"]))
        print(f"  {algo:12s} t={last['time_elapsed']}s mean={float(last['mean']):.2f}% "
              f"std={float(last['std']):.2f} min={float(last['min']):.2f} max={float(last['max']):.2f} n={last['sample_size']}")
EOF
```

## Notas e armadilhas

- **Por que loop direto e não `./batch-containers`?** O `batch-containers` grava sempre em
  `results/<algorithm>` (fixo). Aqui usamos `-r "$RESULTS/<algo>"` para isolar o experimento e
  poder limpar só esta pasta. Para batches grandes, `./batch-containers --repetitions N` é
  equivalente em isolamento/isonomia; use-o quando não precisar de pasta de saída própria.
- **Arquivos com vários contratos**: o loop direto e o `batch-containers` nomeiam por
  `<source>-<contract>-...`, então vários contratos no mesmo `.sol` não colidem.
- **Entrypoints**: `./parse ... --entrypoints` seleciona a folha de herança; se houver 0 ou >1
  folhas (contratos independentes), mantém todos os contratos do arquivo. É a regra genérica
  (sem depender de nome de arquivo ou anotações) e é o que garante que os N contratos de um
  arquivo ambíguo sejam processados.
- **Contratos de mesmo nome em arquivos diferentes** (ex.: `proxy.sol` e `proxy_fixed.sol`, ambos
  `Proxy`) são agrupados juntos no relatório (agrupa por nome de contrato). Para separar,
  renomeie o contrato ou ajuste o agrupamento.
- **Resultados antigos**: se apontar o `-folder` para `results/` inteiro, rodadas velhas entram
  na média. Sempre aponte para `$RESULTS` do experimento.
- **Isonomia**: `FUZZ_CPUS`/`FUZZ_MEM` definem o teto de cada container. Mantenha
  `PARALLEL × FUZZ_CPUS <= CPUs da VM`. Para comparar algoritmos com rigor, rode sequencialmente
  (`PARALLEL=1`) ou aceite a contenção de CPU/cache entre containers paralelos.
- **Reprodutibilidade**: use `--seed <fixo>` (mesmo seed entre pares) se quiser rodadas
  pareadas; sem isso cada execução sorteia um seed (registrado no JSON).

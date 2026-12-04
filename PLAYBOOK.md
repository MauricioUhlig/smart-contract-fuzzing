# Playbook: experimento DivFuzz vs Confuzzius (N repetições por contrato)

Roteiro reproduzível, derivado do trace de execução em
`dataset/pilot/unsafe_delegatecall` (3 contratos × 3 repetições × 2 algoritmos).
Usa **`./batch-containers`** (um container isolado por execução, com os limites
`FUZZ_CPUS`/`FUZZ_MEM`) — sem `xargs`/lista de tarefas manual — e grava cada
execução em um arquivo próprio, para o relatório calcular média/desvio entre as
rodadas. Um dashboard web opcional acompanha progresso, falhas e recursos ao vivo.

## 0. Variáveis

Ajuste estas variáveis; o resto do playbook usa elas.

```sh
FOLDER=dataset/pilot/unsafe_delegatecall   # pasta com os .sol (relativa ao repo)
EXPERIMENT=unsafe_delegatecall               # nome do experimento (config/relatório)
REPS=3                                        # execuções por contrato (sementes 1..REPS)
TIMEOUT=60                                    # -t do fuzzer (segundos)
SOLC=v0.4.26
EVM=byzantium

# Isonomia: cada execução = 1 container com estes limites.
# Medido: cada run usa ~1 core de CPU e <200 MB de RAM, então 256m basta.
# Para isonomia plena, PROCESSES × FUZZ_CPUS <= CPUs da VM; com menos
# núcleos os containers dividem a CPU (oversubscription).
FUZZ_CPUS=1
FUZZ_MEM=256m
PROCESSES=4                                   # containers simultâneos
```

`batch-containers` grava sempre em `results/<algorithm>` (`divfuzz`/`confuzzius`);
não há pasta de saída por experimento (ver Notas).

## 1. Pré-requisitos

```sh
colima start            # VM tem que suportar amd64 (binfmt). Ajuste CPU/RAM se necessário.
docker compose build    # constrói a imagem divfuzz:latest (uma vez, ou após mudar o Dockerfile)
```

Checagem de capacidade: `FUZZ_CPUS`/`FUZZ_MEM` são o teto de cada container.
Cada run precisa de ~1 core e <200 MB (por isso `256m`). Com `PROCESSES=4` e
`FUZZ_CPUS=1`, a isonomia plena pede **>=4 vCPUs**; em menos núcleos os 4
containers dividem a CPU (rodam, mas não isonomicamente). Memória: 4 × 256m =
1 GiB. Veja as CPUs com `docker info --format '{{.NCPU}}'`. No macOS/colima, garanta
os 4 vCPUs antes de rodar: `colima start --cpu 4 --memory 4` (redimensionar reinicia
a VM; containers com `restart: unless-stopped` voltam sozinhos).
Em **Linux nativo não há VM**: o Docker enxerga todas as CPUs do host, então basta
garantir `PROCESSES <= nproc` (nenhuma config de colima/VM é necessária).

## 2. Preparar os contratos

```sh
./parse "$FOLDER" --json --output "utils/result-$EXPERIMENT.json"

# opcional: só o contrato de entrada (folha de herança). Se a regra for ambígua
# (0 ou >1 folhas), mantém TODOS os contratos do arquivo. Genérico: não usa
# nome de arquivo nem anotações.
./parse "$FOLDER" --json --entrypoints --output "utils/result-$EXPERIMENT.json"
```

Gera `utils/result-$EXPERIMENT.json` no formato
`[{"file": "<relativo a FOLDER>", "contracts": [{"name": "..."}]}]`.

Quantas execuções por algoritmo (`contratos × REPS`):

```sh
python3 -c "import json;d=json.load(open('utils/result-$EXPERIMENT.json'));print(sum(len(e['contracts']) for e in d)*$REPS,'runs por algoritmo')"
```

## 2b. Dataset oficial (P1/P2)

Os experimentos oficiais usam o **SmartBugs Curated** fixado em `datasets.lock.json`,
não o `dataset/pilot/` (que é só o subconjunto local de teste). Baixe/valide no host:

```sh
./fetch-datasets          # checkout do commit fixado + gera utils/result-smartbugs-curated.json
./fetch-datasets --check  # só valida (não escreve)
```

O config gerado usa `--entrypoints` e, no commit fixado, tem **143 arquivos /
202 tarefas-contrato**. O `base_path` é `online-datasets/smartbugs-curated/dataset/`.

Atenção: o `versions.csv` recomenda 0.4.x para 142 arquivos e **0.5.0** para
`reentrancy/reentrancy_insecure.sol` (pragma `^0.5.0`); com `--solc v0.4.26`
esse arquivo não compila — exclua-o do batch ou use 0.5.0 nele.

```sh
FUZZ_CPUS=$FUZZ_CPUS FUZZ_MEM=$FUZZ_MEM ./batch-containers \
  utils/result-smartbugs-curated.json online-datasets/smartbugs-curated/dataset/ \
  --processes $PROCESSES --repetitions $REPS \
  --algorithm divfuzz --solc "$SOLC" --evm "$EVM" -t "$TIMEOUT" ...
```

As seções 3–6 abaixo usam o piloto; para o P1/P2 troque o config e o `base_path`
conforme acima.

## 3. (Opcional) limpar resultados e subir o dashboard

`batch-containers` grava em `results/<algorithm>` (fixo). Para um experimento
limpo, remova os resultados desses dois algoritmos — **atenção: isso apaga também
runs de outros experimentos nesses algoritmos**:

```sh
rm -rf results/divfuzz results/confuzzius
```

Dashboard ao vivo (roda no host, não em container; sobrevive à desconexão do SSH):

```sh
mkdir -p results/_dashboard
nohup python3 utils/dashboard.py --port 8080 > results/_dashboard/dashboard.log 2>&1 &
# abrir http://<host>:8080 (no notebook/celular da mesma rede)
```

O dashboard lê o estado de cada batch em `results/_dashboard/*.state` (gravado por
`batch-containers`), amostra `docker stats` e CPU/RAM do host, e mostra progresso,
falhas, ETA, recursos e os logs formatados. Ele **não** calcula cobertura; para
isso use o relatório da seção 7.

## 4. Rodar DivFuzz (N repetições por contrato)

```sh
FUZZ_CPUS=$FUZZ_CPUS FUZZ_MEM=$FUZZ_MEM ./batch-containers \
  "utils/result-$EXPERIMENT.json" "$FOLDER" \
  --processes $PROCESSES --repetitions $REPS \
  --algorithm divfuzz --solc "$SOLC" --evm "$EVM" -t "$TIMEOUT" \
  --population-size 100 --probability-crossover 0.9 --probability-mutation 0.20 \
  --data-dependency-weight 0.6 --branch-weight 1 --unique-branch-weight 2.0 --variant full
```

A semente **não** é passada aqui: `--repetitions N` gera uma lista fixa
`sementes = 1..N`, uma por repetição (prevalecendo sobre qualquer `--seed` em
`extra_args`). As saídas são `...-run01.json`, `...-run02.json`, …, e cada
`seed` efetivo vai no JSON e no state do batch (`seeds: [1..N]`). `--seed` só
faz sentido em execuções isoladas de `fuzzer/main.py`.

## 5. Rodar Confuzzius (N repetições por contrato)

Confuzzius usa `--data-dependency 1` (config "Confuzzius - Original"); os pesos
`-dw/-bw/-uw` e `--diversity` são específicos do DivFuzz e não se aplicam aqui.

```sh
FUZZ_CPUS=$FUZZ_CPUS FUZZ_MEM=$FUZZ_MEM ./batch-containers \
  "utils/result-$EXPERIMENT.json" "$FOLDER" \
  --processes $PROCESSES --repetitions $REPS \
  --algorithm confuzzius --solc "$SOLC" --evm "$EVM" -t "$TIMEOUT" \
  --population-size 100 --probability-crossover 0.9 --probability-mutation 0.20 \
  --data-dependency 1
```

## 5b. Ablação do DivFuzz (P2) — variantes 1:1

U = unicidade (`f_μ`), S = seleção por `D_ph`, X = cruzamento por
intercalação. A mutação adicionar/remover (`DiversityMutation`) é **constante**
em todas as variantes; não faz parte da ablação. `--algorithm confuzzius` é a
referência externa (sem `--variant`). Exemplos:

```sh
# full = U + S + X
./batch-containers ... --algorithm divfuzz --variant full ...
# u = somente unicidade (seleção/cruzamento no baseline)
./batch-containers ... --algorithm divfuzz --variant u ...
# x = somente cruzamento por intercalação
./batch-containers ... --algorithm divfuzz --variant x ...
# s = somente seleção por D_ph
./batch-containers ... --algorithm divfuzz --variant s ...
# base = nenhum de U/S/X (mesma mutação das variantes)
./batch-containers ... --algorithm divfuzz --variant base ...
```

Cada JSON grava `variant` e `uniqueness`; o bloco `selection_diversity` só
aparece nas variantes com S (`full`, `s`). `--diversity 1` continua válido como
alias de `--variant full`.

`batch-containers` sai com código ≠ 0 se alguma execução falhar. Se juntar os dois
algoritmos num único script, use `;` (ou trate o exit code) em vez de `&&`, senão
uma falha impede o segundo algoritmo de rodar.

## 6. Verificar as saídas

Cada execução grava um JSON próprio (`<source>-<contract>-<batch_id>-runNN.json`,
onde `NN` é a semente 01..N) e um `.log` ao lado:

```sh
echo "divfuzz:   $(ls -1 results/divfuzz/*.json 2>/dev/null | wc -l)"
echo "confuzzius:$(ls -1 results/confuzzius/*.json 2>/dev/null | wc -l)"
# esperado: contratos × REPS em cada
```

Resumo rápido por execução (cobertura final, seed, gerações):

```sh
python3 - <<'EOF'
import json, glob, os
for algo in ("divfuzz", "confuzzius"):
    print(f"== {algo} ==")
    for f in sorted(glob.glob(f"results/{algo}/*.json")):
        d = json.load(open(f)); name = list(d)[0]; r = d[name]
        g = r["generations"][-1] if r["generations"] else {}
        print(f"  {os.path.basename(f)[:46]:46s} {name:12s} code={g.get('code_coverage',0):6.2f} "
              f"branch={g.get('branch_coverage',0):6.2f} gens={len(r['generations'])} seed={r['seed']}")
EOF
```

## 7. Gerar o relatório (média ± desvio entre as rodadas)

O gerador trata **cada arquivo como uma execução independente**.

```sh
OUT=conference_results_$EXPERIMENT

# 7.1 agregação -> CSV com mean/std/min/max por tempo
# O corte pequeno/grande usa instruções EVM (code_coverage.total), não
# transações: -threshold default 3632 (torres2021).
go run utils/generate-report-csv.go \
  -folder=results -output="$OUT" \
  -interval=5 -maxtime=$TIMEOUT

# 7.2 plots (host pode não ter pandas; roda num container nativo)
docker run --rm -v "$PWD:/app" -w /app -e MPLBACKEND=Agg python:3.12-slim \
  sh -c "pip install -q pandas matplotlib seaborn && \
  python3 utils/plot.py --output_dir=$OUT --max_time=$TIMEOUT"
```

Saídas em `$OUT/`: `aggregated_smooth_data.csv`,
`code_coverage_with_std.png`, `contract_size_comparison_with_std.png`,
`detailed_coverage_with_std.png`.

Resumo dos valores finais (global) direto do CSV:

```sh
python3 - <<'EOF'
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

- **Corte por instruções (N4)**: o corte pequeno/grande passou de
  `total_transactions` para `code_coverage.total` (instruções EVM; 3.632,
  `torres2021`). Os números **119 / 7** e **120 / 8** citados em versões anteriores
  vieram da árvore antiga de `results/` (corpus anterior) e **não valem mais**;
  devem ser regenerados após o P1 no corpus oficial (142 arquivos / 201
  tarefas-contrato, após excluir o contrato que exige solc 0.5.0).
- **Pasta de saída fixa**: `batch-containers` grava em `results/<algorithm>`. Para
  isolar um experimento, use um checkout/worktree dedicado ou limpe
  `results/divfuzz`/`results/confuzzius` antes (afeta todos os experimentos
  desses algoritmos). O gerador lê **todos** os `.json` sob `-folder`.
- **Recursos isonômicos**: cada run usa ~1 core e <200 MB, então `FUZZ_CPUS=1` e
  `FUZZ_MEM=256m` bastam. `PROCESSES=4` roda 4 containers ao mesmo tempo; para
  isonomia plena isso pede >=4 vCPUs (`PROCESSES × FUZZ_CPUS <= CPUs da VM`).
  Com menos núcleos os containers dividem a CPU; para comparar algoritmos com
  rigor, reduza `PROCESSES` ou aceite a contenção de CPU/cache.
- **Timeouts**: `-t` é o timeout interno do fuzzer (checado entre gerações, então
  uma execução pode passar um pouco de `-t`). O `--timeout` do `batch-containers`
  (default 6h) é só uma trava de segurança de parede; normalmente não precisa.
- **Arquivos com vários contratos**: a saída é nomeada por `<source>-<contract>`,
  então vários contratos no mesmo `.sol` não colidem.
- **Entrypoints**: `./parse ... --entrypoints` seleciona a folha de herança; se
  houver 0 ou >1 folhas (contratos independentes), mantém todos os contratos do
  arquivo. É a regra genérica (sem depender de nome de arquivo ou anotações).
- **Mesmo nome de contrato em arquivos diferentes** (ex.: `proxy.sol` e
  `proxy_fixed.sol`, ambos `Proxy`) são agrupados juntos no relatório (agrupa por
  nome de contrato). Para separar, renomeie o contrato ou ajuste o agrupamento.
- **Estado do dashboard**: `results/_dashboard/*.state` (ignorado pelo git via
  `results/_*`) e **não** é lido pelo gerador de relatório (que só varre `.json`).
- **Reprodutibilidade / seed**: no batch (`batch-containers`), a semente vem da
  repetição: `--repetitions N` usa a lista fixa `1..N` (uma por repetição) e
  **ignora** qualquer `--seed` passado em `extra_args`. Em execuções isoladas de
  `fuzzer/main.py`, o default é `SEED=42` (`fuzzer/utils/settings.py`),
  sobrescrito por `--seed N`; o seed resolvido vai no JSON (`seed`). DivFuzz e
  Confuzzius usam a mesma lista `1..N`, permitindo rodadas pareadas por semente.
  Com seed fixo, a cobertura/transações são reproduzíveis em contratos pequenos;
  em contratos complexos ainda há variação porque o timeout de 100 ms do z3 pode
  retornar `unknown` conforme a carga da CPU. Para rodadas estritamente
  comparáveis use `-g` em vez de `-t`.

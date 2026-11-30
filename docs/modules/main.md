# `python/main.py`

CLI entry point. Parses arguments, builds an `OrchestratorConfig`, runs it, prints each platform's answer and then the speedup table for that instance (`benchmark_analysis.speedup_table()`). All the actual logic is in `orchestrator.py` and below.

```sh
./run.sh --platforms exact_cpu scalar avx2 --k 2 --t0 2.0 --t1 0.02
```

That solves the real Alzheimer's instance, built from downloaded public data. Today's curated candidate list gives only 3 eligible drugs, too small to time the solvers. `--synthetic N` solves a random N-drug instance instead. It uses the same value ranges as the real one, needs no download, and is seeded by `--seed`:

```sh
./run.sh --synthetic 512 --platforms scalar avx2 --k 5 --t0 2.0 --t1 0.02
```

`./run.sh` (WSL or Linux) wraps all of this in a menu, and `./run.sh <options>` passes the options to `main.py` unchanged; `run.bat` does the same on native Windows.

For the quantum solver (`qaoa`), one circuit takes one qubit per drug (up to 26; the menu's item 6 allows 4–22), and `--qaoa-window M` solves larger problems M drugs at a time. `--qaoa-ansatz xy` uses the XY circuit, whose samples all pick exactly k drugs; on the pipeline's 16-drug, k = 3 problem the default (`standard`) circuit missed the optimum on every seed and XY found it on every seed:

```sh
./run.sh --synthetic 16 --platforms exact_cpu qaoa --k 3 --qaoa-ansatz xy
```

Always pass `--platforms`: the default list includes `cuda` (needs a CUDA build) and `qaoa` (needs CUDA-Q, built from WSL or Linux). `scalar`, `avx2`, `cuda` and `cuda_v2` need `--t0`/`--t1`. The GPU platforms run every chain at once, so give them many (`--chains 4096`); with a handful of chains they are far slower than the CPU. `exact_cpu` and `--brute-force-check` try every k-combination, so keep them to small N.

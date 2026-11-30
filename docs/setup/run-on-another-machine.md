# Running the benchmarks on another machine (bigger GPU)

Step-by-step commands to build this project on a fresh machine, check that it works, run every study, and send the results back. Copy each block as written. Lines starting with `#` are comments.

These commands are for the combined version of the code, which has `./run.sh` and builds AVX2 on Linux. It is on GitHub's `main` branch; section 2 explains how to bring the project folder over. The `QA-validation` branch on GitHub has its own version of this guide, for its own code.

The older GPU studies in `data/` come from an RTX 3050 Ti **Laptop** GPU (4 GB, 20 SMs); the [evaluation pipeline](../modules/evaluation.md#results-full-run-2026-11-30) has since been run on an RTX 5070 Ti (16 GB). A bigger GPU than the laptop's helps in three places:
- **GPU simulated annealing** (more chains in flight).
- **GPU exact search**: data-centre cards such as A100/H100 run FP64 at half rate, against 1/64 on GeForce.
- **QAOA circuits**: the state vector needs 8 bytes × 2ⁿ, so more GPU memory means more qubits.

**Total time:** about 1 h of setup, then 3–6 h of runs (they can run unattended).

---

## 0. What the machine needs

| | |
|---|---|
| OS | **Linux** (Ubuntu 22.04/24.04 or Arch), or **Windows 10/11 with WSL 2**. CUDA-Q has no native Windows build |
| GPU | NVIDIA, compute capability ≥ 7.0 (Volta or newer), recent driver |
| Disk | ~10 GB free (CUDA toolkit + CUDA-Q ≈ 8 GB) |
| RAM | 16 GB+ |
| Power | a desktop, or a laptop **plugged in**: the scripts refuse to time on battery |

Check the GPU first:

```sh
nvidia-smi
# Note "CUDA Version: 12.x" or "13.x" in the header and the GPU memory (e.g. 24576MiB).
```

On **Windows**, install the latest NVIDIA Windows driver, then in an **admin PowerShell**:

```powershell
wsl --install -d Ubuntu-24.04
wsl --update
```

Open "Ubuntu 24.04" from the Start menu and do **everything below inside it**. Do not install a Linux NVIDIA driver inside WSL; `nvidia-smi` must already work there.

---

## 1. Install the toolchain

### Ubuntu 24.04 (native or WSL)

```sh
sudo apt update
sudo apt install -y build-essential cmake ninja-build nasm git curl wget pkg-config python3-venv

# CUDA toolkit (nvcc, Nsight Systems, Nsight Compute) from NVIDIA's repository.
# Native Ubuntu:
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
# WSL instead (use this line, not the one above):
# wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install -y cuda-toolkit      # includes nsight-systems and nsight-compute
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
source ~/.bashrc
nvcc --version                        # must print a CUDA version
```

(Ubuntu 22.04: replace `ubuntu2404` with `ubuntu2204` in the URL.)

### Arch Linux

```sh
sudo pacman -S --needed base-devel cmake ninja nasm git curl nvidia cuda nsight-systems nsight-compute
# reboot if the nvidia driver was just installed
```

### uv (optional: faster Python setup; without it the build uses python3's venv and pip)

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc        # or open a new terminal
uv --version
```

### CUDA-Q (the QAOA simulator and its compiler `nvq++`)

Pick the installer that matches the **major** CUDA version from `nvidia-smi` (cu12 or cu13):

```sh
mkdir -p ~/cudaq-dl && cd ~/cudaq-dl
# CUDA 13.x:
curl -LO https://github.com/NVIDIA/cuda-quantum/releases/download/0.17.0/install_cuda_quantum_cu13.x86_64
sudo -E bash install_cuda_quantum_cu13.x86_64 --accept
# CUDA 12.x instead:
# curl -LO https://github.com/NVIDIA/cuda-quantum/releases/download/0.17.0/install_cuda_quantum_cu12.x86_64
# sudo -E bash install_cuda_quantum_cu12.x86_64 --accept
cd ~ && rm -r ~/cudaq-dl
echo '[ -f /opt/nvidia/cudaq/set_env.sh ] && . /opt/nvidia/cudaq/set_env.sh' >> ~/.bashrc
source ~/.bashrc
nvq++ --version         # must print a version
```

More detail and a GPU smoke test: [`cuda-q.md`](cuda-q.md).

---

## 2. Get the code and the data

Copy this project folder to the other machine as `~/CSC612M-MSARCH-PAPER`, leaving out `build/`, `build-linux/`, `build-cudaq/` and `.venv/`. Then:

```sh
cd ~/CSC612M-MSARCH-PAPER
```

The real-drug instances and their cached sources (`data/raw/`, ~4 MB: DGIdb, NCBI Gene, STRING, ClinicalTrials.gov, with the SHA-256 manifest in `data/frozen/`) come with the folder. Check:

```sh
ls data/raw/extended                # must list: all_targets  no_pk_genes
```

---

## 3. Build and test

```sh
cd ~/CSC612M-MSARCH-PAPER
./run.sh --build                   # Python env + all native modules incl. CUDA and CUDA-Q (~5 min); run it in a terminal, it asks first
```

The build ends with `done -- module_... built into python/` lines for `module_1`, `module_2`, `module_2_avx` (AVX2), `module_4_cuda` and `module_3_qaoa`.

Run every test (about 2 min). **All must pass** before any benchmark:

```sh
ctest --test-dir build-linux -C Release --output-on-failure   # C, AVX2 and CUDA SA vs scalar, bit for bit
ctest --test-dir build-cudaq --output-on-failure              # QAOA math, no GPU (if the folder path has spaces, use the folder the build printed)
./run.sh --py -m pytest -q tests                              # everything through Python
```

Record the machine (it is sent back with the results):

```sh
{ date; uname -a; lscpu | grep -E "Model name|^CPU\(s\)"; free -h | head -2;
  nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,power.limit --format=csv;
  nvcc --version | tail -1; nvq++ --version 2>&1 | head -1; } > data/machine.txt
cat data/machine.txt
```

---

## 4. Run the studies

Run them **one at a time** (they all use the GPU and time it), from the repo root, in `tmux` so a closed terminal does not stop them:

```sh
sudo apt install -y tmux     # Arch: sudo pacman -S tmux
tmux new -s bench            # detach: Ctrl-b then d ; come back: tmux attach -t bench
```

`--fresh` makes each study start from empty files on this machine. If a run is interrupted, re-run the same command (with `--fresh`).

### 4.1 GPU simulated annealing: throughput, time to answer, energy (≈ 30–60 min)

Larger sizes and chain counts than the laptop could run:

```sh
./run.sh --py python/bench_cuda_sa.py --fresh \
    --sizes 64,256,1024,2048,4096,8192 \
    --chains 1,64,512,4096,16384,65536
```

Writes `data/cuda_sa_report.md` and figures `docs/figures/60_*`, `61_*`.

### 4.2 All modules vs the exact CPU solver, λ = 2 (≈ 30 min)

```sh
./run.sh --py python/summary_study.py --fresh
```

Writes `data/summary_report.md` and `docs/figures/70_scaling.*`.

### 4.3 Extended study: more seeds, n up to 256, bigger QAOA circuits (≈ 2–4 h)

Choose the widest single QAOA circuit from the GPU memory. The state is 8 bytes × 2ⁿ, plus about 1–2 GB of headroom:

| GPU memory | `--max-qubits` | `--circuit-n` |
|---|---|---|
| 8 GB | 28 | `12,16,20,22,24,26,28` |
| 12–16 GB | 29 | `12,16,20,22,24,26,28,29` |
| 24 GB | 30 | `12,16,20,22,24,26,28,30` |
| 40–48 GB | 31 | `12,16,20,22,24,26,28,30,31` |
| 80 GB | 32 | `12,16,20,22,24,26,28,30,32` |

Example for a 24 GB card:

```sh
./run.sh --py python/summary_study.py --extended --fresh \
    --max-qubits 30 --circuit-n 12,16,20,22,24,26,28,30
```

Each extra qubit roughly **doubles** the time of one circuit. Calibration from the laptop (RTX 3050 Ti, 4 GB): a full 24-qubit solve took about 3 min, and at 27 qubits one circuit evaluation took about 3.5 s, so a full solve (about 450 evaluations) takes about 26 min. Thirty qubits is 8× that per evaluation, so expect hours per run unless the GPU is much faster. If the study is too slow, stop it (Ctrl-c) and rerun with a shorter `--circuit-n` (e.g. up to 28).

Writes `data/summary_ext_report.md` and `docs/figures/71_scaling_ext.*`.

### 4.4 QAOA improvements: XY mixer and decomposition search (≈ 30–45 min)

```sh
./run.sh --py python/qaoa_improvements_study.py --fresh
```

Writes `data/qaoa_improvements_report.md` and `docs/figures/54_qaoa_improvements.*`.

### 4.4b The same scaling at realistic sparsity (≈ 2–3 h)

The synthetic instances above put a penalty on **every** drug pair. The real data has only about 8% nonzero pairs, and that makes the problem much easier for local search (`data/decomposition_diagnosis_report.md`). Repeat the extended study at the real density, using the same `--max-qubits` / `--circuit-n` as in 4.3:

```sh
./run.sh --py python/summary_study.py --extended --fresh --density 0.08 \
    --max-qubits 30 --circuit-n 12,16,20,22,24,26,28,30
```

Writes `data/summary_ext_d0.08_report.md` and `docs/figures/71_scaling_ext_d0.08.*`. It does not touch the dense results from 4.3.

### 4.5 Nsight profiling of the CUDA SA kernels (≈ 5 min)

Nsight Systems runs as a normal user. Nsight Compute needs access to the GPU performance counters, so on native Linux run it with `sudo`:

```sh
scripts/profile_cuda.sh nsys
sudo -E env PATH="$PATH" scripts/profile_cuda.sh ncu
# Bigger problem (optional): add  --n 4096 --chains 16384
```

If `ncu` reports no access to the GPU performance counters even with sudo (common on WSL), enable counter access in the **Windows** NVIDIA Control Panel (Desktop → Enable Developer Settings → Manage GPU Performance Counters → "Allow access to all users"), then retry. The `nsys` results don't need it. Ubuntu's own Nsight packages did not work in WSL when tried (see [`../modules/sa-cuda.md`](../modules/sa-cuda.md#profiling)); NVIDIA's `cuda-toolkit` above brings its own.

Writes `build-linux/profiles/` (reports, and `ncu/nsight_summary.md`).

---

## 5. Send the results back

```sh
cd ~/CSC612M-MSARCH-PAPER
tar czf results-$(hostname)-$(date +%Y%m%d).tgz \
    data/machine.txt data/*_report.md data/*_runs.jsonl data/*_energy.jsonl \
    docs/figures/*.png docs/figures/*.pdf build-linux/profiles 2>/dev/null
ls -lh results-*.tgz
```

Send that one `.tgz` file. *(Project owner: extract it into `data/machines/<name>/` with `mkdir -p data/machines/<name> && tar xzf results-*.tgz -C data/machines/<name>`. Every report states which GPU produced it.)*

---

## Optional: native Windows

AVX2 now builds on Linux and WSL too, so the steps above already time it (`build-linux/Release/sa_bench`). To also measure it natively on Windows (Visual Studio or MinGW, plus NASM), run `run.bat` in a Windows copy of the folder and choose the speed benchmark. It builds everything except QAOA.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `nvq++ (CUDA-Q) not found` | `source /opt/nvidia/cudaq/set_env.sh`, or re-run the CUDA-Q step |
| `dataset no_pk_genes not cached` / real runs skipped | your copy must include `data/raw/extended/` |
| `module_4_cuda was not built (no CUDA compiler found)` | `nvcc` is not on PATH: `export PATH=/usr/local/cuda/bin:$PATH` and rebuild |
| `--target nvidia` fails / QAOA tests fail but others pass | the CUDA-Q cu12/cu13 installer does not match `nvidia-smi`; reinstall the matching one |
| `on battery power: timings would be wrong` | plug the laptop in |
| `QAOA on N qubits exceeds max_qubits` | add `--max-qubits N` (and check the memory table above) |
| CUDA out of memory in a QAOA run | lower `--max-qubits` / `--circuit-n` by 1 |
| a test fails | stop and send the full `pytest` / `ctest` output; do not run benchmarks on a failing build |

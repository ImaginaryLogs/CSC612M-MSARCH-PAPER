# Installing CUDA-Q and `nvq++`

The `qaoa` platform is a native C++ module compiled by CUDA-Q's compiler `nvq++`, so it is timed the same way as the scalar / AVX2 / CUDA simulated-annealing backends. This page covers installing CUDA-Q's C++ toolchain. `pip install cudaq` gives only the Python API, without `nvq++`, so it is **not** enough.

Tested with **CUDA-Q 0.17.0**:

- Arch Linux: CUDA 13.3, driver 610, RTX 3050 Ti Laptop GPU.
- WSL (2026-11-30): Ubuntu 26.04, CUDA 13.1.1, driver 610.88, RTX 5070 Ti, the `cu13` installer. `qaoa_math_test` and the 29 tests in `tests/test_qaoa.py` and `tests/test_cudaq_load.py` passed. `./run.sh --platforms exact_cpu qaoa` found the same team as exhaustive search on the real data (k = 2) and on 12 synthetic drugs (k = 3). On 20 synthetic drugs (k = 3) it returned a valid but worse team.

## Pick the installer

From the [CUDA-Q releases page](https://github.com/NVIDIA/cuda-quantum/releases), use the asset that matches the CUDA version shown in the `nvidia-smi` header:

| `nvidia-smi` CUDA version | Installer |
|---|---|
| 13.x | `install_cuda_quantum_cu13.x86_64` |
| 12.x | `install_cuda_quantum_cu12.x86_64` |

Disk space: about 1.6 GB for the download and about 4 GB once installed in `/opt/nvidia/cudaq`. Have **at least 8 GB free** before you start.

## Arch Linux

1. **NVIDIA driver and CUDA toolkit.**
   ```sh
   sudo pacman -S nvidia cuda     # or nvidia-open; reboot after a driver install
   nvidia-smi                     # header shows "CUDA ... Version: 13.x"
   /opt/cuda/bin/nvcc --version
   ```
2. **Download and run the installer.** It is a self-extracting shell script and needs root:
   ```sh
   mkdir -p ~/Downloads/cudaq && cd ~/Downloads/cudaq
   curl -LO https://github.com/NVIDIA/cuda-quantum/releases/download/0.17.0/install_cuda_quantum_cu13.x86_64
   sudo -E bash install_cuda_quantum_cu13.x86_64 --accept
   cd ~ && rm -r ~/Downloads/cudaq   # gets the 1.6 GB back
   ```
3. **Put `nvq++` on your PATH.** Add this line to `~/.zshrc` or `~/.bashrc`:
   ```sh
   [ -f /opt/nvidia/cudaq/set_env.sh ] && . /opt/nvidia/cudaq/set_env.sh
   ```
   `scripts/build_native.sh` sources this file itself when it exists, so builds work even without this step.
4. **Verify** (see [below](#verify)).

To uninstall, run `sudo bash /opt/nvidia/cudaq/uninstall.sh`.

## Windows (via WSL 2)

CUDA-Q has **no native Windows build**. On Windows it runs inside WSL 2, which still uses your NVIDIA GPU.

1. **Windows side.** Install the latest NVIDIA Windows driver; it provides GPU access inside WSL. Do **not** install a Linux NVIDIA driver inside WSL. Then, in an admin PowerShell:
   ```powershell
   wsl --install -d Ubuntu-24.04
   wsl --update
   ```
2. **Inside Ubuntu (WSL).** `nvidia-smi` must list your GPU; note the CUDA version in its header. Install the project's build tools, plus the CUDA libraries CUDA-Q needs:
   ```sh
   sudo apt-get update
   sudo apt-get install -y build-essential cmake ninja-build nasm curl git
   # Ubuntu 26.04: CUDA 13.1 from the Ubuntu archive (compiler and the libraries CUDA-Q loads)
   sudo apt-get install -y cuda-compiler-13-1 cuda-cudart-dev-13-1 cuda-nvrtc-13-1 libcusolver-13-1 \
       libcusparse-13-1 libcublas-13-1 libcurand-13-1 libnvjitlink-13-1
   ```
   Then run the same installer steps as Arch step 2 (pick cu12 or cu13 from the `nvidia-smi` header), and add `set_env.sh` to `~/.bashrc` as in Arch step 3. NVIDIA tests CUDA-Q's binaries on Ubuntu 22.04 and 24.04.
3. **Build the project from WSL** with `./run.sh --build`, which builds `qaoa` when it finds `nvq++`. A checkout on the Windows drive (`/mnt/c/...`) works too, since the WSL build uses its own folders; one on the WSL filesystem (`~/...`) builds faster.

   `nvq++` splits paths at spaces, so it fails in a folder such as `/mnt/c/Users/First Last/...`. For a checkout like that, the build script builds `qaoa` through a link without spaces, into `~/.cache/csc612m-ad-combo/<id>/build-cudaq` (it prints the folder; run its math test with `ctest --test-dir <folder>`). Otherwise it builds in `build-cudaq/`. Either way it runs one job at a time: `nvq++` first writes each object into the build folder under the source's name, so parallel jobs take each other's objects, and the module and the math test compile the same sources for different targets.

   `run.bat` builds the Windows-native modules with Visual Studio and cannot build `qaoa`. Set `AD_SKIP_CUDAQ=1`, or run `run.bat --skip-cudaq`, to silence its CUDA-Q check.

## Verify

```sh
cat > /tmp/ghz.cpp <<'EOF'
#include <cudaq.h>
__qpu__ void ghz(int n) {
  cudaq::qvector q(n);
  h(q[0]);
  for (int i = 0; i < n - 1; i++) x<cudaq::ctrl>(q[i], q[i + 1]);
  mz(q);
}
int main() { cudaq::sample(1000, ghz, 20).dump(); }
EOF
nvq++ --target nvidia /tmp/ghz.cpp -o /tmp/ghz && /tmp/ghz
```
The output should show roughly 500/500 split between all-zeros and all-ones, e.g. `{ 000…0:500 111…1:500 }`. If `--target nvidia` fails, the GPU isn't visible to CUDA-Q. Check `nvidia-smi` first, then try `--target qpp-cpu` to confirm the CPU path works.

## How the module loads

`scripts/build_native.sh` builds `src/qaoa/` with `nvq++` and copies two files into `python/`: `module_3_qaoa.*.so` and `module_3_qaoa.preload`. The second lists the CUDA-Q platform and simulator libraries for the build target (`AD_CUDAQ_TARGET=nvidia` by default, or `qpp-cpu` for CPU simulation). `python/module_interface.py` imports the module in a separate worker process and loads those libraries globally first; see `docs/modules/module-interface.md` for why. `tests/test_cudaq_load.py` checks the whole path.

## Building without CUDA-Q

`scripts/build_native.sh` stops with an error when `nvq++` is missing. To build only the other modules, use either:

```sh
scripts/build_native.sh --skip-cudaq
AD_SKIP_CUDAQ=1 scripts/build_native.sh
```
Without the module, the `qaoa` platform reports that it is not built.

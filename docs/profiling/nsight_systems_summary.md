# Nsight Systems summary: GPU simulated annealing

`scripts/profile_nsight.sh --nsys-only` on the RTX 3050 Ti Laptop GPU (Nsight Systems 2026.5, CUDA 13.4),
`build/sa_cuda_bench --version both --n 1024 --k 5 --chains 4096 --sweeps 10 --repeat 2`.
Raw report: `sa_cuda_nsys.nsys-rep` (open in the Nsight Systems GUI); text summary: `sa_cuda_nsys_stats.txt`.

| | v1 `sa_v1_kernel` (thread/chain) | v2 `sa_v2_kernel` (warp/chain) |
|---|---|---|
| kernel time (mean of 2) | 2.73 s | 0.350 s (7.8x faster) |
| share of GPU time | 88.7% | 11.3% |

| Where the time goes (both kernels, 4 launches) | time | share |
|---|---|---|
| kernels | 6.16 s | 99.93% |
| host -> device copies (16; mostly the 4 MB lambda*P matrix) | 4.4 ms | 0.07% |
| device -> host copies (12: best teams, counters) | 0.1 ms | <0.01% |
| kernel launch (cudaLaunchKernel, mean) | 0.18 ms | -- |
| first CUDA call (context creation, inside the first cudaMalloc) | 176 ms | once per process; excluded from t_kernel |

Reading: the GPU work is all kernel; transfers and launches are negligible at this size, so the
speedups in `data/cuda_sa_report.md` are kernel speedups, not transfer artefacts. `cudaMemcpy`
dominates the CPU-side API time only because the device-to-host copy waits for the kernel.

Nsight Compute (per-kernel occupancy, cache hit rates, warp-stall reasons) still needs GPU
performance-counter access: `sudo -E env PATH="$PATH" scripts/profile_nsight.sh --ncu-only`
(see the script header). Its summary will go to `nsight_summary.md`.

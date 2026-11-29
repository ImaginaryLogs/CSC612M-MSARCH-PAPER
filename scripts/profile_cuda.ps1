<#
.SYNOPSIS
  Profiles CUDA simulated annealing v1, v2 and v2 lane-0 with NVIDIA Nsight.

.DESCRIPTION
  -Tool nsys  Nsight Systems: a timeline of one whole solve per size and kernel, then
              summary.csv (kernel time, gaps between launches, copies, kernel resources).
              No administrator rights needed.
  -Tool ncu   Nsight Compute: GPU hardware counters for one launch early in the run and
              one late, exported to .ncu-rep and .csv. Reading the counters needs an
              Administrator PowerShell (otherwise ERR_NVGPUCTRPERM), unless the NVIDIA
              Control Panel already lets all users read them.

  Both run "sa_cuda_bench --single", which solves the benchmark's synthetic instance.
  Needs a build with CUDA (run.bat makes build\Release\sa_cuda_bench.exe). Close other
  GPU-heavy programs first. Results and how to read them: docs\modules\sa-cuda.md.

  -ExecutionPolicy Bypass below lets that one run use this script under Windows' default
  policy, which blocks scripts. It changes no saved setting.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\profile_cuda.ps1 -Tool nsys

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\profile_cuda.ps1 -Tool ncu   (as Administrator)
#>
param(
    [Parameter(Mandatory = $true)][ValidateSet("nsys", "ncu")][string]$Tool,
    [string]$Bench,   # default: build\Release\sa_cuda_bench.exe in this repository
    [string]$Out      # default: build\profiles\<tool> (build\ is git-ignored)
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
if (-not $Bench) { $Bench = Join-Path $repo "build\Release\sa_cuda_bench.exe" }
if (-not $Out) { $Out = Join-Path $repo "build\profiles\$Tool" }
if (-not (Test-Path $Bench)) { throw "no benchmark at $Bench; build with run.bat first" }
New-Item -ItemType Directory -Force $Out | Out-Null

# The newest installed version of a tool under C:\Program Files\NVIDIA Corporation.
function Find-NsightTool([string]$Pattern, [string]$Relative) {
    $dir = Get-ChildItem "$env:ProgramFiles\NVIDIA Corporation" -Directory -Filter $Pattern -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending | Select-Object -First 1
    if (-not $dir) { throw "$Pattern is not installed (it comes with the CUDA Toolkit)" }
    return Join-Path $dir.FullName $Relative
}

# Runs a profiler and returns everything it printed. Windows PowerShell turns a native
# program's stderr into errors, so they must not stop the script here.
function Invoke-Profiler([string]$Program, [string[]]$Arguments) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { return & $Program @Arguments 2>&1 | ForEach-Object { "$_" } }
    finally { $ErrorActionPreference = $previous }
}

function ConvertTo-Number([string]$Text) {
    if (-not $Text) { return 0.0 }
    return [double]::Parse($Text, [Globalization.CultureInfo]::InvariantCulture)
}

if ($Tool -eq "nsys") {
    $nsys = Find-NsightTool "Nsight Systems*" "target-windows-x64\nsys.exe"
    # n, chains, kernels. n = 64 with 16,384 chains is where v1 beats v2 lane-0.
    $runs = @(
        @{ n = 64; chains = 16384; kernels = "v1", "v2", "lane0" },
        @{ n = 256; chains = 4096; kernels = "v1", "v2", "lane0" },
        @{ n = 1024; chains = 4096; kernels = "v1", "v2" },
        @{ n = 2048; chains = 4096; kernels = "v1", "v2", "lane0" },
        @{ n = 4096; chains = 4096; kernels = "v1", "v2" },
        @{ n = 8192; chains = 4096; kernels = "v1", "v2" }
    )
    $summary = @()
    foreach ($run in $runs) {
        foreach ($kernel in $run.kernels) {
            $name = "{0}_n{1}" -f $kernel, $run.n
            $report = Join-Path $Out $name
            $single = @("--single", $kernel, "--n", "$($run.n)", "--chains", "$($run.chains)")
            # Speed and accept rate come from a run without the profiler. (nsys does not
            # pass the program's output through a pipe, and tracing adds overhead.)
            $line = Invoke-Profiler $Bench $single | Where-Object { $_ -like "single *" } | Select-Object -First 1
            if (-not $line) { throw "$name failed: $Bench $single" }
            $info = @{}
            foreach ($pair in $line.Substring(7).Split(" ")) { $key, $value = $pair.Split("="); $info[$key] = $value }

            $traced = Invoke-Profiler $nsys (@("profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
                "--force-overwrite=true", "-o", $report, $Bench) + $single)
            if (-not (Test-Path "$report.nsys-rep")) { $traced; throw "$name produced no report" }
            Invoke-Profiler $nsys @("stats", "--report", "cuda_gpu_trace", "--format", "csv",
                "--force-export=true", "--force-overwrite=true", "--output", $report, "$report.nsys-rep") | Out-Null
            $rows = Import-Csv "$($report)_cuda_gpu_trace.csv"
            $launches = @($rows | Where-Object { $_.Name -match "sa2?_run_kernel" } |
                Sort-Object { ConvertTo-Number $_."Start (ns)" })
            $busy = 0.0
            foreach ($row in $launches) { $busy += ConvertTo-Number $row."Duration (ns)" }
            $first = ConvertTo-Number $launches[0]."Start (ns)"
            $last = $launches[$launches.Count - 1]
            $span = (ConvertTo-Number $last."Start (ns)") + (ConvertTo-Number $last."Duration (ns)") - $first
            $longest = 0.0
            foreach ($row in $launches) { $longest = [Math]::Max($longest, (ConvertTo-Number $row."Duration (ns)")) }
            $setup = 0.0
            foreach ($row in ($rows | Where-Object { $_.Name -match "sa2?_init_kernel" })) { $setup += ConvertTo-Number $row."Duration (ns)" }
            $copies = 0.0
            foreach ($row in ($rows | Where-Object { $_.Name -match "memcpy|memset" })) { $copies += ConvertTo-Number $row."Duration (ns)" }

            $summary += [pscustomobject]@{
                kernel = $kernel; n = $run.n; chains = $run.chains
                msteps_per_s = $info["msteps_per_s_kernel"]; accept_rate = $info["accept_rate"]
                update_global_gb_per_s = $info["update_global_gb_per_s"]
                launches = $launches.Count
                run_kernel_ms = "{0:F1}" -f ($busy / 1e6)
                longest_launch_ms = "{0:F1}" -f ($longest / 1e6)
                gaps_ms = "{0:F2}" -f (($span - $busy) / 1e6)
                gaps_pct = "{0:F2}" -f (100.0 * ($span - $busy) / $span)
                setup_kernel_ms = "{0:F2}" -f ($setup / 1e6)
                copies_ms = "{0:F2}" -f ($copies / 1e6)
                blocks = $last.GrdX; threads_per_block = $last.BlkX
                registers_per_thread = $last."Reg/Trd"
                chains_per_block = $info["chains_per_block"]
                shared_bytes_per_block = $info["shared_bytes_per_block"]
            }
            Write-Host ("{0,-12} {1,10} Msteps/s  {2,3} launches  gaps {3,6}%" -f $name,
                $info["msteps_per_s_kernel"], $launches.Count, $summary[-1].gaps_pct)
        }
    }
    $summary | Export-Csv -NoTypeInformation -Encoding ASCII (Join-Path $Out "summary.csv")
    Write-Host "Reports and summary.csv are in $Out (open a .nsys-rep in the Nsight Systems app)."
    exit 0
}

# --- Nsight Compute ---------------------------------------------------------------------
$ncu = Find-NsightTool "Nsight Compute*" "ncu.bat"
$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
    ).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {
    Write-Host "Not an Administrator PowerShell: this works only if all users may read GPU counters."
}

# n, chains, launch size (proposals per chain, about 5-20 ms of GPU time), kernels.
$runs = @(
    @{ n = 64; chains = 16384; steps = 1024; kernels = "v1", "v2", "lane0" },
    @{ n = 256; chains = 4096; steps = 1024; kernels = "v1", "v2", "lane0" },
    @{ n = 2048; chains = 4096; steps = 256; kernels = "v1", "v2" },
    @{ n = 8192; chains = 4096; steps = 64; kernels = "v1", "v2" }
)
# Where in the run each profiled launch starts.
$phases = @{ early = 0.10; late = 0.85 }
$sections = "LaunchStats", "Occupancy", "SpeedOfLight", "WarpStateStats", "ComputeWorkloadAnalysis", "MemoryWorkloadAnalysis"

foreach ($run in $runs) {
    # As sa_cuda_bench: max(20, 25600 / n) sweeps of n proposals.
    $total = [long]([Math]::Max(20, [Math]::Floor(25600 / $run.n))) * $run.n
    foreach ($phase in "early", "late") {
        # With --launch-steps X the launches are 16, 64, 256, ... capped at X.
        $skip = 0; $start = [long]0; $size = [long]16
        while ($start -lt $phases[$phase] * $total) {
            $start += $size
            $size = [Math]::Min([long]$run.steps, 4 * $size)
            $skip++
        }
        foreach ($kernel in $run.kernels) {
            $name = "{0}_n{1}_{2}" -f $kernel, $run.n, $phase
            $report = Join-Path $Out $name
            Write-Host "$name (launch $skip, proposals $start to $($start + $size - 1) of $total per chain)"
            $arguments = @("--kernel-name", "regex:sa2?_run_kernel", "--launch-skip", "$skip",
                "--launch-count", "1", "--kill", "yes", "--force-overwrite", "-o", $report)
            foreach ($section in $sections) { $arguments += @("--section", $section) }
            $arguments += @($Bench, "--single", $kernel, "--n", "$($run.n)", "--chains", "$($run.chains)",
                "--launch-steps", "$($run.steps)")
            $text = Invoke-Profiler $ncu $arguments
            if ($text -match "ERR_NVGPUCTRPERM") {
                throw "no access to GPU performance counters: run this from an Administrator PowerShell"
            }
            if (-not (Test-Path "$report.ncu-rep")) { $text; throw "$name produced no report" }
            Invoke-Profiler $ncu @("--import", "$report.ncu-rep", "--csv", "--page", "details") |
                Where-Object { $_ -like '"*' } | Set-Content -Encoding ASCII "$report.csv"
        }
    }
}
Write-Host "Reports (.ncu-rep for the Nsight Compute app, and .csv) are in $Out"

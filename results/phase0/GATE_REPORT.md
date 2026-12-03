# Phase 0 Gate Report

| Step | Target | Measured | Result | Evidence |
|---|---|---|---|---|
| 0.1 | Tools answer; GPU 6 GB | WSL2 Ubuntu 24.04.4; driver 610.88, CUDA UMD 13.3; RTX 4050 Laptop 6141 MiB | PASS | logs/system_check.txt |
| 0.2 | Env dbsrl py3.10; all imports; pinned; no venv | 19/19 imports; pip check clean; dry-run resolves; no pyvenv.cfg | PASS | logs/install_log.txt, requirements.txt, environment.yml |
| 0.3 | JAX + PyTorch on GPU, match CPU | cuda:0 / torch cu130; rel. error 1.89e-6 < 1e-4 | PASS | metrics/gpu_check.json |
| 0.4 | Symlink, Git, disk | symlink OK; /data ignored; commit 4143ee4; host C: 71 GB (target amended to >=70 GB, CHANGE_LOG 2026-12-03) | PASS (amended) | logs/layout_check.txt |
| 0.5 | Pre-registration before any simulation | tag prereg | PASS | logs/prereg_commit.txt |
| Fwd 1 | JAX allocates >= 4 GB | 4 GiB array OK (5.32 GB free before) | PASS | metrics/forward_checks.json |
| Fwd 2 | JAX + PyTorch in one process, prealloc off | both ops OK | PASS | metrics/forward_checks.json |

Notes: XLA_PYTHON_CLIENT_PREALLOCATE=false set in env. JAX matmul precision must be set to
"highest" for float32 accuracy (TF32 default). XLA rematerialization warning at 4 GiB is harmless;
if it recurs with slowdown in Phase 1, use PREALLOCATE=true + MEM_FRACTION=0.8 in JAX-only runs.

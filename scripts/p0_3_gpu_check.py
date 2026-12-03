import os, json; os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np, jax, jax.numpy as jnp, torch
jax.config.update("jax_default_matmul_precision", "highest")
torch.backends.cuda.matmul.allow_tf32 = False

A = np.random.default_rng(0).standard_normal((2048, 2048), dtype=np.float32)
ref = A.astype(np.float64) @ A.astype(np.float64)
rel = lambda X: float(np.abs(X - ref).max() / np.abs(ref).max())

out = dict(jax_version=jax.__version__, jax_devices=[str(d) for d in jax.devices()],
           torch_version=torch.__version__, torch_cuda=torch.version.cuda,
           torch_cuda_available=torch.cuda.is_available(), tol=1e-4)

gpus = [d for d in jax.devices() if d.platform == "gpu"]
if gpus:
    x = jax.device_put(A, gpus[0])
    out["jax_rel_err"] = rel(np.asarray(jnp.dot(x, x).block_until_ready()))
if torch.cuda.is_available():
    out["torch_device"] = torch.cuda.get_device_name(0)
    t = torch.from_numpy(A).cuda()
    out["torch_rel_err"] = rel((t @ t).cpu().numpy())

out["PASS"] = (bool(gpus) and out["torch_cuda_available"]
               and out.get("jax_rel_err", 1) < 1e-4 and out.get("torch_rel_err", 1) < 1e-4)
json.dump(out, open("results/phase0/metrics/gpu_check.json", "w"), indent=1)
print(json.dumps(out, indent=1))

import os, json; os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import jax, jax.numpy as jnp, torch
r = {"torch_free_GB_before": torch.cuda.mem_get_info()[0] / 1e9}
try:
    a = jnp.ones((4 * 1024**3 // 4,), jnp.float32).block_until_ready()   # 4 GiB on GPU
    r["jax_4GiB"] = bool(a[-1] == 1); del a
except Exception as e:
    r["jax_4GiB"] = False; r["jax_4GiB_error"] = repr(e)[:300]
t = torch.ones(1000, 1000, device="cuda")
r["torch_op"] = float((t @ t)[0, 0].item()) == 1000.0
r["jax_after_torch"] = float(jnp.ones(10).sum()) == 10.0               # both in one process
r["PASS"] = r["jax_4GiB"] and r["torch_op"] and r["jax_after_torch"]
json.dump(r, open("results/phase0/metrics/forward_checks.json", "w"), indent=1)
print(json.dumps(r, indent=1))

"""Step 1.5 (part b): GPU throughput of the spiking simulator (PREREGISTRATION §4 step 1.5:
100,000 runs of 3-5 s in <= 48 h).

Protocol: batch sizes 256 ... 8192 (stops at the first out-of-memory), PD parameters with the noise
path on (as the Phase 2 bank will use), dt 0.01 ms. Each batch is compiled on one 100 ms chunk, then
timed over 50 chunks = 5 s of simulated time. Throughput = network-seconds simulated per wall second.
Gate T1: best throughput >= 100000 * 5 / (48 * 3600) = 2.894 (5 s runs). The 3 s requirement
(1.736) is reported too.
Outputs: results/phase1/metrics/throughput.json, results/phase1/figures/throughput.{pdf,png}
"""
import pathlib
import sys
import time

import jax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.simulator import network as nw  # noqa: E402
from dbsrl.simulator import structure as ss  # noqa: E402

DEV = "--dev" in sys.argv
pv.verify_locked(0)
pv.git_hash(require_clean=not DEV)   # freeze provenance at start, before any output
BATCHES = [8, 16] if "--quick" in sys.argv else [256, 512, 1024, 2048, 4096, 8192]
CHUNK, N_CHUNKS = 100, 50
NEED_5S, NEED_3S = 100000 * 5 / (48 * 3600), 100000 * 3 / (48 * 3600)
net = nw.Network()
dev = jax.devices()[0]
rows = []
for B in BATCHES:
    try:
        inst = ss.stack_instances(range(B))
        prm = np.stack([nw.params_array(pd=1.0, noise_sd=0.5)] * B)
        st, ij = net.init(inst, prm)
        key = jax.random.PRNGKey(0)
        st, c, _, _ = net.run(st, ij, prm, CHUNK, key, noise=True)          # compile
        jax.block_until_ready(c)
        t0 = time.time()
        for i in range(N_CHUNKS):
            st, c, l, _ = net.run(st, ij, prm, CHUNK, jax.random.fold_in(key, i), noise=True)
        jax.block_until_ready(l)
        wall = time.time() - t0
        thr = B * (CHUNK * N_CHUNKS / 1000) / wall
        mem = (dev.memory_stats() or {}).get("peak_bytes_in_use", 0) / 1e9 if hasattr(dev, "memory_stats") else None
        rows.append({"batch": B, "wall_s_per_5s": wall, "throughput_net_s_per_s": thr,
                     "hours_100k_x_5s": 100000 * 5 / thr / 3600, "hours_100k_x_3s": 100000 * 3 / thr / 3600,
                     "peak_gpu_gb": mem, "finite": bool(np.isfinite(np.asarray(l)).all())})
        print(f"batch {B:5d}: {wall:7.1f} s per 5 s  ->  {thr:7.2f} net-s/s,  100k x 5 s = {rows[-1]['hours_100k_x_5s']:6.1f} h"
              + (f",  peak GPU {mem:.2f} GB" if mem else ""))
        del st, ij
    except Exception as e:  # out of memory: stop growing the batch
        print(f"batch {B}: stopped ({type(e).__name__}: {str(e)[:120]})")
        break

best = max(rows, key=lambda r: r["throughput_net_s_per_s"])
gate = {"best_batch": best["batch"], "best_throughput": best["throughput_net_s_per_s"],
        "needed_5s": NEED_5S, "needed_3s": NEED_3S,
        "PASS": bool(best["throughput_net_s_per_s"] >= NEED_5S and best["finite"])}

fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot([r["batch"] for r in rows], [r["throughput_net_s_per_s"] for r in rows], color="#257de0", lw=2, marker="o", ms=7)
ax.axhline(NEED_5S, color="#f47230", lw=1.2, ls="--", label="Needed: 100,000 × 5 s in 48 h")
ax.set_xscale("log", base=2); ax.set_xlabel("Batch size (networks in parallel)")
ax.set_ylabel("Simulated network-seconds per second"); ax.legend(frameon=False, fontsize=8)
ax.grid(color="#dddddd", lw=0.6); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
FIG = pv.ROOT / "results/phase1/figures"; FIG.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"): fig.savefig(FIG / f"throughput.{ext}", dpi=300)
plt.close(fig)

pv.write_json(pv.ROOT / "results/phase1/metrics/throughput.json",
              {"rows": rows, "gate_T1": gate, "PASS": gate["PASS"], "device": str(dev),
               "provenance": pv.provenance_record("configs/phase1_sim.yaml", seed=0, params={"pd": 1.0, "noise_sd": 0.5},
                                                  require_clean=not DEV)})
print("T1_throughput", "PASS" if gate["PASS"] else "FAIL", f"(best {best['throughput_net_s_per_s']:.2f}, need {NEED_5S:.2f})")

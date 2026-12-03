"""Step 1.1: single-neuron validation of the JAX cells against the reference curves.

Target (PREREGISTRATION §4, made operational in CHANGE_LOG 2026-12-03 before any run):
  per condition, mean absolute relative error of the rate over levels where the reference rate
  >= 5 Hz is <= 10 %, and the rheobase (first level with rate > 0) matches within one level.
Outputs: results/phase1/figures/neuron_fI_curves.{pdf,png}, neuron_traces.{pdf,png},
         results/phase1/metrics/neuron_check.json
"""
import csv
import pathlib
import sys
from collections import defaultdict

import jax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.simulator import neurons as nj  # noqa: E402

DEV = "--dev" in sys.argv
pv.verify_locked(0)
pv.git_hash(require_clean=not DEV)   # freeze provenance at start, before any output
REF = pv.ROOT / "configs/phase1_reference_fI.csv"
if not REF.exists():
    sys.exit("run scripts/p1_1a_reference_fI.py first")

T_MS, WIN_START_MS, DT = 2500, 500, 0.01
LABEL_KIND = {"th": "th", "stn": "stn", "gpe": "gpe", "gpi": "gpi", "str_healthy": "str_d2",
              "str_pd": "str_d2", "ctx_rs": "ctx_rs", "ctx_fsi": "ctx_fsi"}
TITLES = {"th": "Thalamus", "stn": "STN", "gpe": "GPe", "gpi": "GPi", "str_healthy": "Striatum (healthy)",
          "str_pd": "Striatum (PD)", "ctx_rs": "Cortex RS", "ctx_fsi": "Cortex FSI"}
C_REF, C_JAX, INK, GRID = "#257de0", "#f47230", "#222222", "#dddddd"

ref = defaultdict(lambda: {"I": [], "rate": [], "pd": 0.0})
for r in csv.DictReader(open(REF)):
    d = ref[r["condition"]]; d["I"].append(float(r["I_uA_cm2"])); d["rate"].append(float(r["rate_hz"]))
    d["pd"] = float(r["pd"])

cfg = nj.load_config()
results, jax_rates = {}, {}
for label, d in ref.items():
    kind, I = LABEL_KIND[label], np.asarray(d["I"])
    p = nj.cell_params(cfg, kind, pd=d["pd"])
    counts, _ = nj.run_isolated(kind, I, p, n_ms=T_MS, dt=DT)
    rate = np.asarray(counts)[:, WIN_START_MS:].sum(1) / ((T_MS - WIN_START_MS) / 1000)
    rref = np.asarray(d["rate"])
    jax_rates[label] = rate
    m = rref >= 5
    mare = float(np.mean(np.abs(rate[m] - rref[m]) / rref[m])) if m.any() else 0.0
    rheo = lambda r: int(np.argmax(r > 0)) if (r > 0).any() else -1
    ok = mare <= 0.10 and abs(rheo(rate) - rheo(rref)) <= 1
    results[label] = {"mare": mare, "max_abs_diff_hz": float(np.max(np.abs(rate - rref))),
                      "rheobase_ref_uA": float(I[rheo(rref)]) if rheo(rref) >= 0 else None,
                      "rheobase_jax_uA": float(I[rheo(rate)]) if rheo(rate) >= 0 else None,
                      "PASS": bool(ok)}
    print(f"{label:12s} MARE {mare:.4f}  max|diff| {results[label]['max_abs_diff_hz']:.2f} Hz  "
          f"{'PASS' if ok else 'FAIL'}")

# ---------------- figure: f-I curves
figdir = pv.ROOT / "results/phase1/figures"; figdir.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(2, 4, figsize=(12, 5.6), sharex=True)
for ax, (label, d) in zip(axes.flat, ref.items()):
    ax.plot(d["I"], d["rate"], color=C_REF, lw=2, label="Reference (authors' code, float64)")
    ax.plot(d["I"], jax_rates[label], ls="none", marker="o", ms=4, mfc="white", mec=C_JAX, mew=1.5,
            label="JAX simulator (float32)")
    ax.set_title(TITLES[label], fontsize=10, color=INK)
    ax.grid(color=GRID, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
for ax in axes[1]: ax.set_xlabel("Injected current (µA/cm²)")
for ax in axes[:, 0]: ax.set_ylabel("Firing rate (spikes/s)")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=9)
fig.suptitle("Single-neuron frequency–current curves", fontsize=11, color=INK)
fig.tight_layout(rect=(0, 0.06, 1, 0.96))
for ext in ("pdf", "png"):
    fig.savefig(figdir / f"neuron_fI_curves.{ext}", dpi=300)
plt.close(fig)

# ---------------- figure: example voltage traces (500 ms, three current levels)
TRACE_I = {"default": [0.0, 5.0, 10.0], "ctx_rs": [5.0, 10.0, 15.0], "ctx_fsi": [5.0, 10.0, 15.0]}
fig, axes = plt.subplots(len(ref), 3, figsize=(11, 1.25 * len(ref)), sharex=True, sharey=True)
for row, (label, d) in enumerate(ref.items()):
    kind = LABEL_KIND[label]; lv = TRACE_I.get(kind, TRACE_I["default"])
    _, tr = nj.run_isolated(kind, np.asarray(lv), nj.cell_params(cfg, kind, pd=d["pd"]),
                            n_ms=500, dt=DT, rec_every=10)
    tr = np.asarray(tr); t = np.arange(tr.shape[0]) * 0.1
    for col, I in enumerate(lv):
        ax = axes[row, col]
        ax.plot(t, tr[:, col], color=C_REF, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False); ax.set_ylim(-100, 60)
        if row == 0: ax.set_title(["Low current", "Medium current", "High current"][col], fontsize=8, color=INK)
        if col == 0: ax.set_ylabel(TITLES[label], fontsize=7, rotation=0, ha="right", va="center")
        ax.text(0.99, 0.97, f"{I:g} µA/cm²", transform=ax.transAxes, ha="right", va="top", fontsize=6,
                color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=1))
for ax in axes[-1]: ax.set_xlabel("Time (ms)")
fig.suptitle("Isolated-cell voltage traces (mV), JAX simulator", fontsize=10, color=INK)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(figdir / f"neuron_traces.{ext}", dpi=300)
plt.close(fig)

# ---------------- metrics
summary = {
    "target": "MARE <= 0.10 over levels with reference >= 5 Hz, rheobase within one level",
    "conditions": results,
    "PASS": all(r["PASS"] for r in results.values()),
    "device": str(jax.devices()[0]),
    "provenance": pv.provenance_record("configs/phase1_sim.yaml", seed=0,
                                       params={"T_ms": T_MS, "window_start_ms": WIN_START_MS, "dt": DT},
                                       extra={"reference_csv_sha256": pv.sha256(REF)},
                                       require_clean=not DEV),
}
pv.write_json(pv.ROOT / "results/phase1/metrics/neuron_check.json", summary)
print("OVERALL", "PASS" if summary["PASS"] else "FAIL")

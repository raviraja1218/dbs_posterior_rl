"""Step 1.4: numerical checks. (a) halving the time step (JAX, GPU); (b) independent Brian2 network (CPU).

Gates (PREREGISTRATION §4 step 1.4: < 5% change when dt is halved; JAX vs Brian2 within 5% on rates and
peak frequency), with the definitions written in CHANGE_LOG (step 1.4) before this run:
  A1 dt 0.01 -> 0.005 ms, seeds 600-619, 20 s (1 s burn), healthy and PD: every population's mean rate
     changes by < 5%; populations below 5 spikes/s must agree within 0.5 spikes/s
  A2 same runs: change of the mean 7-35 Hz power of the LFP proxy < 5% in magnitude, both states
  B1 Brian2 vs JAX, PD, seeds 700-704, 6 s (1 s burn), dt 0.01: mean rates within 5%
     (below 5 spikes/s: within 0.5 spikes/s)
  B2 same runs: GPi population-spike peak frequency (FOOOF centre in 7-35 Hz of the mean spectrum) within 5%
Outputs: results/phase1/figures/{dt_convergence,brian2_comparison}.{pdf,png},
         results/phase1/tables/numerics.csv, results/phase1/metrics/numerics_check.json
"""
import csv
import json
import pathlib
import subprocess
import sys
import time

import jax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.evaluation import quicklook as q  # noqa: E402
from dbsrl.simulator import network as nw  # noqa: E402
from dbsrl.simulator import structure as ss  # noqa: E402

DEV = "--dev" in sys.argv
pv.verify_locked(0)
pv.git_hash(require_clean=not DEV)   # freeze provenance at start, before any output
POPS = nw.POPS
NAMES = dict(th="TH", stn="STN", gpe="GPe", gpi="GPi", d2="Str D2", d1="Str D1", rs="Ctx RS", fsi="Ctx FSI")
C1, C2, INK, GRID = "#257de0", "#f47230", "#222222", "#dddddd"
FIG = pv.ROOT / "results/phase1/figures"; TAB = pv.ROOT / "results/phase1/tables"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)


def rate_ok(a, b):
    """a = reference value, b = compared value."""
    return abs(b - a) <= 0.5 if a < 5 else abs(b - a) / a < 0.05


def fooof_peak(f, P):
    from fooof import FOOOF
    fm = FOOOF(peak_width_limits=(1, 8), max_n_peaks=4, min_peak_height=0.2, aperiodic_mode="fixed", verbose=False)
    fm.fit(f, P, (2, 100))
    pk = fm.peak_params_
    pk = pk[(pk[:, 0] >= 7) & (pk[:, 0] <= 35)] if pk.size else pk
    return float(pk[np.argmax(pk[:, 1]), 0]) if len(pk) else float("nan")


rows = []
# ------------------------------------------------------------------ (a) time step
SEEDS_A, T_A, BURN = list(range(600, 620)), 20000, 1000
inst_a = ss.stack_instances(SEEDS_A)
A = {}
for dt in (0.01, 0.005):
    net = nw.Network(dt=dt)
    for state, pd in (("healthy", 0.0), ("pd", 1.0)):
        prm = np.stack([nw.params_array(pd=pd)] * len(SEEDS_A))
        st, ij = net.init(inst_a, prm)
        t0 = time.time()
        _, c, l, _ = net.run(st, ij, prm, T_A, jax.random.PRNGKey(0))
        c, l = np.asarray(c)[:, BURN:], np.asarray(l)[:, BURN:]
        f, P = q.welch_psd(l)
        A[(dt, state)] = dict(rates=c.sum(1) / 10 / ((T_A - BURN) / 1000), bp=q.band_power(f, P, (7, 35)), f=f, P=P)
        print(f"dt={dt} {state:8s} {time.time() - t0:6.1f} s")

rng = np.random.default_rng(0)
gA1, gA2 = {}, {}
for state in ("healthy", "pd"):
    a, b = A[(0.01, state)], A[(0.005, state)]
    ma, mb = a["rates"].mean(0), b["rates"].mean(0)
    for i, p in enumerate(POPS):
        gA1[f"{state}/{p}"] = {"dt_0.01": round(float(ma[i]), 3), "dt_0.005": round(float(mb[i]), 3),
                               "PASS": bool(rate_ok(ma[i], mb[i]))}
        rows.append(["dt_halving", state, p, "rate_hz", ma[i], mb[i], 100 * (mb[i] - ma[i]) / max(ma[i], 1e-9)])
    ch = 100 * (b["bp"].mean() / a["bp"].mean() - 1)
    boot = [100 * (b["bp"][ix].mean() / a["bp"][ix].mean() - 1)
            for ix in (rng.integers(0, len(SEEDS_A), len(SEEDS_A)) for _ in range(2000))]
    gA2[state] = {"change_pct": float(ch), "ci95": np.percentile(boot, [2.5, 97.5]).round(2).tolist(),
                  "PASS": bool(abs(ch) < 5)}
    rows.append(["dt_halving", state, "lfp", "power_7_35", a["bp"].mean(), b["bp"].mean(), ch])

# ------------------------------------------------------------------ (b) Brian2
SEEDS_B, T_B = [700, 701, 702, 703, 704], 6000
t0 = time.time()
DATA = pv.ROOT / "data/p1_validation_runs"; DATA.mkdir(parents=True, exist_ok=True)
worker = pv.ROOT / "scripts/p1_4b_brian2_worker.py"
cb, b2_target = [], None
for s in SEEDS_B:                       # one process per network (Brian2 slows down otherwise)
    f_out = DATA / f"p1_4_brian2_seed{s}.npz"
    subprocess.run([sys.executable, "-W", "ignore", str(worker), str(s), str(T_B), str(f_out)], check=True)
    d = np.load(f_out)
    cb.append(d["counts"]); b2_target = str(d["target"])
cb = np.stack(cb)
b2_wall = time.time() - t0
pv.write_json(DATA / "p1_4_brian2.json", pv.provenance_record(
    "configs/phase1_sim.yaml", seed=SEEDS_B[0], params={"pd": 1.0},
    extra={"seeds": SEEDS_B, "T_ms": T_B, "brian2_target": b2_target}, require_clean=not DEV))
print(f"Brian2 ({b2_target}) {len(SEEDS_B)} x {T_B / 1000:.0f} s in {b2_wall:.0f} s")
net = nw.Network(dt=0.01)
prm = np.stack([nw.params_array(pd=1.0)] * len(SEEDS_B))
st, ij = net.init(ss.stack_instances(SEEDS_B), prm)
_, cj, _, _ = net.run(st, ij, prm, T_B, jax.random.PRNGKey(0))
cj = np.asarray(cj)


def summarise(c):
    c = c[:, BURN:]
    rates = (c.sum(1) / 10 / ((T_B - BURN) / 1000)).mean(0)
    f, P = q.welch_psd(c[:, :, POPS.index("gpi")].astype(float) * 1000.0)
    return rates, fooof_peak(f, P.mean(0)), f, P.mean(0)


rj, pkj, fj, Pj = summarise(cj)
rb, pkb, fb, Pb = summarise(cb)
gB1 = {p: {"jax": round(float(rj[i]), 3), "brian2": round(float(rb[i]), 3), "PASS": bool(rate_ok(rj[i], rb[i]))}
       for i, p in enumerate(POPS)}
gB2 = {"jax_hz": pkj, "brian2_hz": pkb, "diff_pct": 100 * (pkb - pkj) / pkj, "PASS": bool(abs(pkb - pkj) / pkj < 0.05)}
for i, p in enumerate(POPS):
    rows.append(["brian2", "pd", p, "rate_hz", rj[i], rb[i], 100 * (rb[i] - rj[i]) / max(rj[i], 1e-9)])
rows.append(["brian2", "pd", "gpi", "peak_hz", pkj, pkb, gB2["diff_pct"]])

# ------------------------------------------------------------------ figures
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1.6, 1, 1]})
x = np.arange(len(POPS)); w = 0.2
for j, state in enumerate(("healthy", "pd")):
    for k, (dt, col) in enumerate(((0.01, C1), (0.005, C2))):
        axes[0].bar(x + (2 * j + k - 1.5) * w, A[(dt, state)]["rates"].mean(0), w * 0.9, color=col,
                    alpha=1.0 if state == "pd" else 0.45,
                    label=f"{'PD' if state == 'pd' else 'Healthy'}, dt = {dt} ms")
axes[0].set_xticks(x, [NAMES[p] for p in POPS], fontsize=8); axes[0].set_ylabel("Firing rate (spikes/s)")
axes[0].legend(frameon=False, fontsize=7, ncol=2)
for ax, state in zip(axes[1:], ("healthy", "pd")):
    for dt, col in ((0.01, C1), (0.005, C2)):
        d = A[(dt, state)]; m = (d["f"] >= 1) & (d["f"] <= 100)
        ax.semilogy(d["f"][m], d["P"].mean(0)[m], color=col, lw=1.6, label=f"dt = {dt} ms")
    ax.set_title(f"LFP proxy, {'PD' if state == 'pd' else 'healthy'}", fontsize=10, color=INK)
    ax.set_xlabel("Frequency (Hz)"); ax.legend(frameon=False, fontsize=8)
for ax in axes:
    ax.grid(color=GRID, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
for ext in ("pdf", "png"): fig.savefig(FIG / f"dt_convergence.{ext}", dpi=300)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].bar(x - 0.2, rj, 0.38, color=C1, label="JAX (GPU, float32)")
axes[0].bar(x + 0.2, rb, 0.38, color=C2, label=f"Brian2 (CPU, {b2_target})")
axes[0].set_xticks(x, [NAMES[p] for p in POPS], fontsize=8); axes[0].set_ylabel("Firing rate (spikes/s)")
axes[0].set_title("PD state, mean of 5 networks", fontsize=10, color=INK); axes[0].legend(frameon=False, fontsize=8)
m = (fj >= 1) & (fj <= 100)
axes[1].semilogy(fj[m], Pj[m], color=C1, lw=1.6, label=f"JAX (peak {pkj:.1f} Hz)")
axes[1].semilogy(fb[m], Pb[m], color=C2, lw=1.6, label=f"Brian2 (peak {pkb:.1f} Hz)")
axes[1].set_title("GPi population-spike spectrum", fontsize=10, color=INK); axes[1].set_xlabel("Frequency (Hz)")
axes[1].legend(frameon=False, fontsize=8)
for ax in axes:
    ax.grid(color=GRID, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
for ext in ("pdf", "png"): fig.savefig(FIG / f"brian2_comparison.{ext}", dpi=300)
plt.close(fig)

with open(TAB / "numerics.csv", "w", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(["check", "state", "item", "quantity", "reference", "compared", "change_pct"])
    wr.writerows([[r[0], r[1], r[2], r[3], f"{r[4]:.4f}", f"{r[5]:.4f}", f"{r[6]:.2f}"] for r in rows])

gates = {"A1_dt_rates": {"detail": gA1, "PASS": all(v["PASS"] for v in gA1.values())},
         "A2_dt_beta_power": {**gA2, "PASS": all(v["PASS"] for v in gA2.values())},
         "B1_brian2_rates": {"detail": gB1, "PASS": all(v["PASS"] for v in gB1.values())},
         "B2_brian2_peak_freq": gB2}
summary = {"gates": gates, "PASS": all(g["PASS"] for g in gates.values()),
           "production_dt_ms": 0.01, "brian2_target": b2_target, "brian2_wall_s": b2_wall,
           "provenance": pv.provenance_record("configs/phase1_sim.yaml", seed=SEEDS_A[0], params={},
                                              extra={"seeds_dt": SEEDS_A, "seeds_brian2": SEEDS_B,
                                                     "device": str(jax.devices()[0])}, require_clean=not DEV)}
pv.write_json(pv.ROOT / "results/phase1/metrics/numerics_check.json", summary)
for k, g in gates.items():
    print(f"{k:22s} {'PASS' if g['PASS'] else 'FAIL'}")
print("OVERALL", "PASS" if summary["PASS"] else "FAIL")

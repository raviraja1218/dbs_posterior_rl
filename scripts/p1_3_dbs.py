"""Step 1.3: DBS frequency effect and the device recording model (PD state, seeds 300-304, 10 s, 1 s burn).

Gates (PREREGISTRATION §4 step 1.3 with CHANGE_LOG D2, D4, 1.3-E1/E2 and the 1.3 definitions):
  G1 130 Hz DBS: mean over seeds of the per-seed change in 7-35 Hz power of the clean LFP proxy <= -50 %
  G2  20 Hz DBS: the same change > -20 %
  G3 device recordings (no DBS): FOOOF (2-100 Hz, as step 1.2) gives aperiodic exponent > 0 and a peak
     centred in 7-35 Hz in >= 4/5 seeds
Descriptive: GPi population-spike 7-35 Hz change (the source's measure), full frequency sweep,
band-power-only stream.
Outputs: data/p1_validation_runs/p1_3_dbs.npz, results/phase1/figures/{dbs_effect,recording_examples}.{pdf,png},
         results/phase1/metrics/dbs_check.json
"""
import json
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
from dbsrl.evaluation import quicklook as q  # noqa: E402
from dbsrl.simulator import network as nw  # noqa: E402
from dbsrl.simulator import neurons as nj  # noqa: E402
from dbsrl.simulator import recording as rec  # noqa: E402
from dbsrl.simulator import structure as ss  # noqa: E402

DEV = "--dev" in sys.argv
pv.verify_locked(0)
pv.git_hash(require_clean=not DEV)   # freeze provenance at start, before any output
SEEDS = [300, 301, 302, 303, 304]
FREQS = [0, 20, 40, 60, 80, 100, 130, 160, 180]
T_MS, BURN = 10000, 1000
cfg = nj.load_config(); DEVCFG = cfg["device"]; AMP = float(cfg["dbs"]["amplitude_uA_cm2"])
C1, C2, INK, GRID = "#257de0", "#f47230", "#222222", "#dddddd"
FIG = pv.ROOT / "results/phase1/figures"; FIG.mkdir(parents=True, exist_ok=True)

# one batch: every (frequency, seed) pair
pairs = [(f, s) for f in FREQS for s in SEEDS]
inst = ss.stack_instances([s for _, s in pairs])
prm = np.stack([nw.params_array(pd=1.0)] * len(pairs))
freq = np.array([f for f, _ in pairs], float)
net = nw.Network()
st, ij = net.init(inst, prm)
t0 = time.time()
_, counts, lfp, _ = net.run(st, ij, prm, T_MS, jax.random.PRNGKey(0), dbs_amp=AMP, dbs_freq=freq)
counts, lfp = np.asarray(counts)[:, BURN:], np.asarray(lfp)[:, BURN:]
wall = time.time() - t0
print(f"simulated {len(pairs)} runs x {T_MS / 1000:.0f} s in {wall:.1f} s")

f, P = q.welch_psd(lfp)
bp = q.band_power(f, P, (7, 35)).reshape(len(FREQS), len(SEEDS))
fg, Pg = q.welch_psd(counts[:, :, nw.POPS.index("gpi")].astype(float) * 1000.0)
bpg = q.band_power(fg, Pg, (7, 35)).reshape(len(FREQS), len(SEEDS))
chg = 100 * (bp / bp[0] - 1)                    # per seed, vs no DBS
chg_g = 100 * (bpg / bpg[0] - 1)
i130, i20 = FREQS.index(130), FREQS.index(20)

# device recordings for no DBS and 130 Hz
rng = np.random.default_rng(13)
dev_rec = {fr: [rec.device_recording(lfp[FREQS.index(fr) * len(SEEDS) + k], DEVCFG, rng, dbs_freq=fr)
                for k in range(len(SEEDS))] for fr in (0, 130)}
g3_rows = []
for y in dev_rec[0]:
    fd, Pd = q.welch_psd(y)
    from fooof import FOOOF
    fm = FOOOF(peak_width_limits=(1, 8), max_n_peaks=4, min_peak_height=0.2, aperiodic_mode="fixed", verbose=False)
    fm.fit(fd, Pd, (2, 100))
    pk = fm.peak_params_
    has = bool(pk.size and np.any((pk[:, 0] >= 7) & (pk[:, 0] <= 35)))
    g3_rows.append({"exponent": float(fm.aperiodic_params_[1]), "peak_7_35": has, "r2": float(fm.r_squared_)})
n_ok = sum(r["exponent"] > 0 and r["peak_7_35"] for r in g3_rows)

gates = {
    "G1_130Hz_reduction": {"mean_change_pct": float(chg[i130].mean()), "per_seed": chg[i130].round(1).tolist(),
                           "PASS": bool(chg[i130].mean() <= -50)},
    "G2_20Hz_no_reduction": {"mean_change_pct": float(chg[i20].mean()), "per_seed": chg[i20].round(1).tolist(),
                             "PASS": bool(chg[i20].mean() > -20)},
    "G3_device_1f_and_peak": {"seeds_ok": int(n_ok), "detail": g3_rows, "PASS": bool(n_ok >= 4)},
}
descriptive = {"sweep_hz": FREQS, "lfp_change_mean_pct": chg.mean(1).round(1).tolist(),
               "gpi_spike_change_mean_pct (source measure)": chg_g.mean(1).round(1).tolist(), "wall_s": wall}

# ---------------- figure: DBS frequency effect
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for vals, col, lab, mk in ((chg, C1, "STN LFP proxy", "o"), (chg_g, C2, "GPi population spikes", "s")):
    ax.plot(FREQS, vals.mean(1), color=col, lw=2, marker=mk, ms=6, label=lab)
    for j, fr in enumerate(FREQS):
        ax.plot([fr] * len(SEEDS), vals[j], ls="none", marker=mk, ms=3, color=col, alpha=0.35)
ax.axhline(0, color="#888888", lw=0.8)
ax.set_xlabel("DBS frequency (Hz)"); ax.set_ylabel("Change in 7–35 Hz power vs no DBS (%)")
ax.grid(color=GRID, lw=0.6); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
for ext in ("pdf", "png"): fig.savefig(FIG / f"dbs_effect.{ext}", dpi=300)
plt.close(fig)

# ---------------- figure: example recordings
seg = slice(2000, 4000); t = np.arange(2000) / 1000
fig, axes = plt.subplots(2, 2, figsize=(11, 6))
ax = axes[0, 0]
ax.plot(t, lfp[0, seg] - lfp[0].mean(), color=C1, lw=1, label="Clean LFP proxy")
ax.plot(t, dev_rec[0][0][seg], color=C2, lw=0.6, alpha=0.8, label="Device recording")
ax.set_title("No DBS (PD)", fontsize=10, color=INK); ax.legend(frameon=False, fontsize=8)
ax = axes[0, 1]
k = i130 * len(SEEDS)
ax.plot(t, lfp[k, seg] - lfp[k].mean(), color=C1, lw=1, label="Clean LFP proxy")
ax.plot(t, dev_rec[130][0][seg], color=C2, lw=0.6, alpha=0.8, label="Device recording (with artifact)")
ax.set_title("130 Hz DBS (PD)", fontsize=10, color=INK); ax.legend(frameon=False, fontsize=8)
for a in axes[0]: a.set_xlabel("Time (s)"); a.set_ylabel("Proxy units")
ax = axes[1, 0]
for fr, col, lab in ((0, C1, "No DBS"), (130, C2, "130 Hz DBS")):
    fd, Pd = q.welch_psd(np.stack(dev_rec[fr]))
    m = (fd >= 1) & (fd <= 200)
    ax.semilogy(fd[m], Pd.mean(0)[m], color=col, lw=1.6, label=lab)
ax.axvspan(13, 30, color="#999999", alpha=0.1, lw=0)
ax.set_title("Device-recording spectra", fontsize=10, color=INK); ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Power"); ax.legend(frameon=False, fontsize=8)
ax = axes[1, 1]
for fr, col, lab in ((0, C1, "No DBS"), (130, C2, "130 Hz DBS")):
    tt, pw = rec.band_power_stream(dev_rec[fr][0], DEVCFG)
    ax.plot(tt, pw, color=col, lw=1.4, label=lab)
ax.set_title("Band-power-only stream (13–30 Hz, 2 Hz)", fontsize=10, color=INK)
ax.set_xlabel("Time (s)"); ax.set_ylabel("Beta power"); ax.legend(frameon=False, fontsize=8)
for a in axes.flat:
    a.grid(color=GRID, lw=0.6); a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
for ext in ("pdf", "png"): fig.savefig(FIG / f"recording_examples.{ext}", dpi=300)
plt.close(fig)

# ---------------- save
meta = pv.provenance_record("configs/phase1_sim.yaml", seed=SEEDS[0], params={"pd": 1.0, "dbs_amp": AMP},
                            extra={"seeds": SEEDS, "freqs": FREQS, "T_ms": T_MS, "device": str(jax.devices()[0])},
                            require_clean=not DEV)
out = pv.ROOT / "data/p1_validation_runs/p1_3_dbs.npz"; out.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out, lfp=lfp, gpi_counts=counts[:, :, nw.POPS.index("gpi")], freqs=freq,
                    seeds=np.array([s for _, s in pairs]), meta=json.dumps(meta))
pv.write_json(out.with_suffix(".json"), meta)
summary = {"gates": gates, "descriptive": descriptive, "PASS": all(g["PASS"] for g in gates.values()),
           "provenance": meta}
pv.write_json(pv.ROOT / "results/phase1/metrics/dbs_check.json", summary)
print("LFP 7-35 change by frequency:", dict(zip(FREQS, chg.mean(1).round(1))))
print("GPi spikes 7-35 change:      ", dict(zip(FREQS, chg_g.mean(1).round(1))))
for k_, g in gates.items():
    print(f"{k_:24s} {'PASS' if g['PASS'] else 'FAIL'}")
print("OVERALL", "PASS" if summary["PASS"] else "FAIL")

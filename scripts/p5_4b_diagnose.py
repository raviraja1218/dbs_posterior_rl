"""Step 5.4 FAIL: re-judgment under the PREREGISTRATION row, and diagnosis (plan order: thresholds, beta normalization,
amplitude mapping, grid range). Nothing here changes a controller, the reward or a threshold.

Part A (no new simulation): the 5.4 script judged "comparable" by its own rule (>= 0.8 x continuous). The
PREREGISTRATION row 5.4 printed by the run says: "Continuous DBS suppresses beta; threshold aDBS uses less energy with
beta reduction within 10 points of continuous DBS [D]". The saved 5.4 results are re-judged under that row:
  C1 continuous median beta reduction > 0 (with the paired Wilcoxon as recorded)
  C2 for each threshold aDBS (single, dual): median energy < continuous AND median reduction >= continuous - 10 points.
Also from the saved traces: duty cycle (fraction of steps with a > 0) and the across-patient relation between beta
reduction and energy for each controller.
Part B (diagnostic simulation; 50 dev patients x 3 episodes x 3 protocols, 30 s; networks 9,950,000 + 3*patient + ep,
episode seed 9,960,000; one batch of 512 in a subprocess):
  protocols   none; switching (A = 0.15 for 2 s, off for 2 s, repeated); continuous A = 0.15.
  clean beta  the same causal 13-30 Hz power computed on the CLEAN LFP proxy (before the device layer), normalized by
              the clean calibration baseline -> clean reduction vs device reduction.
  noise floor beta power of the device layer alone (zero LFP, same per-environment noise generators) / the patient's
              device baseline: the part of measured beta that no stimulation can remove.
  dynamics    event-related average of Pb around switch-off and switch-on (switching protocol): steps to cover 63 % of
              the change.
Interpretation rules, fixed before Part B runs:
  M1 memoryless suppression: after switch-off, Pb recovers 63 % of the way to its off level within <= 2 steps (200 ms).
  M2 floor-limited measurement: device-only beta >= 0.3 of the device baseline (median over patients).
  If M1 holds, threshold aDBS cannot save energy without losing suppression in proportion (no carry-over to exploit):
  the 5.4 FAIL reflects a property of the locked simulator, reported as a model finding; locked phases are not changed
  (Execution Plan, Phase 4 rule on model-mismatch findings). If M1 does not hold, the controllers are inspected further.
Outputs: results/phase5/metrics/baseline_sanity_prereg.json, results/phase5/metrics/baseline_diagnosis.json,
         results/phase5/figures/dbs_switching.{pdf,png}
"""
import json
import os
import pathlib
import subprocess
import sys
import traceback

import numpy as np
import yaml
from scipy.stats import wilcoxon

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

DEV = "--dev" in sys.argv
PART = "--part" in sys.argv
R = pv.ROOT
N_PAT, N_EP, T, MAXB = (2, 1, 16, 8) if DEV else (50, 3, 300, 512)
KW = dict(burn_s=0.1, calib_s=0.4) if DEV else {}
PER = 4 if DEV else 20                                         # 2 s on / 2 s off in steps
OUT = pathlib.Path("/tmp/p5_4b_dev") if DEV else R / "data/p5_diagnosis"; OUT.mkdir(parents=True, exist_ok=True)
SAN = pathlib.Path("/tmp/p5_4_dev") if DEV else R / "data/p5_sanity"


def part_b():
    from dbsrl.control.device_stream import DeviceStream
    from dbsrl.control.env_core import BatchedDBSEnv
    from dbsrl.control.env_spiking import SpikingBackend
    from dbsrl.control.observation import BetaFilter

    class Capture(SpikingBackend):
        def init(self, params):
            self.bf = BetaFilter(len(params)); self.clean = []
            return super().init(params)

        def run(self, state, params, amp_uA, key, n_ms):
            st, lfp, ok = super().run(state, params, amp_uA, key, n_ms)
            self.clean.append(self.bf.power(np.nan_to_num(lfp)))
            return st, lfp, ok

    dev = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
    D = np.load(R / "data/p2_cohort/dev/cohort_dev.npz"); th = D["theta_off"][:N_PAT].astype(np.float32)
    J = [(q, p, e) for q in range(3) for p in range(N_PAT) for e in range(N_EP)]; n = len(J)
    J = J + [J[i % n] for i in range(MAXB - n)]; B = len(J)
    be = Capture(); be.set_network_seeds([9_950_000 + 3 * p + e for _, p, e in J])
    env = BatchedDBSEnv(be, th[[p for _, p, _ in J]], dev, 12.0, episode_steps=T, lam=0.5, mu=0.1, **KW)
    env.reset(9_960_000)
    q = np.array([j[0] for j in J]); PBt = np.zeros((B, T)); At = np.zeros((B, T))
    for k in range(T):
        sw = 0.15 if (k // PER) % 2 == 0 else 0.0
        a = np.where(q == 0, 0.0, np.where(q == 1, sw, 0.15))
        _, _, _, _, inf = env.step(a); PBt[:, k] = inf["pb"]; At[:, k] = a
    clean = np.stack(be.clean, 1)                                   # (B, burn + cal + T)
    cal = clean[:, env.n_burn:env.n_burn + env.n_cal]; ep = clean[:, env.n_burn + env.n_cal:]
    clean_pb = ep / cal.mean(1, keepdims=True)
    # device layer alone: same generators as the environment, zero LFP
    ds = DeviceStream(dev, 12.0)
    ds.reset(B, (env.n_cal + T) * env.n, [np.random.default_rng(np.random.SeedSequence([9_960_000, i])) for i in range(B)])
    bf = BetaFilter(B); P = [bf.power(ds.add(np.zeros((B, env.n)), np.zeros(B), env.period_ms)) for _ in range(env.n_cal + T)]
    floor = np.mean(P, 0) / env.baseline
    np.savez(OUT / "diag.npz", jobs=np.array(J[:n]), pb=PBt[:n], a=At[:n], clean_pb=clean_pb[:n], floor=floor[:n])


if PART:
    try:
        part_b()
    except Exception:                                            # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)

for ph in (0, 1, 2, 3, 4):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
ROW = "| 5.4 | Continuous DBS suppresses beta; threshold aDBS uses less energy with beta reduction within 10 points of continuous DBS [D] |"
print("PREREGISTRATION row 5.4:", ROW)

# ---------------- Part A: re-judgment and duty cycles from the saved 5.4 runs
NAMES = ["none", "continuous", "single", "dual", "pi"]; NP5, NE5 = (2, 2) if DEV else (50, 5)
files = sorted(SAN.glob("batch_*.npz"))
T5 = np.load(files[0])["pb"].shape[1]
PB = np.zeros((5, NP5, NE5, T5)); A = np.zeros_like(PB)
for f in files:
    z = np.load(f)
    for i, (c, p, e) in enumerate(z["jobs"]):
        PB[c, p, e], A[c, p, e] = z["pb"][i], z["a"][i]
mpb = PB.mean((2, 3)); en = (A ** 2).mean((2, 3)); red = 1 - mpb / mpb[0][None]
duty = (A > 0).mean((2, 3))
ci = 1; rc = float(np.median(red[ci])); ec = float(np.median(en[ci]))
p1 = float(wilcoxon(mpb[ci], mpb[0], alternative="less").pvalue) if NP5 > 5 else float("nan")
C1 = rc > 0
C2 = {}
for nm in ("single", "dual"):
    c = NAMES.index(nm); r_ = float(np.median(red[c])); e_ = float(np.median(en[c]))
    C2[nm] = {"median_energy": e_, "less_energy": e_ < ec, "median_reduction": r_,
              "points_below_continuous": (rc - r_) * 100, "within_10_points": (rc - r_) * 100 <= 10}
    C2[nm]["PASS"] = C2[nm]["less_energy"] and C2[nm]["within_10_points"]
PASS_PREREG = C1 and all(v["PASS"] for v in C2.values())
print(f"Part A, PREREGISTRATION criteria: C1 continuous median reduction {rc * 100:.1f}% (p {p1:.2g}) -> {'PASS' if C1 else 'FAIL'}")
for nm, v in C2.items():
    print(f"  C2 {nm}: median energy {v['median_energy']:.4f} vs continuous {ec:.4f} (less: {v['less_energy']}); reduction "
          f"{v['median_reduction'] * 100:.1f}%, {v['points_below_continuous']:.1f} points below continuous (<= 10: "
          f"{v['within_10_points']}) -> {'PASS' if v['PASS'] else 'FAIL'}")
print(f"  STEP 5.4 under the PREREGISTRATION row: {'PASS' if PASS_PREREG else 'FAIL'}")
print("  duty cycle (median fraction of time stimulating): " + ", ".join(f"{nm} {np.median(duty[c]):.2f}" for c, nm in enumerate(NAMES)))
pv.write_json(R / "results/phase5/metrics/baseline_sanity_prereg.json", {
    "prereg_row": ROW, "C1": {"median_reduction_continuous": rc, "p": p1, "PASS": C1}, "C2": C2, "PASS": PASS_PREREG,
    "duty_cycle_median": {nm: float(np.median(duty[c])) for c, nm in enumerate(NAMES)},
    "note": "5.4 script used its own 'comparable' rule (>= 0.8 x continuous); re-judged here under the PREREGISTRATION row",
    "provenance": pv.provenance_record("configs/phase5_baselines.yaml", seed=0, params={}, extra={"step": "5.4 re-judgment"},
                                       require_clean=not DEV)})

# ---------------- Part B: diagnostic simulation
if not (OUT / "diag.npz").exists():
    cmd = [sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", __file__, "--part"] + (["--dev"] if DEV else [])
    for att in (1, 2, 3):
        if subprocess.run(cmd, env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}).returncode == 0:
            break
        print(f"  diagnostic run attempt {att} failed", flush=True)
z = np.load(OUT / "diag.npz"); J = z["jobs"]; q = J[:, 0]
pb, cpb, fl, a = z["pb"], z["clean_pb"], z["floor"], z["a"]
pat = lambda x, m: np.array([x[(q == m) & (J[:, 1] == p)].mean() for p in range(N_PAT)])
red_dev = 1 - pat(pb.mean(1), 2) / pat(pb.mean(1), 0); red_cln = 1 - pat(cpb.mean(1), 2) / pat(cpb.mean(1), 0)
floor_med = float(np.median(pat(fl, 0)))
sw = pb[q == 1]; off_idx = [i for i in range(PER, sw.shape[1] - PER, 2 * PER)]
on_idx = [i for i in range(2 * PER, sw.shape[1] - PER, 2 * PER)]
win = lambda idx: np.mean([sw[:, i - 3:i + PER].mean(0) for i in idx if i - 3 >= 0], 0)      # around transitions
e_off, e_on = win(off_idx), win(on_idx)


def t63(x):                                                      # steps after the transition (index 3) to 63 % of change
    pre, post = x[:3].mean(), x[-max(PER // 2, 1):].mean()
    tgt = pre + 0.63 * (post - pre); seg = x[3:]
    hit = np.where((seg >= tgt) if post > pre else (seg <= tgt))[0]
    return int(hit[0] + 1) if hit.size else None


t_off, t_on = t63(e_off), t63(e_on)
M1 = t_off is not None and t_off <= 2
M2 = floor_med >= 0.3
pv.write_json(R / "results/phase5/metrics/baseline_diagnosis.json", {
    "continuous_reduction_device_median": float(np.median(red_dev)), "continuous_reduction_clean_median": float(np.median(red_cln)),
    "device_noise_floor_fraction_median": floor_med, "steps_to_63pct_after_switch_off": t_off,
    "steps_to_63pct_after_switch_on": t_on, "event_avg_switch_off": e_off.tolist(), "event_avg_switch_on": e_on.tolist(),
    "M1_memoryless": bool(M1), "M2_floor_limited": bool(M2),
    "provenance": pv.provenance_record("configs/phase1_sim.yaml", seed=9_950_000, params={}, extra={"step": "5.4 diagnosis"},
                                       require_clean=not DEV)})
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
tt = (np.arange(len(e_off)) - 3 + 1) * 100
for a_, e_, ttl in ((ax[0], e_off, "Stimulation switched off at 0 ms"), (ax[1], e_on, "Stimulation switched on at 0 ms")):
    a_.plot(tt, e_, "o-", color="#2171b5", ms=2.5, lw=1.1); a_.axvline(0, color="#999999", lw=0.8, ls="--")
    a_.axhline(floor_med, color="#c0392b", lw=0.8, ls=":", label="Device noise floor (median)")
    a_.set_title(ttl); a_.set_xlabel("Time from switch (ms)")
ax[0].set_ylabel("Normalized beta (mean, dev patients)"); ax[0].legend(loc="upper left")
for ext in ("pdf", "png"):
    fig.savefig(R / f"results/phase5/figures/dbs_switching.{ext}")
print(f"Part B: continuous 15 % beta reduction, device {np.median(red_dev) * 100:.1f}% vs clean LFP {np.median(red_cln) * 100:.1f}% (medians)")
print(f"  device noise floor: {floor_med:.2f} of the device baseline (M2 floor-limited: {M2})")
print(f"  switch-off: Pb covers 63 % of its recovery in {t_off} steps; switch-on: suppression reaches 63 % in {t_on} steps (M1 memoryless: {M1})")
print("DIAGNOSIS DONE")

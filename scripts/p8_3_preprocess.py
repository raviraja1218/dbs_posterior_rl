"""Steps 8.2 (verify) and 8.3 (preprocess resting STN-LFP; features with the locked Phase 3 pipeline).
Definitions: CHANGE_LOG 2026-12-20 (written before the run).
Outputs: results/phase8/tables/{real_features,exclusions}.csv, results/phase8/metrics/{inventory_check,preprocess}.json,
results/phase8/figures/real_vs_sim_spectra.{pdf,png}; arrays in data/p8_features/real_features.npz."""
import csv
import pathlib
import sys

import numpy as np
import yaml
from scipy import signal

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.features import pipeline as fp  # noqa: E402
from dbsrl.simulator import recording as rec  # noqa: E402

DEV = "--dev" in sys.argv
R = pv.ROOT; RES = R / "results/phase8"
for d in ("tables", "metrics", "figures"):
    (RES / d).mkdir(parents=True, exist_ok=True)
SRC = R / "data/p8_openneuro_ds004998/lfp"
OUTD = R / "data/p8_features"; OUTD.mkdir(parents=True, exist_ok=True)
NPAT = 20
for ph in range(8):
    pv.verify_locked(ph)
pv.git_hash(require_clean=True)
DEVCFG = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]

# ---------------- 8.2 verify
files = sorted(SRC.glob("*.npz")); recs = []
for f in files:
    z = np.load(f)
    recs.append({"file": f.name, "subject": str(z["subject"]), "medication": str(z["medication"]), "sfreq": float(z["sfreq"]),
                 "n_lfp": int(z["data"].shape[0]), "duration_s": z["data"].shape[1] / float(z["sfreq"]), "sha256": pv.sha256(f)})
subs = sorted({r["subject"] for r in recs})
both = [s for s in subs if {"MedOff", "MedOn"} <= {r["medication"] for r in recs if r["subject"] == s}]
chk = {"patients": len(subs), "both_states": len(both), "sfreq_2000": all(r["sfreq"] == 2000 for r in recs),
       "lfp_8_or_16": all(r["n_lfp"] in (8, 16) for r in recs), "rest_ge_60s": all(r["duration_s"] >= 60 for r in recs)}
P82 = chk["patients"] == NPAT and chk["both_states"] == NPAT and chk["sfreq_2000"] and chk["lfp_8_or_16"] and chk["rest_ge_60s"]
pv.write_json(RES / "metrics/inventory_check.json", {**chk, "files": recs, "PASS": P82,
              "provenance": pv.provenance_record("configs/phase1_sim.yaml", seed=4000, params={}, extra={"step": "8.2"},
                                                 require_clean=True)})
print(f"8.2 verify: {chk['patients']} patients, {chk['both_states']} with both states, 2 kHz {chk['sfreq_2000']}, 8/16 LFP "
      f"{chk['lfp_8_or_16']}, rest >= 60 s {chk['rest_ge_60s']}; {len(recs)} files checksummed -> {'PASS' if P82 else 'FAIL'}")

# ---------------- 8.3 preprocess
HP = signal.butter(4, 1.0, btype="highpass", fs=2000.0, output="sos")
NOTCH = [signal.iirnotch(f0, 30.0, fs=2000.0) for f0 in (50.0, 100.0, 150.0)]


def prep(x):
    y = signal.sosfiltfilt(HP, x.astype(np.float64))
    for b, a in NOTCH:
        y = signal.filtfilt(b, a, y)
    return signal.resample_poly(y, 1, 2)


def beta_power(x, fs=1000.0):
    f, P = signal.welch(x, fs=fs, nperseg=int(fs)); m = (f >= 13) & (f <= 30)
    return float(P[m].mean())


def clean_60(x, fs=1000.0):
    n = int(4 * fs); k = len(x) // n; W = x[:k * n].reshape(k, n)
    med = np.median(x); mad = 1.4826 * np.median(np.abs(x - med)) or 1e-12
    ok = [w for w in W if np.abs((w - med) / mad).max() <= 6]
    return (np.concatenate(ok[:15]) if len(ok) >= 15 else None), len(ok)


bip = {}                                                         # (subject, lead, med) -> 7 x T bipolar signals
for f in files:
    z = np.load(f); ch = [str(c) for c in z["ch_names"]]; s, med = str(z["subject"]), str(z["medication"])
    for lead, nums in (("A", range(1, 9)), ("B", range(33, 41))):
        names = [f"EEG{i:03d}" for i in nums]
        if all(n in ch for n in names):
            X = z["data"][[ch.index(n) for n in names]].astype(np.float64)
            bip[(s, lead, med)] = np.stack([prep(X[i] - X[i + 1]) for i in range(7)]).astype(np.float32)
rows_ex = []; sel = {}
for (s, lead) in sorted({(s, l) for s, l, _ in bip}):
    if (s, lead, "MedOff") not in bip or (s, lead, "MedOn") not in bip:
        rows_ex.append({"subject": s, "hemisphere": lead, "medication": "both", "reason": "lead not present in both states"}); continue
    pk = int(np.argmax([beta_power(b) for b in bip[(s, lead, "MedOff")]]))
    keep = True
    for med in ("MedOff", "MedOn"):
        x, ncl = clean_60(bip[(s, lead, med)][pk])
        if x is None:
            rows_ex.append({"subject": s, "hemisphere": lead, "medication": med, "reason": f"{ncl} clean 4 s windows (< 15)"}); keep = False
        else:
            sel[(s, lead, med)] = (pk, x, ncl)
    if not keep:
        for med in ("MedOff", "MedOn"):
            sel.pop((s, lead, med), None)
C = np.load(R / "data/p3_features/cohort_features.npz"); DL = C["dev_L_off"]
off_unscaled = [fp.log_spectrum(sel[k][1].astype(np.float64)).mean() for k in sel if k[2] == "MedOff"]
c = float(np.median(DL.mean(1)) - np.median(off_unscaled)); k_scale = 10 ** (c / 2)
lo, hi = DL.min(0), DL.max(0)
rows = []; arr = {}
for (s, lead, med), (pk, x, ncl) in sorted(sel.items()):
    xs = x.astype(np.float64) * k_scale
    L = fp.log_spectrum(xs); F, ex = fp.features(xs, return_extra=True)
    _, bp = rec.band_power_stream(xs, DEVCFG); BP = fp.band_power_features(bp)
    ood = float(((L < lo) | (L > hi)).mean())
    key = f"{s}|{lead}|{med}"; arr[key] = L
    rows.append({"subject": s, "hemisphere": lead, "medication": med, "bipolar_pair": f"{pk + 1}-{pk + 2}", "clean_windows": ncl,
                 **{n: float(v) for n, v in zip(fp.FEATURES, F)}, "fooof_r2_median": ex["r2_median"], "peak_share": ex["has_peak_share"],
                 **{n: float(v) for n, v in zip(fp.BP_FEATURES, BP)}, "share_bins_outside_dev": ood})
with open(RES / "tables/real_features.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(RES / "tables/exclusions.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["subject", "hemisphere", "medication", "reason"]); w.writeheader(); w.writerows(rows_ex)
keys = sorted(arr)
np.savez(OUTD / "real_features.npz", keys=np.array(keys), L=np.stack([arr[k] for k in keys]),
         F=np.array([[r[n] for n in fp.FEATURES] for r in sorted(rows, key=lambda r: f"{r['subject']}|{r['hemisphere']}|{r['medication']}")]),
         log10_k2=c, k=k_scale)
hemis = sorted({(r["subject"], r["hemisphere"]) for r in rows})
finite = all(np.isfinite([v for v in r.values() if isinstance(v, float)]).all() for r in rows)
P83 = len(hemis) >= 10 and finite
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
fq = np.arange(1, 101)
fig, ax = plt.subplots(figsize=(3.5, 2.6))
ax.fill_between(fq, *np.percentile(DL, [5, 95], 0), color="#bdbdbd", lw=0, label="Simulated dev cohort (5-95%)")
for med, col in (("MedOff", "#e6550d"), ("MedOn", "#3182bd")):
    M_ = np.stack([arr[k] for k in keys if k.endswith(med)])
    ax.plot(fq, np.median(M_, 0), color=col, lw=1.2, label=f"Real {med} (median)")
ax.set_xscale("log"); ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("log10 power (aligned)")
ax.set_title(f"Real STN-LFP vs virtual cohort ({len(hemis)} hemispheres)"); ax.legend(loc="lower left")
for ext in ("pdf", "png"):
    fig.savefig(RES / f"figures/real_vs_sim_spectra.{ext}")
pv.write_json(RES / "metrics/preprocess.json", {"log10_k2": c, "k": k_scale, "hemispheres_paired": len(hemis),
              "hemispheres": [f"{s}|{l}" for s, l in hemis], "exclusions": rows_ex, "median_share_bins_outside_dev":
              float(np.median([r["share_bins_outside_dev"] for r in rows])), "PASS_8_2": P82, "PASS_8_3": P83,
              "provenance": pv.provenance_record("configs/phase1_sim.yaml", seed=4000, params={}, extra={"step": "8.3"},
                                                 require_clean=True)})
print(f"8.3 preprocess: {len(hemis)} hemispheres usable in both states (from {len({(s, l) for s, l, _ in bip})}); "
      f"exclusions {len(rows_ex)}; scale log10 k^2 = {c:+.2f}")
print(f"  median FOOOF R2 {np.median([r['fooof_r2_median'] for r in rows]):.3f}; beta peak share "
      f"{np.median([r['peak_share'] for r in rows]):.2f}; median share of spectrum bins outside the dev range "
      f"{np.median([r['share_bins_outside_dev'] for r in rows]):.2f}")
for med in ("MedOff", "MedOn"):
    rr = [r for r in rows if r["medication"] == med]
    print(f"  {med}: beta peak power median {np.median([r['beta_peak_power'] for r in rr]):.3f}, peak freq "
          f"{np.median([r['beta_peak_freq'] for r in rr]):.1f} Hz, exponent {np.median([r['aperiodic_exponent'] for r in rr]):.2f}")
print("STEP 8.2 PASS" if P82 else "STEP 8.2 FAIL")
print("STEP 8.3 PASS (same features for every usable hemisphere; exclusions listed)" if P83 else "STEP 8.3 FAIL")

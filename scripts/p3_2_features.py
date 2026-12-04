"""Step 3.2: features for the whole bank and the cohort; distributions and feature-parameter relations.

Definitions (CHANGE_LOG step 3.2, written before the run):
  bank     every item: device layer (recording.device_recording, the item's device_seed) on the 4 s clean LFP
           -> six features (features_window), FOOOF R2, has_peak, log spectrum (100 bins, from the device
           recording), band-power-only features (device 2 Hz stream of the same recording). Items whose
           pipeline raises are flagged ok = False (counted as missing). Store: data/p3_features/bank_features.zarr
  cohort   dev and test device recordings (60 s; OFF and ON): features() = median over 15 windows of 4 s,
           log_spectrum(), band-power features of the stored 2 Hz stream. Store: data/p3_features/cohort_features.npz
  targets  T1 0 missing values (bank and cohort); T2 FOOOF R2 >= the PREREGISTRATION minimum for >= 95% of bank
           items; T3 every feature has |Spearman rho| >= 0.10 with at least one parameter (valid bank items)
  figures  Fig S5: results/phase3/figures/feature_distributions.pdf, feature_vs_param.pdf
CPU only, multiprocessing over 2048-item chunks; resumable (finished chunks are skipped).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import pathlib  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402
import zarr  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.features import (BP_FEATURES, FEATURES, band_power_features, features, features_window,  # noqa: E402
                            log_spectrum, log_spectrum_window)
from dbsrl.simulator import recording as rec  # noqa: E402

R = pv.ROOT
BANK = R / "data/p2_sim_bank/bank_v1.zarr"
OUT = R / "data/p3_features"
DEVCFG = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
CH = 2048


def r2_minimum():
    """Pre-registered FOOOF R2 minimum: configs/phase3_features.yaml (fooof_r2_min) if present, else the single
    number in (0, 1) on the PREREGISTRATION.md lines that mention R2."""
    cfg = R / "configs/phase3_features.yaml"
    if cfg.exists():
        v = yaml.safe_load(cfg.read_text()).get("fooof_r2_min")
        if v is not None:
            return float(v), f"configs/phase3_features.yaml fooof_r2_min = {v}"
    lines = [l.strip() for l in (R / "PREREGISTRATION.md").read_text().splitlines()
             if re.search(r"R²|R\^2|\bR2\b|r_squared", l)]
    vals = {float(x) for l in lines for x in re.findall(r"(?<![\d.])0\.\d+", l)}
    if len(vals) != 1:
        print("Could not read ONE R2 minimum from PREREGISTRATION.md. Lines found:")
        for l in lines:
            print("   ", l)
        sys.exit("STEP 3.2 STOPPED: R2 minimum not determined")
    return vals.pop(), lines


def bank_chunk(start):
    warnings.simplefilter("ignore")
    g = zarr.open_group(str(BANK), mode="r")
    end = min(start + CH, g["theta"].shape[0])
    lfp, seeds = g["lfp"][start:end], g["device_seed"][start:end]
    n = end - start
    F = np.full((n, 6), np.nan, np.float32); L = np.full((n, 100), np.nan, np.float32)
    B = np.full((n, 2), np.nan, np.float32); r2 = np.full(n, np.nan, np.float32)
    hp = np.zeros(n, bool); ok = np.zeros(n, bool)
    for i in range(n):
        try:
            x = rec.device_recording(lfp[i], DEVCFG, np.random.default_rng(int(seeds[i])))
            v, e = features_window(x, return_extra=True)
            F[i], r2[i], hp[i] = v, e["r2"], e["has_peak"]
            L[i] = log_spectrum_window(x)
            B[i] = band_power_features(rec.band_power_stream(x, DEVCFG)[1])
            ok[i] = bool(np.isfinite(F[i]).all() and np.isfinite(L[i]).all() and np.isfinite(B[i]).all())
        except ValueError:
            ok[i] = False
    return start, end, F, L, B, r2, hp, ok


def cohort_part(x_rec, streams):
    F, L, B, r2 = [], [], [], []
    for x, s in zip(x_rec, streams):
        v, e = features(x, return_extra=True)
        F.append(v); r2.append(e["r2_median"]); L.append(log_spectrum(x)); B.append(band_power_features(s))
    return np.array(F), np.array(L), np.array(B), np.array(r2)


if __name__ == "__main__":
    DEV = "--dev" in sys.argv
    for ph in (0, 1, 2):
        pv.verify_locked(ph)
    pv.git_hash(require_clean=not DEV)
    R2MIN, r2src = r2_minimum()
    print(f"FOOOF R2 minimum (pre-registered): {R2MIN}")
    meta = pv.provenance_record("configs/phase2_prior.yaml", seed=0, params={},
                                extra={"step": "3.2", "features": list(FEATURES), "bp_features": list(BP_FEATURES),
                                       "window_s": 4.0, "fooof_r2_min": R2MIN,
                                       "phase2_checksums_sha256": pv.sha256(R / "results/phase2/checksums.sha256")},
                                require_clean=not DEV)
    OUT.mkdir(parents=True, exist_ok=True)

    # ---------------- bank
    gb = zarr.open_group(str(BANK), mode="r")
    N = gb["theta"].shape[0]
    zpath = OUT / "bank_features.zarr"
    if not zpath.exists():
        z = zarr.open_group(str(zpath), mode="w")
        z.full("features", np.nan, shape=(N, 6), chunks=(CH, 6), dtype="f4")
        z.full("log_spectrum", np.nan, shape=(N, 100), chunks=(CH, 100), dtype="f4")
        z.full("bp_features", np.nan, shape=(N, 2), chunks=(CH, 2), dtype="f4")
        z.full("r2", np.nan, shape=(N,), chunks=(CH,), dtype="f4")
        for k in ("has_peak", "ok", "done"):
            z.zeros(k, shape=(N,), chunks=(CH,), dtype=bool)
        z.attrs.update({"provenance": meta, "features": list(FEATURES), "bp_features": list(BP_FEATURES),
                        "log_spectrum_hz": list(range(1, 101)), "source": "data/p2_sim_bank/bank_v1.zarr"})
    z = zarr.open_group(str(zpath), mode="r+")
    todo = [s for s in range(0, N, CH) if not z["done"][s:min(s + CH, N)].all()]
    nproc = max(1, (os.cpu_count() or 2) - 1)
    print(f"bank: {N} items, {len(todo)} chunks to do, {nproc} worker processes", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(nproc) as pool:
        for k, (s, e, F, L, B, r2, hp, ok) in enumerate(pool.imap_unordered(bank_chunk, todo), 1):
            z["features"][s:e] = F; z["log_spectrum"][s:e] = L; z["bp_features"][s:e] = B
            z["r2"][s:e] = r2; z["has_peak"][s:e] = hp; z["ok"][s:e] = ok; z["done"][s:e] = True
            if k % 10 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"  {k}/{len(todo)} chunks, {el / 60:.1f} min, ~{el / k * (len(todo) - k) / 60:.0f} min left", flush=True)
    sp = dict(z.attrs.get("run_provenance", {})); sp[time.strftime("%Y%m%dT%H%M%S")] = meta
    z.attrs["run_provenance"] = sp
    F, okb, r2b, hpb = z["features"][:], z["ok"][:], z["r2"][:], z["has_peak"][:]
    Lb, Bb = z["log_spectrum"][:], z["bp_features"][:]
    valid = gb["valid"][:]; theta = gb["theta"][:]

    # ---------------- cohort
    dev = np.load(R / "data/p2_cohort/dev/cohort_dev.npz")
    tst = np.load(R / "data/p2_cohort/test_SEALED/recordings/recordings_test.npz")
    C = {"dev_ids": dev["patient_id"], "test_ids": tst["patient_id"], "features": np.array(FEATURES),
         "bp_features": np.array(BP_FEATURES), "meta": json.dumps(meta)}
    for split, d in (("dev", dev), ("test", tst)):
        for st in ("off", "on"):
            Fc, Lc, Bc, r2c = cohort_part(d[f"rec_{st}"], d[f"bp_{st}"])
            C[f"{split}_F_{st}"], C[f"{split}_L_{st}"], C[f"{split}_BP_{st}"], C[f"{split}_r2_{st}"] = Fc, Lc, Bc, r2c
    np.savez_compressed(OUT / "cohort_features.npz", **C)
    pv.write_json(OUT / "cohort_features.json", meta)
    cohort_arrays = [v for k, v in C.items() if k[-4:] in ("_off", "_on") or k.endswith(("_off", "_on"))]
    miss_cohort = int(sum((~np.isfinite(a.astype(float))).sum() for a in cohort_arrays))

    # ---------------- targets
    miss_bank = int((~okb).sum() + (~np.isfinite(F)).sum() + (~np.isfinite(Lb)).sum() + (~np.isfinite(Bb)).sum())
    T1 = miss_bank == 0 and miss_cohort == 0
    r2_share = float(np.mean(r2b >= R2MIN))
    T2 = r2_share >= 0.95
    names = list(gb.attrs["param_names"])
    rho = np.zeros((6, len(names)))
    for i in range(6):
        for j in range(len(names)):
            rho[i, j] = stats.spearmanr(F[valid, i], theta[valid, j]).statistic
    best = np.abs(rho).max(1)
    T3 = bool((best >= 0.10).all())
    TAB = R / "results/phase3/tables"; TAB.mkdir(parents=True, exist_ok=True)
    with open(TAB / "feature_param_spearman.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["feature"] + names)
        for i, f in enumerate(FEATURES):
            w.writerow([f] + [f"{v:.4f}" for v in rho[i]])

    # ---------------- figures (Fig S5): plain matplotlib, 7.2 in page width, text >= 7 pt
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
                         "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
    kfmt = lambda n: f"{n / 1000:.0f}k" if n >= 1000 else str(int(n))
    FIG = R / "results/phase3/figures"; FIG.mkdir(parents=True, exist_ok=True)
    label = {"beta_peak_power": "Beta peak power (log10 above aperiodic)", "beta_peak_freq": "Beta peak frequency (Hz)",
             "aperiodic_exponent": "Aperiodic exponent", "aperiodic_offset": "Aperiodic offset (log10 power)",
             "burst_rate_hz": "Beta-burst rate (per s)", "burst_mean_dur_ms": "Mean beta-burst duration (ms)"}
    GREY, OFFC, ONC = "#8c8c8c", "#d55e00", "#0072b2"
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
    for i, (ax, f) in enumerate(zip(axes.ravel(), FEATURES)):
        x = F[valid, i]; lo_, hi_ = np.percentile(x, [0.5, 99.5])
        bins = np.linspace(lo_, hi_, 40)
        ax.hist(np.clip(x, lo_, hi_), bins=bins, density=True, color=GREY, alpha=0.5, label=f"Bank, 4 s windows (n = {kfmt(valid.sum())})")
        ax.hist(np.clip(C["dev_F_off"][:, i], lo_, hi_), bins=bins, density=True, histtype="step", color=OFFC, lw=1.2,
                label=f"Dev patients OFF (n = {len(C['dev_F_off'])}, 60 s)")
        ax.hist(np.clip(C["dev_F_on"][:, i], lo_, hi_), bins=bins, density=True, histtype="step", color=ONC, lw=1.2,
                label=f"Dev patients ON (n = {len(C['dev_F_on'])}, 60 s)")
        ax.set_xlabel(label[f]); ax.set_yticks([])
        if i % 3 == 0:
            ax.set_ylabel("Density")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"feature_distributions.{ext}")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    im = ax.imshow(rho, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for i in range(6):
        for j in range(len(names)):
            ax.text(j, i, f"{rho[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(rho[i, j]) > 0.6 else "black")
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
    ax.set_yticks(range(6), [label[f].split(" (")[0] for f in FEATURES])
    ax.set_title(("Every feature tracks at least one circuit parameter" if T3 else "Feature-parameter rank correlations")
                 + f" (Spearman rho, {kfmt(valid.sum())} valid bank items)")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01, ticks=[-1, -0.5, 0, 0.5, 1]); cb.set_label("Spearman rho", fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"feature_vs_param.{ext}")
    plt.close(fig)

    summary = {"targets": {"T1_no_missing": {"missing_bank": miss_bank, "missing_cohort": miss_cohort, "PASS": T1},
                           "T2_fooof_r2": {"r2_min": R2MIN, "share_bank_at_or_above": r2_share,
                                           "share_valid_items": float(np.mean(r2b[valid] >= R2MIN)),
                                           "r2_median_bank": float(np.median(r2b)),
                                           "cohort_r2_median_dev_off": float(np.median(C["dev_r2_off"])), "PASS": T2},
                           "T3_feature_varies": {"max_abs_rho": dict(zip(FEATURES, best.round(4).tolist())),
                                                 "best_param": dict(zip(FEATURES, [names[j] for j in np.abs(rho).argmax(1)])),
                                                 "PASS": T3}},
               "r2_source": r2src, "bank_has_peak_share": float(hpb.mean()), "n_bank": int(N),
               "n_valid": int(valid.sum()), "wall_min": round((time.time() - t0) / 60, 1), "provenance": meta}
    summary["PASS"] = all(t["PASS"] for t in summary["targets"].values())
    pv.write_json(R / "results/phase3/metrics/features_check.json", summary)
    print(f"T1 missing values: bank {miss_bank}, cohort {miss_cohort}  {'PASS' if T1 else 'FAIL'}")
    print(f"T2 R2 >= {R2MIN}: {r2_share:.4f} of bank items (median R2 {np.median(r2b):.3f})  {'PASS' if T2 else 'FAIL'}")
    for i, f in enumerate(FEATURES):
        print(f"   {f:20s} max |rho| {best[i]:.3f} ({names[np.abs(rho[i]).argmax()]})")
    print(f"T3 every feature |rho| >= 0.10 with a parameter  {'PASS' if T3 else 'FAIL'}")
    print("STEP 3.2 PASS" if summary["PASS"] else "STEP 3.2 FAIL")

"""Step 3.2 T2 FAIL diagnosis (read-only): why is the FOOOF R2 of 4 s device windows low?

Same 2,000 random valid bank items (seed 51) under variants that each change ONE thing against the step 3.1
setting (device layer on; Welch 1 s Hann 50%; FOOOF 1-100 Hz, fixed aperiodic, <= 4 peaks):
  A  as run in step 3.2
  B  clean LFP, no device layer              -> how much the device layer (50 Hz line, white floor, artifact) costs
  C  fit range 2-45 Hz                        -> how much the 50 Hz line and the high-frequency floor cost
  D  aperiodic 'knee' mode                     -> whether the 1/f model shape is the problem
  E  multitaper spectrum (DPSS, NW = 12, on the 1 Hz grid) -> a lower-variance estimator on the same 4 s; its
     accuracy on hand-made signals (peak frequency of a 20 Hz peak, exponent bias) is printed beside it
Recording length (real data, step 3.1 settings A): the 100 dev recordings (OFF + ON, 60 s) cut into
non-overlapping windows of 4, 8, 12, 16, 20 and 30 s. If R2 rises with length, the variance of a short
spectrum is the cause, and the table gives the length at which >= 95% of windows reach 0.90.
Output: results/phase3/logs/r2_diagnosis.txt (printed too)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import multiprocessing as mp  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402
import zarr  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.features.spectral import welch_psd  # noqa: E402
from dbsrl.simulator import recording as rec  # noqa: E402

R = pv.ROOT
DEVCFG = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]


def r2(x, rng=(1, 100), mode="fixed"):
    warnings.simplefilter("ignore")
    from fooof import FOOOF
    f, P = welch_psd(x)
    fm = FOOOF(max_n_peaks=4, aperiodic_mode=mode, verbose=False)
    try:
        fm.fit(f, P, list(rng))
        return float(fm.r_squared_) if fm.has_model else np.nan
    except Exception:
        return np.nan


def mt_fit(x, NW=12, fs=1000.0):
    warnings.simplefilter("ignore")
    from fooof import FOOOF
    from scipy import signal
    x = np.asarray(x, float) - np.mean(x); n = len(x)
    tap = signal.windows.dpss(n, NW, int(2 * NW - 1))
    P = (np.abs(np.fft.rfft(tap * x[None], axis=1)) ** 2).mean(0) / fs * 2
    f = np.fft.rfftfreq(n, 1 / fs); k = np.isclose(f % 1, 0)
    fm = FOOOF(max_n_peaks=4, aperiodic_mode="fixed", verbose=False)
    fm.fit(f[k], P[k], [1, 100])
    return fm


def item(args):
    lfp, seed = args
    x = rec.device_recording(lfp, DEVCFG, np.random.default_rng(int(seed)))
    return r2(x), r2(lfp), r2(x, (2, 45)), r2(x, (1, 100), "knee"), float(mt_fit(x).r_squared_)


def window_r2(x, L):
    n = int(L * 1000)
    return [r2(x[i * n:(i + 1) * n]) for i in range(len(x) // n)]


if __name__ == "__main__":
    for ph in (0, 1, 2):
        pv.verify_locked(ph)
    g = zarr.open_group(str(R / "data/p2_sim_bank/bank_v1.zarr"), mode="r")
    idx = np.sort(np.random.default_rng(51).choice(np.flatnonzero(g["valid"][:]), 2000, replace=False))
    lfp = g["lfp"].get_orthogonal_selection((idx, slice(None))); seeds = g["device_seed"].get_orthogonal_selection(idx)
    with mp.get_context("spawn").Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        res = np.array(pool.map(item, list(zip(lfp, seeds)), chunksize=20))
    dev = np.load(R / "data/p2_cohort/dev/cohort_dev.npz")
    recs = list(dev["rec_off"]) + list(dev["rec_on"])
    LENS = (4, 8, 12, 16, 20, 30)
    with mp.get_context("spawn").Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        by_len = {L: np.concatenate(pool.starmap(window_r2, [(x, L) for x in recs])) for L in LENS}
    # accuracy of the multitaper estimator on hand-made signals (same generator as tests/test_features.py)
    def aperiodic(n, chi, seed):
        X = np.fft.rfft(np.random.default_rng(seed).standard_normal(n)); f = np.fft.rfftfreq(n, 1e-3); f[0] = f[1]
        y = np.fft.irfft(X * f ** (-chi / 2), n); return (y - y.mean()) / y.std()
    pk = mt_fit(aperiodic(4000, 1.5, 24) + 0.5 * np.sin(2 * np.pi * 20 * np.arange(4000) / 1000)).peak_params_
    pk = pk[(pk[:, 0] >= 13) & (pk[:, 0] <= 30)]
    mt_peak = float(pk[np.argmax(pk[:, 1]), 0]) if len(pk) else float("nan")
    mt_bias = {c: float(np.mean([mt_fit(aperiodic(4000, c, 2000 + s)).aperiodic_params_[1] for s in range(20)]) - c)
               for c in (1.0, 1.5, 2.0)}
    out = ["FOOOF R2 diagnosis (pre-registered minimum 0.90; target: >= 95% of items at or above)", "",
           f"{'variant':58s} {'median R2':>9s} {'share >= 0.90':>13s} {'failed fits':>11s}"]
    rows = [("A  4 s, device layer, 1-100 Hz, fixed (as run)", res[:, 0]),
            ("B  4 s, clean LFP (no device layer), 1-100 Hz, fixed", res[:, 1]),
            ("C  4 s, device layer, 2-45 Hz, fixed", res[:, 2]),
            ("D  4 s, device layer, 1-100 Hz, knee", res[:, 3]),
            ("E  4 s, device layer, multitaper NW 12, 1-100 Hz, fixed", res[:, 4])] + \
           [(f"dev recordings, A settings, windows of {L:2d} s (n = {len(v)})", v) for L, v in by_len.items()]
    for name, v in rows:
        out.append(f"{name:58s} {np.nanmedian(v):9.3f} {np.mean(v >= 0.90):13.3f} {int(np.isnan(v).sum()):11d}")
    out.append(f"\nitems: {len(idx)} valid bank items (seed 51); dev recordings: {len(recs)} (50 OFF + 50 ON, 60 s)")
    out.append(f"E accuracy on hand-made signals (step 3.1 tolerances: peak +/- 1 Hz, exponent bias < 0.05): "
               f"20 Hz peak found at {mt_peak:.2f} Hz; exponent bias " + ", ".join(f"chi {c}: {b:+.3f}" for c, b in mt_bias.items()))
    (R / "results/phase3/logs").mkdir(parents=True, exist_ok=True)
    (R / "results/phase3/logs/r2_diagnosis.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print("R2 DIAGNOSIS DONE")

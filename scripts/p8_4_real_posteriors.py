"""Step 8.4: posteriors for the real STN-LFP hemispheres with the locked estimator; posterior predictive checks.
Definitions: CHANGE_LOG 2026-12-20 step 8.4 (written before the run).
outputs    results/phase8/posteriors/real_posteriors.npz, tables/real_posterior_summaries.csv, tables/real_ppc.csv,
           metrics/real_posteriors.json, metrics/real_ppc.json, figures/real_ppc.{pdf,png}; data/p8_ppc/job*.npz"""
import csv
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.cohort.prior import Prior  # noqa: E402
from dbsrl.features import log_spectrum  # noqa: E402
from dbsrl.simulator import recording as rec  # noqa: E402
import dbsrl.inference  # noqa: E402,F401

R = pv.ROOT; RES = R / "results/phase8"
for d in ("tables", "metrics", "figures", "posteriors", "logs"):
    (RES / d).mkdir(parents=True, exist_ok=True)
for ph in range(8):
    pv.verify_locked(ph)
pv.git_hash(require_clean=True)
FEAT = R / "data/p8_features"
N_S, N_DRAW, N_PRIOR, T, BURN, JOB = 1000, 50, 50, 61000, 1000, 500

# ---------------- posteriors
prior = Prior(); names = list(prior.names)
Z = np.load(FEAT / "real_features.npz"); keys = [str(k) for k in Z["keys"]]; L = Z["L"].astype(np.float32)
dev = "cuda" if torch.cuda.is_available() else "cpu"
M = torch.load(R / "results/phase3/models/npe_final.pt", map_location=dev, weights_only=False)
# Explicit rejection sampling to the prior box with a fixed budget (CHANGE_LOG 8.4 amendment).
CHUNK, MAX_CHUNKS = 10_000, 20
torch.manual_seed(4000)
members = getattr(M["posterior"], "members", [M["posterior"]]); per = N_S // len(members)
s = np.zeros((len(L), N_S, 10), np.float32); acc_rate = np.zeros(len(L)); status = []
t_s = time.time()
with torch.no_grad():
    for i in range(len(L)):
        x = torch.tensor(L[i:i + 1], device=dev); got, n_raw, n_acc, projected = [], 0, 0, False
        for m in members:
            keep, raw_first = [], None
            for _ in range(MAX_CHUNKS):
                r = m.sample((CHUNK,), x=x, reject_outside_prior=False, show_progress_bars=False).reshape(CHUNK, 10).cpu().numpy()
                raw_first = r if raw_first is None else raw_first
                ins = r[((r >= 0) & (r <= 1)).all(1)]; keep.append(ins); n_raw += CHUNK; n_acc += len(ins)
                if sum(len(k) for k in keep) >= per:
                    break
            k_ = np.concatenate(keep)
            if len(k_) >= per:
                got.append(k_[:per])
            else:
                got.append(np.clip(raw_first[:per], 0.0, 1.0)); projected = True
        s[i] = np.concatenate(got); acc_rate[i] = n_acc / n_raw
        status.append("projected_to_prior_box" if projected else "rejection_ok")
        if dev == "cuda":
            torch.cuda.empty_cache()
        print(f"  {keys[i]}: acceptance {acc_rate[i]:.2e} ({status[-1]}); {(time.time() - t_s) / 60:.1f} min", flush=True)
phys = prior.from_unit(s.reshape(-1, 10)).reshape(s.shape).astype(np.float32)
finite = np.isfinite(s).all((1, 2))
outside = np.zeros(len(L), int)
mean, logsd = s.mean(1), np.log(s.std(1))
C = np.load(R / "data/p3_features/cohort_features.npz"); DL = C["dev_L_off"]
ood_share = ((L < DL.min(0)) | (L > DL.max(0))).mean(1); ood = ood_share > 0.10
meta = pv.provenance_record("configs/phase2_prior.yaml", seed=4000, params={},
                            extra={"step": "8.4", "estimator": M["model"], "samples": N_S, "input": "real_features.npz L",
                                   "log10_k2": float(Z["log10_k2"])}, require_clean=True)
np.savez_compressed(RES / "posteriors/real_posteriors.npz", keys=np.array(keys), param_names=np.array(names),
                    samples_unit=s.astype(np.float32), samples_phys=phys, mean_unit=mean, logsd_unit=logsd,
                    ood_share=ood_share, acceptance_rate=acc_rate, sampling_status=np.array(status), meta=json.dumps(meta))
with open(RES / "tables/real_posterior_summaries.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["subject", "hemisphere", "medication", "finite", "acceptance_rate", "sampling_status", "ood_share", "ood_flag"]
               + [f"mean_{n}" for n in names] + [f"logsd_{n}" for n in names])
    for i, k in enumerate(keys):
        w.writerow(k.split("|") + [bool(finite[i]), float(acc_rate[i]), status[i], round(float(ood_share[i]), 4), bool(ood[i])]
                   + [round(float(v), 5) for v in mean[i]] + [round(float(v), 5) for v in logsd[i]])
shrink = 1 - s.var(1) / (1 / 12)
pv.write_json(RES / "metrics/real_posteriors.json", {
    "n_posteriors": len(keys), "all_finite": bool(finite.all()), "samples_outside_prior": int(outside.sum()),
    "n_ood_flagged": int(ood.sum()), "n_projected": int(sum(x == "projected_to_prior_box" for x in status)),
    "acceptance_rate": dict(zip(keys, map(float, acc_rate))), "median_ood_share": float(np.median(ood_share)),
    "median_shrinkage": {st: {n: float(np.median(shrink[[i for i, k in enumerate(keys) if k.endswith(st)], j]))
                              for j, n in enumerate(names)} for st in ("MedOff", "MedOn")}, "provenance": meta})
print(f"rejection sampling: {sum(x == 'rejection_ok' for x in status)}/{len(keys)} ok; projected {sum(x != 'rejection_ok' for x in status)}; "
      f"median acceptance {np.median(acc_rate):.2e} (min {acc_rate.min():.2e})")
print(f"posteriors: {len(keys)} ({len(set(k.rsplit('|', 1)[0] for k in keys))} hemispheres x 2 states) x {N_S} samples; "
      f"all finite {bool(finite.all())}; samples outside prior {int(outside.sum())}; OOD flagged {int(ood.sum())} "
      f"(median share of bins outside dev range {np.median(ood_share):.2f})")
for st in ("MedOff", "MedOn"):
    ii = [i for i, k in enumerate(keys) if k.endswith(st)]
    print(f"  {st} median shrinkage: " + ", ".join(f"{n} {np.median(shrink[ii, j]):.2f}" for j, n in enumerate(names)))

# ---------------- limit (as 4.3)
iu = np.triu_indices(len(DL), 1)
BETWEEN = float(np.median(np.sqrt(((DL[:, None] - DL[None]) ** 2).mean(-1))[iu])); LIMIT = 0.5 * BETWEEN
l4 = json.loads((R / "results/phase4/metrics/ppc.json").read_text())["limit"]
assert abs(l4 - LIMIT) < 1e-9, f"limit {LIMIT} differs from Phase 4 ({l4})"
print(f"PPC limit (as 4.3): {LIMIT:.4f} log10 units (50% of between-patient median {BETWEEN:.4f})")

# ---------------- PPC simulations (MedOff)
off = [i for i, k in enumerate(keys) if k.endswith("MedOff")]
pick = np.random.default_rng(4001).choice(N_S, size=N_DRAW, replace=False)
theta = np.concatenate([phys[off][:, pick].reshape(-1, 10), prior.sample(N_PRIOR, np.random.default_rng(4002))]).astype(np.float32)
kind = np.array(["post"] * (len(off) * N_DRAW) + ["prior"] * N_PRIOR)
owner = np.concatenate([np.repeat(np.arange(len(off)), N_DRAW), np.full(N_PRIOR, -1)])
K = len(theta); net_seed, dev_seed = 70_000_000 + np.arange(K), 70_100_000 + np.arange(K)
devcfg = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
OUT = R / "data/p8_ppc"; OUT.mkdir(parents=True, exist_ok=True)
JOBS = pathlib.Path("/tmp/p8_ppc_jobs"); JOBS.mkdir(exist_ok=True)
t0 = time.time(); starts = list(range(0, K, JOB))
for j, st0 in enumerate(starts):
    f = OUT / f"job{j:03d}.npz"
    if f.exists():
        continue
    e = min(st0 + JOB, K); job, out = JOBS / f"job{j}.npz", JOBS / f"out{j}.npz"
    np.savez(job, theta=theta[st0:e], network_seeds=net_seed[st0:e], T_ms=T, burn_ms=BURN, key_seed=70_200_000 + j)
    cmd = [sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", str(R / "scripts/sim_worker.py"), str(job), str(out)]
    env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    for attempt, extra in ((1, {}), (2, {}), (3, {"JAX_PLATFORMS": "cpu"})):
        if subprocess.run(cmd, env={**env, **extra}).returncode == 0:
            break
        print(f"  job {j} attempt {attempt} failed", flush=True)
    else:
        sys.exit(f"job {j} failed on GPU (twice) and CPU")
    d = np.load(out); lfp_all, ok = d["lfp"], d["V_ok"] & d["lfp_finite"]
    Ls = np.full((e - st0, 100), np.nan, np.float32)
    for i in range(e - st0):
        if ok[i]:
            Ls[i] = log_spectrum(rec.device_recording(lfp_all[i], devcfg, np.random.default_rng(int(dev_seed[st0 + i]))))
    np.savez_compressed(f, log_spectrum=Ls, ok=ok, theta=theta[st0:e], network_seed=net_seed[st0:e],
                        device_seed=dev_seed[st0:e], kind=kind[st0:e], owner=owner[st0:e], meta=json.dumps(meta))
    del d, lfp_all; job.unlink(); out.unlink()
    print(f"  job {j + 1}/{len(starts)}: {e - st0} networks, {int(ok.sum())} finite; {(time.time() - t0) / 60:.1f} min", flush=True)

Zj = [np.load(OUT / f"job{j:03d}.npz") for j in range(len(starts))]
Lsim = np.concatenate([z["log_spectrum"] for z in Zj]); oks = np.concatenate([z["ok"] for z in Zj])
lsd = lambda a, b: np.sqrt(np.nanmean((a - b) ** 2, axis=-1))
Lprior = Lsim[(kind == "prior") & oks]
rows = []
for n_, i in enumerate(off):
    sel = (owner == n_) & oks
    dpost, dprior = lsd(Lsim[sel], L[i]), lsd(Lprior, L[i])
    sub, hemi, _ = keys[i].split("|")
    rows.append({"subject": sub, "hemisphere": hemi, "n_valid_draws": int(sel.sum()),
                 "median_lsd_posterior": float(np.median(dpost)), "median_lsd_prior": float(np.median(dprior)), "sampling_status": status[i],
                 "above_limit": bool(np.median(dpost) >= LIMIT), "ood_share": float(ood_share[i])})
with open(RES / "tables/real_ppc.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
overall = float(np.median([r["median_lsd_posterior"] for r in rows]))
ref_prior = float(np.median([r["median_lsd_prior"] for r in rows]))
p4 = json.loads((R / "results/phase4/metrics/ppc.json").read_text())
pv.write_json(RES / "metrics/real_ppc.json", {
    "limit": LIMIT, "unit": "log10 units", "median_lsd_posterior": overall, "median_lsd_prior_reference": ref_prior,
    "below_limit": overall < LIMIT, "hemispheres_above_limit": [f"{r['subject']}|{r['hemisphere']}" for r in rows if r["above_limit"]],
    "phase4_dev_median_lsd_posterior": p4.get("median_lsd_posterior"), "n_simulations": int(K),
    "n_nonfinite": int((~oks).sum()), "provenance": meta})

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
fq = np.arange(1, 101)
fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.6))
for ax, n_ in zip(axes.ravel()[:7], range(min(7, len(off)))):
    i = off[n_]; sel = (owner == n_) & oks
    ax.fill_between(fq, *np.percentile(Lprior, [5, 95], 0), color="#dddddd", lw=0, label="Prior predictive 5-95%")
    ax.fill_between(fq, *np.percentile(Lsim[sel], [5, 95], 0), color="#9ecae1", lw=0, label="Posterior predictive 5-95%")
    ax.plot(fq, L[i], color="#d55e00", lw=1, label="Real recording (MedOff)")
    ax.set_xscale("log"); ax.set_xticks([1, 10, 100], ["1", "10", "100"])
    ax.set_title(f"{rows[n_]['subject']} {rows[n_]['hemisphere']}  LSD {rows[n_]['median_lsd_posterior']:.2f}")
for ax in axes.ravel()[len(off):7]:
    ax.axis("off")
for ax in axes[1, :3]:
    ax.set_xlabel("Frequency (Hz)")
for ax in axes[:, 0]:
    ax.set_ylabel("log10 power")
axh = axes.ravel()[7]
mp = [r["median_lsd_posterior"] for r in rows]; mr = [r["median_lsd_prior"] for r in rows]
hb = np.linspace(0, max(max(mp), max(mr), LIMIT) * 1.05, 25)
axh.hist(mp, bins=hb, color="#0072b2", alpha=0.85, label="posterior")
axh.hist(mr, bins=hb, histtype="step", color="#777777", label="prior")
axh.axvline(LIMIT, color="#d55e00", ls="--", lw=1, label="limit (4.3)")
axh.set_xlabel("Median LSD per hemisphere (log10)"); axh.set_ylabel("Hemispheres"); axh.legend(loc="best")
h, l_ = axes[0, 0].get_legend_handles_labels()
fig.tight_layout(); fig.legend(h, l_, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.99))
fig.suptitle(f"Posterior predictive checks, real STN-LFP (MedOff): median LSD {overall:.3f} vs limit {LIMIT:.3f}",
             x=0.01, y=1.10, ha="left", fontsize=9)
for ext in ("pdf", "png"):
    fig.savefig(RES / f"figures/real_ppc.{ext}")
plt.close(fig)
n_hemi = len(off); n_on = sum(k.endswith("MedOn") for k in keys)
PASS = finite.all() and n_hemi == n_on and n_hemi >= 10 and np.isfinite(mp).all()
print(f"simulations: {K} ({int((~oks).sum())} non-finite), {(time.time() - t0) / 60:.1f} min")
print(f"PPC median LSD (posterior predictive): {overall:.3f}; prior reference {ref_prior:.3f}; limit {LIMIT:.3f} -> "
      f"{'below' if overall < LIMIT else 'ABOVE'} the limit; dev cohort in 4.3: {p4.get('median_lsd_posterior')}")
print(f"hemispheres above the limit: {sum(r['above_limit'] for r in rows)}/{n_hemi}")
print("STEP 8.4 PASS (posteriors for every usable hemisphere, both states; predictive-check distances reported)" if PASS
      else "STEP 8.4 FAIL")

"""Step 4.1: posteriors for the 50 development patients (OFF and ON) with the locked estimator.

Definitions (CHANGE_LOG step 4.1, written before the run):
  input     the locked Phase 3 inputs: dev_L_off / dev_L_on in data/p3_features/cohort_features.npz (100-bin log10
            spectrum of the 60 s device recording, median over 15 windows of 4 s)
  estimator results/phase3/models/npe_final.pt (EnsemblePosterior of 5; prior-v2 unit cube)
  samples   1,000 per patient and state (200 per ensemble member), torch seed 100; mapped to physical units with
            Prior.from_unit
  target    every patient has a valid posterior (all samples finite) and no sample lies outside the prior range
  Fig 3A    example posteriors: the first development patient by ID (rule fixed now, before any posterior is seen),
            OFF and ON marginals for all 10 parameters with the true values marked
outputs   results/phase4/posteriors/dev/posteriors_dev.npz (+ .json provenance), results/phase4/logs/inference_log.txt,
          results/phase4/figures/example_posteriors.{pdf,png}
"""
import json
import pathlib
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.cohort.prior import Prior  # noqa: E402
import dbsrl.inference  # noqa: E402,F401

DEV = "--dev" in sys.argv
for ph in (0, 1, 2, 3):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
R = pv.ROOT
row = [l.strip() for l in (R / "PREREGISTRATION.md").read_text().splitlines() if re.match(r"\|\s*4\.1\s*\|", l.strip())]
print("PREREGISTRATION row 4.1:", row[0] if row else "(none found)")
N_S = 1000
dev = "cuda" if torch.cuda.is_available() else "cpu"
prior = Prior(); names = list(prior.names)
M = torch.load(R / "results/phase3/models/npe_final.pt", map_location=dev, weights_only=False)
post = M["posterior"]
C = np.load(R / "data/p3_features/cohort_features.npz")
D = np.load(R / "data/p2_cohort/dev/cohort_dev.npz")
ids = np.array([str(i) for i in C["dev_ids"]])
assert list(ids) == [str(i) for i in D["patient_id"]], "patient order differs between features and cohort"
t0 = time.time()
torch.manual_seed(100)
S_unit, S_phys, valid, inside = {}, {}, {}, {}
log = [f"Step 4.1 inference log ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())})",
       f"estimator {M['model']}; {len(ids)} development patients x OFF/ON x {N_S} samples; device {dev}", ""]
for st in ("off", "on"):
    x = torch.tensor(C[f"dev_L_{st}"], dtype=torch.float32, device=dev)
    s = post.sample_batched((N_S,), x=x).cpu().numpy().transpose(1, 0, 2)            # (patients, samples, 10)
    phys = prior.from_unit(s.reshape(-1, 10)).reshape(s.shape)
    S_unit[st], S_phys[st] = s.astype(np.float32), phys.astype(np.float32)
    valid[st] = np.isfinite(s).all((1, 2))
    inside[st] = ((s >= 0) & (s <= 1)).all((1, 2)) & prior.in_support(phys.reshape(-1, 10)).reshape(s.shape[:2]).all(1)
    for i, p in enumerate(ids):
        log.append(f"{p} {st.upper():3s} valid {bool(valid[st][i])} inside_prior {bool(inside[st][i])} "
                   f"mean(unit) {np.round(s[i].mean(0), 3).tolist()}")
n_bad = int(sum((~valid[st]).sum() + (~inside[st]).sum() for st in valid))
PASS = n_bad == 0
meta = pv.provenance_record("configs/phase2_prior.yaml", seed=100, params={},
                            extra={"step": "4.1", "estimator": M["model"], "samples": N_S,
                                   "input": "dev_L_off/dev_L_on (cohort_features.npz)",
                                   "phase3_checksums_sha256": pv.sha256(R / "results/phase3/checksums.sha256")},
                            require_clean=not DEV)
OUT = R / "results/phase4/posteriors/dev"; OUT.mkdir(parents=True, exist_ok=True)
np.savez_compressed(OUT / "posteriors_dev.npz", patient_id=ids, param_names=np.array(names),
                    samples_unit_off=S_unit["off"], samples_unit_on=S_unit["on"],
                    samples_phys_off=S_phys["off"], samples_phys_on=S_phys["on"], meta=json.dumps(meta))
pv.write_json(OUT / "posteriors_dev.json", meta)
(R / "results/phase4/logs").mkdir(parents=True, exist_ok=True)
log += ["", f"invalid or outside-prior posteriors: {n_bad}", f"wall {time.time() - t0:.1f} s"]
(R / "results/phase4/logs/inference_log.txt").write_text("\n".join(log) + "\n")

# ---------------- Fig 3A: example posteriors (first dev patient by ID)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.size": 9, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
k = int(np.argsort(ids)[0]); OFFC, ONC = "#d55e00", "#0072b2"
tru = {"off": prior.to_unit(D["theta_off"][k:k + 1].astype(float))[0], "on": prior.to_unit(D["theta_on"][k:k + 1].astype(float))[0]}
fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.3), sharex=True)
bins = np.linspace(0, 1, 31)
for j, ax in enumerate(axes.ravel()):
    ax.hist(S_unit["off"][k, :, j], bins=bins, density=True, histtype="stepfilled", color=OFFC, alpha=0.35, label="Posterior OFF")
    ax.hist(S_unit["on"][k, :, j], bins=bins, density=True, histtype="step", color=ONC, lw=1.2, label="Posterior ON")
    ax.axvline(tru["off"][j], color=OFFC, lw=1.2, ls="--", label="True value OFF")
    if names[j] == "pd":
        ax.axvline(tru["on"][j], color=ONC, lw=1.2, ls="--", label="True value ON")
    ax.axhline(1.0, color="#999999", lw=0.8, ls=":", label="Prior (uniform)")
    ax.set_title(names[j]); ax.set_yticks([]); ax.set_xticks([0, 0.5, 1])
for ax in axes[1]:
    ax.set_xlabel("Prior unit scale")
h, l = axes[0, 0].get_legend_handles_labels()
fig.tight_layout()
fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.99))
fig.suptitle(f"Example posteriors, development patient {ids[k]} (1,000 samples; ON differs from OFF only in pd)",
             x=0.01, y=1.10, ha="left", fontsize=9)
FIG = R / "results/phase4/figures"; FIG.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(FIG / f"example_posteriors.{ext}")
plt.close(fig)

for st in ("off", "on"):
    print(f"{st.upper():3s}: {int(valid[st].sum())}/{len(ids)} valid posteriors, {int(inside[st].sum())}/{len(ids)} with every sample inside the prior")
print(f"median posterior SD (unit scale, OFF): " + ", ".join(f"{n} {v:.3f}" for n, v in zip(names, np.median(S_unit['off'].std(1), 0))))
print(f"Fig 3A example patient: {ids[k]}")
print("STEP 4.1 PASS" if PASS else "STEP 4.1 FAIL")

"""Step 2.1 revision (after step 2.4 stage 1 FAIL): trim the prior where it produces non-physiological rates.

Execution Plan 2.4: "If it fails: go back to 2.1" (the prior is too wide or unphysical). Rule fixed before
this script runs (CHANGE_LOG):
  data         the 1,000 stage-1 bank items of prior v1 (data/p2_sim_bank/bank_v1.zarr, valid flags)
  moves        one-sided cuts in the unit cube of prior v1 (log scale for gains), in multiples of 0.05, one
               parameter side per step. At each step every allowed cut is scored by a one-sided binomial test:
               are the items it removes invalid more often than the current invalid rate? The cut with the
               smallest p is applied if p < 0.01 (evidence, not noise, decides each cut)
  caps         <= 0.30 of the unit range per side; source value stays inside; the patient population stays
               inside (pd keeps [0.18, 1.0]; noise_sd keeps [0.3, 1.5])
  stop         estimated invalid rate <= 0.010, or no allowed cut
  output       configs/phase2_prior.yaml (version 2), configs/phase2_prior_v1.yaml (copy of v1),
               results/phase2/metrics/prior_revision.json
usage: python scripts/p2_1b_prior_revision.py [BANK] [OUT_CONFIG]
"""
import json
import pathlib
import shutil
import sys

import numpy as np
import yaml
import zarr
from scipy.stats import binom

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.cohort.prior import Prior  # noqa: E402

DEV = "--dev" in sys.argv
argv = [a for a in sys.argv[1:] if a != "--dev"]
pv.verify_locked(0); pv.verify_locked(1)
pv.git_hash(require_clean=not DEV)
BANK = argv[0] if argv else str(pv.ROOT / "data/p2_sim_bank/bank_v1.zarr")
OUT = pathlib.Path(argv[1]) if len(argv) > 1 else pv.ROOT / "configs/phase2_prior.yaml"
V1 = pv.ROOT / "configs/phase2_prior.yaml"
STEP, CAP, TARGET, ALPHA = 0.05, 0.30, 0.010, 0.01

pr = Prior(V1)
if pr.cfg.get("version") != 1:
    sys.exit("configs/phase2_prior.yaml is not version 1: the revision has already been made")
g = zarr.open_group(BANK, mode="r")
done = g["done"][:]
idx = np.flatnonzero(done & (g["stage"][:] == 1))
u = pr.to_unit(g["theta"][:][idx].astype(float)); valid = g["valid"][:][idx]
names = list(pr.names); J = len(names)
src = {"pd": None, "I_stn_bias": 0.0, "I_gpe_app": 3.0}
src_u = np.array([pr.to_unit(np.where(np.arange(J) == j, (src.get(n, 1.0) if src.get(n, 1.0) is not None else 0.5), 1.0))[j]
                  if n != "pd" else 0.5 for j, n in enumerate(names)])
lo_max = np.minimum(src_u, CAP); hi_min = np.maximum(src_u, 1 - CAP)      # bounds may move only this far
lo_max[names.index("pd")] = min(lo_max[names.index("pd")], 0.18); hi_min[names.index("pd")] = 1.0
inoise = names.index("noise_sd")
lo_max[inoise] = min(lo_max[inoise], pr.to_unit(np.full(J, 0.3))[inoise])
hi_min[inoise] = max(hi_min[inoise], pr.to_unit(np.full(J, 1.5))[inoise])

lo_u, hi_u, history = np.zeros(J), np.ones(J), []
while True:
    box = np.all((u >= lo_u) & (u <= hi_u), axis=1)
    rate = float(1 - valid[box].mean())
    if rate <= TARGET:
        break
    best = None
    for j in range(J):
        for side in ("low", "high"):
            for d in np.arange(1, int(round(CAP / STEP)) + 1) * STEP:
                nb = round(lo_u[j] + d, 4) if side == "low" else round(hi_u[j] - d, 4)
                if (side == "low" and nb > lo_max[j] + 1e-9) or (side == "high" and nb < hi_min[j] - 1e-9):
                    break
                rem = box & ((u[:, j] < nb) if side == "low" else (u[:, j] > nb))
                if not rem.any():
                    continue
                k, m = int((~valid[rem]).sum()), int(rem.sum())
                pval = float(binom.sf(k - 1, m, rate))
                if pval < ALPHA and (best is None or pval < best[0]):
                    left = box & ~rem
                    best = (pval, j, side, nb, m, k / m, float(1 - valid[left].mean()))
    if best is None:
        break
    pval, j, side, nb, nrem, prec, new_rate = best
    if side == "low":
        lo_u[j] = nb
    else:
        hi_u[j] = nb
    history.append({"param": names[j], "side": side, "unit_bound": nb, "items_removed": nrem,
                    "removed_invalid_rate": round(prec, 3), "binomial_p": float(f"{pval:.3g}"),
                    "invalid_rate_after": round(new_rate, 4)})
box = np.all((u >= lo_u) & (u <= hi_u), axis=1)
est = float(1 - valid[box].mean())
lo_new, hi_new = pr.from_unit(lo_u), pr.from_unit(hi_u)

cfg = yaml.safe_load(V1.read_text())      # merge keys resolved
cfg["version"] = 2
trimmed = []
for j, n in enumerate(names):
    lo_r, hi_r = round(float(lo_new[j]), 3), round(float(hi_new[j]), 3)
    if lo_u[j] > 0 or hi_u[j] < 1:
        trimmed.append(n)
        cfg["prior"][n]["justification"] += (
            f" Revised in step 2.1b (prior v2): trimmed from [{pr.lo[j]:g}, {pr.hi[j]:g}] to [{lo_r:g}, {hi_r:g}], "
            "removing a region where stage-1 bank draws gave non-physiological firing rates "
            "(results/phase2/metrics/prior_revision.json).")
        cfg["prior"][n]["low"], cfg["prior"][n]["high"] = lo_r, hi_r
header = ("# Phase 2 prior, VERSION 2 (step 2.1b revision after step 2.4 stage-1 FAIL; CHANGE_LOG).\n"
          "# Version 1 is kept in configs/phase2_prior_v1.yaml. Parameter order = simulator PARAM_NAMES.\n"
          "# Gains are multiplicative scales on the source conductances (Kumaravelu et al. 2016). Table 1.\n")
if not DEV:
    shutil.copy(V1, pv.ROOT / "configs/phase2_prior_v1.yaml")
OUT.write_text(header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, width=120))

pr2 = Prior(OUT)
pop_off, pop_on = Prior(V1).sample_population(100_000, np.random.default_rng(99))
outside = float(1 - (pr2.in_support(pop_off) & pr2.in_support(pop_on)).mean())
rep = {"rule": {"step_unit": STEP, "cap_unit": CAP, "target_invalid": TARGET, "alpha": ALPHA, "test": "one-sided binomial, removed items vs current invalid rate"},
       "items_used": int(len(idx)), "invalid_rate_v1": float(1 - valid.mean()),
       "estimated_invalid_rate_v2": round(est, 4), "items_inside_v2": int(box.sum()),
       "prior_v1_unit_volume_kept": round(float(np.prod(hi_u - lo_u)), 4),
       "v1_population_draws_outside_v2": round(outside, 4),
       "trimmed": trimmed, "history": history,
       "bounds": {n: {"v1": [float(pr.lo[j]), float(pr.hi[j])], "v2": [float(pr2.lo[j]), float(pr2.hi[j])]}
                  for j, n in enumerate(names)}}
res = (pathlib.Path("/tmp") if DEV else pv.ROOT / "results/phase2/metrics") / "prior_revision.json"
pv.write_json(res, rep)
for h in history:
    print(f"  cut {h['param']:11s} {h['side']:4s} -> unit {h['unit_bound']:.2f}: removed {h['items_removed']:3d} "
          f"(invalid {h['removed_invalid_rate']:.2f}, p {h['binomial_p']:.1e}); invalid left {h['invalid_rate_after']:.4f}")
for n in trimmed:
    print(f"  {n:11s} v1 {rep['bounds'][n]['v1']} -> v2 {rep['bounds'][n]['v2']}")
print(f"estimated invalid rate: v1 {rep['invalid_rate_v1']:.3f} -> v2 {est:.4f} ({int(box.sum())} items inside); "
      f"unit volume kept {rep['prior_v1_unit_volume_kept']}; v1-population draws outside v2 {outside:.4f}")
print("PRIOR REVISION", "DONE" if history else "NO CUT ALLOWED")

"""Supplementary (Step 6.2c): how much a personalised fixed amplitude could gain over continuous 0.15 on dev.
Uses the saved Phase 5 step 5.3 simulations only (no new simulation): 50 dev patients x 3 episodes x 30 s at fixed
amplitudes 0.05-1.0. Each patient's best amplitude is chosen on episodes 0-1 and scored on held-out episode 2
(avoids picking noise); compared paired with 0.15 on the same episode. Not an official result."""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

R = pv.ROOT; B = R / "data/p5_baselines"
AMP1 = {0: 0.25, 1: 0.5, 2: 0.75, 3: 1.0}; AMP2 = {0: 0.05, 1: 0.1, 2: 0.15, 3: 0.2}
ret = {}                                                   # (A, patient, episode) -> return
for pat, amp in (("batch_*.npz", AMP1), ("ext_batch_*.npz", AMP2)):
    for f in sorted(B.glob(pat)):
        z = np.load(f)
        for (s, p, e), r in zip(z["jobs"], z["ret"]):
            if int(s) in amp:
                ret[(amp[int(s)], int(p), int(e))] = float(r)
As = sorted({k[0] for k in ret}); P = sorted({k[1] for k in ret})
M = np.array([[[ret[(a, p, e)] for e in range(3)] for a in As] for p in P])   # patient x amplitude x episode
i15 = As.index(0.15)
pick = M[:, :, :2].mean(2).argmax(1)
held_best = M[np.arange(len(P)), pick, 2]; held_15 = M[:, i15, 2]; gain = held_best - held_15
from scipy.stats import wilcoxon  # noqa: E402
p = float(wilcoxon(held_best, held_15).pvalue) if np.any(gain) else 1.0
best_all = np.array(As)[M.mean(2).argmax(1)]
out = {"amplitudes": As, "chosen_amplitude_counts": {str(a): int((np.array(As)[pick] == a).sum()) for a in As},
       "heldout_mean_return_personalised": float(held_best.mean()), "heldout_mean_return_015": float(held_15.mean()),
       "mean_gain": float(gain.mean()), "median_gain": float(np.median(gain)),
       "gain_pct_of_015": float(100 * gain.mean() / abs(held_15.mean())), "wilcoxon_p": p,
       "patients_better": int((gain > 0).sum()), "n": len(P),
       "best_amplitude_all3_counts": {str(a): int((best_all == a).sum()) for a in As},
       "mean_return_by_amplitude": {str(a): float(M[:, j].mean()) for j, a in enumerate(As)}}
pv.write_json(R / "results/phase6/metrics/personalization_headroom.json", out)
print("mean return by amplitude:", {k: round(v, 1) for k, v in out["mean_return_by_amplitude"].items()})
print("chosen amplitude per patient (episodes 0-1):", out["chosen_amplitude_counts"])
print(f"held-out episode: personalised {out['heldout_mean_return_personalised']:.1f} vs 0.15 {out['heldout_mean_return_015']:.1f}; "
      f"gain {out['mean_gain']:.2f} ({out['gain_pct_of_015']:.1f} %), better in {out['patients_better']}/{out['n']}, Wilcoxon p {p:.3g}")

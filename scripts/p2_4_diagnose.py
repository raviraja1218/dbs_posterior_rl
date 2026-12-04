"""Step 2.4 stage-1 failure diagnosis (read-only): which populations go out of range, and where in the prior."""
import json, pathlib, sys
import numpy as np, zarr
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.cohort.prior import Prior  # noqa: E402

BANK = sys.argv[1] if len(sys.argv) > 1 else str(pv.ROOT / "data/p2_sim_bank/bank_v1.zarr")
g = zarr.open_group(BANK, mode="r")
done = g["done"][:]; idx = np.flatnonzero(done)
th, r, val = g["theta"][:][idx], g["rates"][:][idx], g["valid"][:][idx]
POPS = list(g.attrs["pop_names"]); names = list(g.attrs["param_names"])
REF = json.loads((pv.ROOT / "configs/phase1_reference_rates.json").read_text())["states"]
lo = np.array([0.0 if max(REF["healthy"][p]["mean"], REF["pd"][p]["mean"]) < 1 else 0.5 * min(REF["healthy"][p]["mean"], REF["pd"][p]["mean"]) for p in POPS])
hi = np.array([5.0 if max(REF["healthy"][p]["mean"], REF["pd"][p]["mean"]) < 1 else 1.5 * max(REF["healthy"][p]["mean"], REF["pd"][p]["mean"]) for p in POPS])
print(f"items {len(idx)}, valid {val.mean():.3f}, invalid {int((~val).sum())}")
print("out of range per population  (n_low / n_high):")
for i, p in enumerate(POPS):
    print(f"  {p:4s} range {lo[i]:5.1f}-{hi[i]:5.1f}: low {int((r[:, i] < lo[i]).sum()):3d}  high {int((r[:, i] > hi[i]).sum()):3d}")
print("invalid rate by parameter quintile (Q1 ... Q5):")
for j, n in enumerate(names):
    qs = np.quantile(th[:, j], [0, .2, .4, .6, .8, 1])
    b = np.clip(np.searchsorted(qs, th[:, j], side="right") - 1, 0, 4)
    rates_ = [1 - val[b == k].mean() for k in range(5)]
    print(f"  {n:11s} " + "  ".join(f"{x:.3f}" for x in rates_) + f"   edges {np.round(qs, 2).tolist()}")
pr = Prior(); pop, _ = pr.sample_population(200_000, np.random.default_rng(999))
print("candidate one-sided trims (invalid rate left | prior mass kept | population mass cut):")
for j, n in enumerate(names):
    for q in (0.05, 0.10, 0.20):
        for side in ("low", "high"):
            cut = np.quantile(th[:, j], q if side == "low" else 1 - q)
            keep = th[:, j] >= cut if side == "low" else th[:, j] <= cut
            popcut = float(np.mean(pop[:, j] < cut) if side == "low" else np.mean(pop[:, j] > cut))
            left = 1 - val[keep].mean()
            if left <= 0.02:
                print(f"  {n:11s} {side:4s} {q:.0%} at {cut:7.3f}: invalid {left:.3f} | kept {keep.mean():.2f} | population cut {popcut:.4f}")
pil = np.load(pv.ROOT / "data/p2_pilot_100/pilot.npz")
print(f"pilot: {int((pil['finite'] & pil['physiological']).sum())}/100 valid")

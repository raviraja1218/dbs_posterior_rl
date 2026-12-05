"""Step 4.5: posteriors for the 150 test patients (recordings only) and compact summaries for all 200 patients.

Definitions (CHANGE_LOG step 4.5, written before the run):
  input      test_L_off / test_L_on in data/p3_features/cohort_features.npz (computed in Phase 3 from
             test_SEALED/recordings only). The sealed truth files (truth_SEALED.json, clean_SEALED.npz) are never
             loaded or parsed; their SHA-256 is compared with results/phase2/logs/sealing.txt before and after.
  estimator  the plan's posterior: locked results/phase3/models/npe_final.pt, 1,000 samples per patient and state,
             torch seed 105 (same call as step 4.1)
  summary    per patient and state: posterior mean and log-SD of each of the 10 parameters in unit space, in the
             simulator's PARAM_NAMES order -> fixed-length vector of 20 (10 means, then 10 log-SDs): the RL input.
             Dev patients use the step 4.1 posteriors (unchanged).
  supplementary  the same summaries after the step 4.3 recalibration (s_k from recalibration.json), written to a
             separate file, never used as the official RL input.
  targets    every test posterior valid and inside the prior; sealed checksums unchanged and equal to sealing.txt;
             forward check: every summary vector has length 20, is finite, and its order equals PARAM_NAMES.
Outputs: results/phase4/posteriors/test/posteriors_test.npz (+ .json), results/phase4/tables/posterior_summaries.csv,
         results/phase4/posteriors/posterior_summaries.npz, results/phase4/tables/posterior_summaries_recal_supplementary.csv,
         results/phase4/logs/seal_check_4_5.txt
"""
import csv
import json
import pathlib
import re
import stat
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402
from dbsrl.cohort.prior import Prior  # noqa: E402
from dbsrl.simulator.network import PARAM_NAMES  # noqa: E402
import dbsrl.inference  # noqa: E402,F401

DEV = "--dev" in sys.argv
for ph in (0, 1, 2, 3):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
R = pv.ROOT
row = [l.strip() for l in (R / "PREREGISTRATION.md").read_text().splitlines() if re.match(r"\|\s*4\.5\s*\|", l.strip())]
print("PREREGISTRATION row 4.5:", row[0] if row else "(none found)")

# ---- seal check (before): hash only, never load
seal_ref = {}
for l in (R / "results/phase2/logs/sealing.txt").read_text().splitlines():
    m = re.match(r"^([0-9a-f]{64})\s+(\S+)$", l.strip())
    if m:
        seal_ref[m.group(2)] = m.group(1)
assert seal_ref, "no checksums found in sealing.txt"
def seal_state():
    return {p: (pv.sha256(R / p), stat.S_IMODE((R / p).stat().st_mode)) for p in seal_ref}
before = seal_state()
assert all(before[p][0] == seal_ref[p] for p in seal_ref), "sealed files differ from sealing.txt BEFORE step 4.5"

prior = Prior(); names = list(prior.names)
assert tuple(names) == tuple(PARAM_NAMES), "prior order differs from simulator PARAM_NAMES"
dev = "cuda" if torch.cuda.is_available() else "cpu"
M = torch.load(R / "results/phase3/models/npe_final.pt", map_location=dev, weights_only=False)
post = M["posterior"]
C = np.load(R / "data/p3_features/cohort_features.npz")
tids = np.array([str(i) for i in C["test_ids"]])
N_S = 1000
t0 = time.time(); torch.manual_seed(105)
S_unit, S_phys, n_bad = {}, {}, 0
for st in ("off", "on"):
    x = torch.tensor(C[f"test_L_{st}"], dtype=torch.float32, device=dev)
    parts = []
    for b in range(0, len(x), 50):                                                  # batches of 50 patients
        parts.append(post.sample_batched((N_S,), x=x[b:b + 50], show_progress_bars=False).cpu().numpy().transpose(1, 0, 2))
    s = np.concatenate(parts)
    phys = prior.from_unit(s.reshape(-1, 10)).reshape(s.shape)
    ok = np.isfinite(s).all((1, 2)) & ((s >= 0) & (s <= 1)).all((1, 2)) & \
        prior.in_support(phys.reshape(-1, 10)).reshape(s.shape[:2]).all(1)
    n_bad += int((~ok).sum())
    S_unit[st], S_phys[st] = s.astype(np.float32), phys.astype(np.float32)
meta = pv.provenance_record("configs/phase2_prior.yaml", seed=105, params={},
                            extra={"step": "4.5", "estimator": M["model"], "samples": N_S,
                                   "input": "test_L_off/test_L_on (cohort_features.npz)", "sealed_files_loaded": False},
                            require_clean=not DEV)
OUT = R / "results/phase4/posteriors/test"; OUT.mkdir(parents=True, exist_ok=True)
np.savez_compressed(OUT / "posteriors_test.npz", patient_id=tids, param_names=np.array(names),
                    samples_unit_off=S_unit["off"], samples_unit_on=S_unit["on"],
                    samples_phys_off=S_phys["off"], samples_phys_on=S_phys["on"], meta=json.dumps(meta))
pv.write_json(OUT / "posteriors_test.json", meta)

# ---- compact summaries for all patients (dev from step 4.1, test from here)
Pd = np.load(R / "results/phase4/posteriors/dev/posteriors_dev.npz")
dids = np.array([str(i) for i in Pd["patient_id"]])
assert list(Pd["param_names"]) == names
def summ(u):                                                                         # (n, S, 10) -> (n, 20)
    return np.concatenate([u.mean(1), np.log(u.std(1))], axis=1)
blocks = [("dev", dids, {st: Pd[f"samples_unit_{st}"].astype(np.float64) for st in ("off", "on")}),
          ("test", tids, {st: S_unit[st].astype(np.float64) for st in ("off", "on")})]
cols = [f"mean_{n}" for n in names] + [f"logsd_{n}" for n in names]
rec = json.loads((R / "results/phase4/metrics/recalibration.json").read_text())
s_k = np.array(rec["s"], float); assert rec["param_names"] == names
def write(path, recal):
    rows, arr, pid = [], [], []
    for split, ids, U in blocks:
        for st in ("off", "on"):
            u = U[st]
            if recal:
                m = np.median(u, axis=1, keepdims=True); u = np.clip(m + s_k * (u - m), 0, 1)
            v = summ(u)
            for i, p in enumerate(ids):
                rows.append({"patient_id": p, "split": split, "state": st.upper(), **dict(zip(cols, v[i].tolist()))})
            arr.append(v); pid += [f"{p}_{st.upper()}" for p in ids]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows, np.concatenate(arr), pid
T_ = R / "results/phase4/tables"
rows, V, pid = write(T_ / "posterior_summaries.csv", recal=False)
np.savez_compressed(R / "results/phase4/posteriors/posterior_summaries.npz", vectors=V.astype(np.float32),
                    key=np.array(pid), columns=np.array(cols), param_names=np.array(names), meta=json.dumps(meta))
write(T_ / "posterior_summaries_recal_supplementary.csv", recal=True)

# ---- forward check: load as the RL policy will
L = list(csv.DictReader((T_ / "posterior_summaries.csv").read_text().splitlines()))
hdr = list(L[0].keys())[3:]
fw_order = hdr == [f"mean_{n}" for n in PARAM_NAMES] + [f"logsd_{n}" for n in PARAM_NAMES]
vecs = np.array([[float(r[c]) for c in hdr] for r in L])
fw_len, fw_finite = vecs.shape[1] == 20, bool(np.isfinite(vecs).all())
n_pat = {sp: len({r["patient_id"] for r in L if r["split"] == sp}) for sp in ("dev", "test")}
fw_rows = len(L) == 2 * (n_pat["dev"] + n_pat["test"])

# ---- seal check (after)
after = seal_state()
seal_ok = after == before and all(after[p][0] == seal_ref[p] for p in seal_ref)
lines = [f"Step 4.5 seal check ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}); files hashed, never loaded"]
for p in seal_ref:
    lines.append(f"{p}: sealing.txt {seal_ref[p]} | before {before[p][0]} mode {oct(before[p][1])} | "
                 f"after {after[p][0]} mode {oct(after[p][1])}")
lines.append(f"unchanged: {seal_ok}")
(R / "results/phase4/logs/seal_check_4_5.txt").write_text("\n".join(lines) + "\n")

PASS = n_bad == 0 and seal_ok and fw_len and fw_finite and fw_order and fw_rows
print(f"test posteriors: {len(tids)} patients x OFF/ON x {N_S} samples, invalid or outside prior: {n_bad} ({time.time() - t0:.0f} s)")
print(f"summaries: dev {n_pat['dev']} + test {n_pat['test']} patients x 2 states = {len(L)} vectors")
print(f"forward check: length 20 {fw_len}; all finite {fw_finite}; order = PARAM_NAMES {fw_order}; rows complete {fw_rows}")
print(f"sealed files unchanged (sha256 + mode, = sealing.txt): {seal_ok}")
print(f"median posterior SD, test OFF (unit): " + ", ".join(f"{n} {v:.3f}" for n, v in zip(names, np.median(S_unit['off'].std(1), 0))))
print("STEP 4.5 PASS" if PASS else "STEP 4.5 FAIL")

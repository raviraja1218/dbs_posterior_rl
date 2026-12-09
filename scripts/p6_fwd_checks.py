"""Phase 6 forward checks (Execution Plan): definitions written to CHANGE_LOG before the run.

F1 frozen policies usable on a test patient: in a FRESH Python process (subprocess), load every frozen policy (final.pt:
   nominal, prior_rand, post_cond x 3 seeds; post_rand x 3 seeds x 10 patients) and run one 30 s episode each in the
   spiking environment built from the FIRST test patient's posterior summary only (parameters = posterior mean in unit
   space mapped to physical; post_cond also receives the 20-number OFF summary as input). Never a sealed truth.
   Networks 41,000,000 + i, episode seed 41,100,000. PASS if every policy loads, input width matches (13 / 33), no
   failed episode, all observations, actions and rewards finite, actions within [0, 1].
F2 frozen files unchanged since selection: SHA-256 of every final.pt equals tables/checkpoint_selection.csv.
F3 sealed truth files unchanged (SHA-256 vs results/phase2/logs/sealing.txt; hashed, never loaded).
Output: results/phase6/metrics/forward_checks.json"""
import csv
import json
import os
import pathlib
import re
import subprocess
import sys
import traceback

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

DEV = "--dev" in sys.argv
R = pv.ROOT
MOD = R / "results/phase6/models"
TMP = pathlib.Path("/tmp/p6_fwd"); TMP.mkdir(exist_ok=True)
SEL = list(csv.DictReader(open(R / "results/phase6/tables/checkpoint_selection.csv")))


def fpath(r):
    return MOD / r["policy"] / f"seed{r['seed']}" / (r["patient_id"] if r["policy"] == "post_rand" else "") / "final.pt"


def f1():
    import torch
    import torch.nn as nn
    from dbsrl.cohort.prior import Prior
    from dbsrl.control.env_core import BatchedDBSEnv
    from dbsrl.control.env_spiking import SpikingBackend
    from dbsrl.rl.td3 import mlp
    KW = dict(burn_s=0.1, calib_s=1.0) if DEV else {}
    T = 5 if DEV else 300
    Z = np.load(R / "results/phase4/posteriors/posterior_summaries.npz"); keys = [str(k) for k in Z["key"]]
    tid = str(np.load(R / "data/p3_features/cohort_features.npz")["test_ids"][0])
    v = Z["vectors"][keys.index(f"{tid}_OFF")].astype(np.float32)
    phys = Prior().from_unit(np.clip(v[None, :10], 0, 1)).astype(np.float32)
    B = len(SEL)
    dev = yaml.safe_load((R / "configs/phase1_sim.yaml").read_text())["device"]
    be = SpikingBackend(); be.set_network_seeds(41_000_000 + np.arange(B))
    env = BatchedDBSEnv(be, np.repeat(phys, B, 0), dev, 12.0, episode_steps=T, context=np.repeat(v[None], B, 0), **KW)
    o, _ = env.reset(41_100_000)
    actors = []
    for r in SEL:
        ck = torch.load(fpath(r), map_location="cpu", weights_only=False)
        a = mlp(ck["obs_dim"], 1, tuple(ck["hidden"]), nn.Tanh()); a.load_state_dict(ck["actor"]); a.eval()
        actors.append((a, ck["obs_dim"]))
    widths_ok = all(w == (33 if r["policy"] == "post_cond" else 13) for (_, w), r in zip(actors, SEL))
    fin = bool(np.isfinite(o).all()); in_range = True; ret = np.zeros(B)
    for _ in range(T):
        with torch.no_grad():
            act = np.array([(a(torch.as_tensor(o[i:i + 1, :w])).numpy()[0, 0] + 1) / 2 for i, (a, w) in enumerate(actors)])
        in_range &= bool(((act >= 0) & (act <= 1)).all()); fin &= bool(np.isfinite(act).all())
        o, rw, te, tr, inf = env.step(act); ret += rw
        fin &= bool(np.isfinite(o).all() and np.isfinite(rw).all())
    out = {"test_patient": tid, "policies": B, "widths_ok": widths_ok, "finite": fin, "actions_in_range": in_range,
           "failed": int(inf["failed"].sum()),
           "mean_return_by_policy": {p: float(np.mean([ret[i] for i, r in enumerate(SEL) if r["policy"] == p]))
                                     for p in ("nominal", "prior_rand", "post_cond", "post_rand")}}
    (TMP / "f1.json").write_text(json.dumps(out))


if "--part" in sys.argv:
    try:
        f1()
    except Exception:                                            # noqa: BLE001
        traceback.print_exc(); sys.exit(3)
    sys.exit(0)

for ph in range(6):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
(TMP / "f1.json").unlink(missing_ok=True)
rc = 1
for att in (1, 2, 3):
    rc = subprocess.run([sys.executable, "-u", "-X", "faulthandler", "-W", "ignore", __file__, "--part"] + (["--dev"] if DEV else []),
                        env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}).returncode
    if rc == 0:
        break
f1r = json.loads((TMP / "f1.json").read_text()) if (TMP / "f1.json").exists() else {}
F1 = bool(rc == 0 and f1r and f1r["widths_ok"] and f1r["finite"] and f1r["actions_in_range"] and f1r["failed"] == 0)
print(f"F1 all {f1r.get('policies')} frozen policies, fresh process, one episode on test patient {f1r.get('test_patient')} "
      f"(summary only): widths {f1r.get('widths_ok')}, finite {f1r.get('finite')}, actions in [0,1] {f1r.get('actions_in_range')}, "
      f"failed {f1r.get('failed')} -> {'PASS' if F1 else 'FAIL'}")
print("   mean return by policy: " + ", ".join(f"{k} {v:.1f}" for k, v in f1r.get("mean_return_by_policy", {}).items()))
bad = [str(fpath(r)) for r in SEL if pv.sha256(fpath(r)) != r["sha256"]]
F2 = not bad
print(f"F2 frozen files unchanged since selection ({len(SEL)} files): {'PASS' if F2 else 'FAIL ' + str(bad)}")
ref = {}
for l in (R / "results/phase2/logs/sealing.txt").read_text().splitlines():
    m = re.match(r"^([0-9a-f]{64})\s+(\S+)$", l.strip())
    if m:
        ref[m.group(2)] = m.group(1)
F3 = bool(ref) and all(pv.sha256(R / p) == h for p, h in ref.items())
print(f"F3 sealed files unchanged ({len(ref)} files): {'PASS' if F3 else 'FAIL'}")
PASS = F1 and F2 and F3
pv.write_json(R / "results/phase6/metrics/forward_checks.json",
              {"F1": {**f1r, "returncode": rc, "PASS": F1}, "F2": {"files": len(SEL), "changed": bad, "PASS": F2},
               "F3": {"files": len(ref), "PASS": F3}, "PASS": PASS,
               "provenance": pv.provenance_record("configs/phase6_td3.yaml", seed=0, params={}, extra={"step": "6 forward"},
                                                  require_clean=not DEV)})
print("PHASE 6 FORWARD CHECKS PASS" if PASS else "PHASE 6 FORWARD CHECKS FAIL")

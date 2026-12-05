"""Step 5.5: confirm the pre-registered reward weights on dev patients and freeze reward and controller settings.

PREREGISTRATION Sec. 5: "Main lambda = 0.5, mu = 0.1 [D]; ablation lambda values {0.25, 0.5, 1.0} [D]. Step 5.5 only
confirms on dev patients that these weights do not produce degenerate policies (always off or always maximum); if
they do, the change and reason go to CHANGE_LOG before Phase 6."
Definitions (CHANGE_LOG step 5.5, written before the run; no new simulation):
  data       the 186 tuned settings of step 5.3 (50 dev patients x 3 x 30 s each; tables/baseline_tuning.csv) and the
             no-stimulation runs of step 5.4 (tables/baseline_dev_scores.csv).
  return     per setting, mean episode return under weight lambda: R(lambda) = -300 x (mean Pb + lambda x mean energy +
             mu x mean |delta a|); exact, because the reward is linear in its three terms (checked against the stored
             main-lambda score, |difference| < 1e-6).
  degenerate under a lambda, the best policy is "always off" (no stimulation scores at least as well as the best
             setting) or "always maximum" (the best setting is continuous at A_max = 1.0).
  PASS       main lambda 0.5 not degenerate. The ablation lambdas are reported (a degenerate ablation is a result of
             that ablation, not a reason to change the main weights).
Outputs: configs/phase5_reward.yaml (frozen), results/phase5/metrics/reward_check.json
"""
import csv
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

DEV = "--dev" in sys.argv
for ph in (0, 1, 2, 3, 4):
    pv.verify_locked(ph)
pv.git_hash(require_clean=not DEV)
R = pv.ROOT
T, MU, LAMS, MAIN = (3 if DEV else 300), 0.1, (0.25, 0.5, 1.0), 0.5
rows = list(csv.DictReader((R / "results/phase5/tables/baseline_tuning.csv").read_text().splitlines()))
pb = np.array([float(r["mean_pb"]) for r in rows]); en = np.array([float(r["mean_energy"]) for r in rows])
da = np.array([float(r["mean_abs_action_change"]) for r in rows]); sc = np.array([float(r["score_mean_return"]) for r in rows])
ret = lambda lam: -T * (pb + lam * en + MU * da)
chk = float(np.abs(ret(MAIN) - sc).max())
S = list(csv.DictReader((R / "results/phase5/tables/baseline_dev_scores.csv").read_text().splitlines()))
none_pb = float(np.mean([float(r["mean_pb"]) for r in S if r["controller"] == "none"]))
none_ret = -T * none_pb
out = {}
for lam in LAMS:
    r = ret(lam); b = int(np.argmax(r)); g = rows[b]; prm = json.loads(g["params"])
    always_off = r[b] <= none_ret
    always_max = g["controller"] == "continuous" and abs(prm.get("A", 0) - 1.0) < 1e-9
    cont = [(json.loads(x["params"])["A"], r[i]) for i, x in enumerate(rows) if x["controller"] == "continuous"]
    out[lam] = {"best_setting": int(g["setting"]), "best_controller": g["controller"], "best_params": prm,
                "best_return": float(r[b]), "no_stimulation_return": none_ret, "best_continuous_A": max(cont, key=lambda t: t[1])[0],
                "always_off": bool(always_off), "always_max": bool(always_max), "degenerate": bool(always_off or always_max)}
PASS = chk < 1e-6 and not out[MAIN]["degenerate"]
s1 = json.loads((R / "results/phase5/metrics/env_meanfield.json").read_text())["sigma_ref_meanfield"]
pav = yaml.safe_load((R / "configs/phase5_pavlides_dbs.yaml").read_text()) if (R / "configs/phase5_pavlides_dbs.yaml").exists() else {}
cfg = {"frozen_at": "step 5.5 (Phase 5 lock); no further changes allowed",
       "reward": "r_t = -Pb_t - lambda * E_t - mu * |a_t - a_(t-1)|",
       "lambda_main": MAIN, "mu": MU, "lambda_ablation": list(LAMS),
       "Pb": "mean square of the causal 4th-order Butterworth 13-30 Hz band-passed device signal over the 100 ms step / "
             "patient's no-stimulation baseline (mean over the 2 s calibration after 1 s burn-in)",
       "E": "(a / A_max)^2, continuous 130 Hz DBS at A_max = 1", "action": "a in [0, 1] = fraction of A_max",
       "A_max_uA_cm2": 300.0, "frequency_hz": 130.0, "pulse_ms": 0.3, "step_ms": 100, "train_episode_steps": 100,
       "eval_episode_steps": 300, "burn_s": 1.0, "calib_s": 2.0,
       "observation": "13: log10 Pb last 10 steps (clip +-3), aperiodic exponent, aperiodic offset - calibration offset, "
                      "previous action; + 20-number posterior summary for posterior-conditioned RL",
       "sigma_ref": {"spiking": 12.0, "meanfield_holgado": s1},
       "pavlides_dbs_gain": pav.get("dbs_gain"), "baselines": "configs/phase5_baselines.yaml",
       "code": "src/dbsrl/control/ (env_core, env_spiking, env_meanfield, device_stream, observation, reward, baselines)"}
if not DEV:
    (R / "configs/phase5_reward.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
pv.write_json(R / "results/phase5/metrics/reward_check.json", {"linearity_check_max_abs_diff": chk, "by_lambda": out,
              "PASS": PASS, "provenance": pv.provenance_record("configs/phase5_baselines.yaml", seed=0, params={},
                                                               extra={"step": "5.5"}, require_clean=not DEV)})
print(f"return recomputed from the reward terms vs stored score: max |diff| {chk:.2e}")
print(f"no stimulation: mean return {none_ret:.1f}")
for lam, v in out.items():
    print(f"  lambda {lam}: best {v['best_controller']} {json.dumps(v['best_params'])} return {v['best_return']:.1f}; best continuous "
          f"A {v['best_continuous_A']}; always off {v['always_off']}, always max {v['always_max']} -> "
          f"{'DEGENERATE' if v['degenerate'] else 'not degenerate'}{' (main)' if lam == MAIN else ''}")
print("STEP 5.5 PASS (reward frozen in configs/phase5_reward.yaml)" if PASS else "STEP 5.5 FAIL")

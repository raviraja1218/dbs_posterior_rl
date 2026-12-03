"""Step 1.0 check: locked inputs intact, configs parse, source code fingerprint matches, open items listed.
Writes results/phase1/logs/setup_check.json."""
import json
import pathlib
import sys

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from dbsrl import provenance as pv  # noqa: E402

out = {"phase0_files_verified": pv.verify_locked(0)}

cfg = yaml.safe_load((pv.ROOT / "configs/phase1_sim.yaml").read_text())
prior = yaml.safe_load((pv.ROOT / "configs/phase2_prior_draft.yaml").read_text())
out["config_sha256"] = pv.sha256(pv.ROOT / "configs/phase1_sim.yaml")
out["n_populations"] = len(cfg["populations"])
out["n_synapse_types"] = len(cfg["synapses"])
out["n_discrepancies_recorded"] = len(cfg["discrepancies"])
out["prior_draft_params"] = list(prior["parameters"])

ref = pathlib.Path.home() / "Research/refs/modeldb_206232/simulate_network_model.m"
if ref.exists():
    got = pv.sha256(ref)
    out["source_code_sha256_match"] = got == cfg["meta"]["code_sha256"]
else:
    out["source_code_sha256_match"] = f"source clone not found at {ref}"

rates = cfg["reference"]["firing_rate_ranges_hz"]
out["open_items"] = {
    "firing_rate_ranges_filled": all(v is not None for s in rates.values() for v in s.values()),
    "fI_reference_exists": (pv.ROOT / cfg["reference"]["fI_reference"]).exists(),
}
out["simulator_version"] = pv.simulator_version(require_clean=False)

pv.write_json(pv.ROOT / "results/phase1/logs/setup_check.json", out)
print(json.dumps(out, indent=1))

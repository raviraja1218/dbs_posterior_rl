"""Tests for provenance utilities and guards on the transcribed source configuration."""
import pathlib

import pytest
import yaml

from dbsrl import provenance as pv

CFG = pv.ROOT / "configs/phase1_sim.yaml"


def test_sha256_known_value(tmp_path):
    p = tmp_path / "x.txt"; p.write_bytes(b"abc")
    assert pv.sha256(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_has_provenance():
    rec = dict.fromkeys(pv.REQUIRED_KEYS, 1)
    assert pv.has_provenance(rec)
    rec.pop("seed")
    assert not pv.has_provenance(rec)


def test_verify_locked_detects_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(pv, "ROOT", tmp_path)
    d = tmp_path / "results/phase9"; d.mkdir(parents=True)
    f = tmp_path / "a.txt"; f.write_text("locked")
    (d / "checksums.sha256").write_text(f"{pv.sha256(f)}  a.txt\n")
    assert pv.verify_locked(9) == 1
    f.write_text("changed")
    with pytest.raises(pv.LockError):
        pv.verify_locked(9)


def test_phase0_is_intact():
    assert pv.verify_locked(0) > 0


def test_config_matches_source_spot_values():
    """Guards against accidental edits of values transcribed from ModelDB 206232."""
    c = yaml.safe_load(CFG.read_text())
    P = c["populations"]
    assert c["numerics"]["dt_ms"] == 0.01 and c["numerics"]["n_per_population"] == 10
    assert (P["stn"]["gna"], P["stn"]["gk"], P["stn"]["gL"]) == (49, 57, 15)
    assert (P["gpe"]["gna"], P["gpe"]["gk"], P["gpe"]["Eca"]) == (120, 30, 120)
    assert P["gpi"]["gna"] == P["gpe"]["gna"]                   # GPi shares GPe intrinsics
    assert (P["th"]["gl"], P["th"]["Iapp"]) == (0.05, 1.2)
    assert P["ctx_rs"]["izh"] == {"a": 0.02, "b": 0.2, "c": -65, "d": 8}
    assert c["synapses"]["gpe_to_stn"]["td"] == 4 and c["synapses"]["rs_to_stn_ampa"]["td"] == 5.9
    assert c["dbs"]["amplitude_uA_cm2"] == 300 and c["dbs"]["pulse_width_ms"] == 0.3
    assert c["meta"]["code_commit"].startswith("0addcc04")

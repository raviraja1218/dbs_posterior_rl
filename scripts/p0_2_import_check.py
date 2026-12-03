import importlib, json, sys
mods = ["numpy","scipy","pandas","statsmodels","matplotlib","jax","torch","sbi",
        "fooof","mne","brian2","gymnasium","SALib","hydra","yaml","h5py","zarr","pyarrow","pytest"]
res = {"python": sys.version}
for m in mods:
    try: res[m] = getattr(importlib.import_module(m), "__version__", "imported")
    except Exception as e: res[m] = f"FAIL: {e!r}"
print(json.dumps(res, indent=1))
sys.exit(any(str(v).startswith("FAIL") for v in res.values()))

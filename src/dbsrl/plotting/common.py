"""Shared helpers: locked-file access with a source log, and PLOS export (TIFF LZW + PDF + small PNG preview)."""
import csv
import json
import pathlib

import numpy as np

from dbsrl import provenance as pv

ROOT = pv.ROOT


class Ctx:
    """Reads only locked files; records every file read with its SHA-256 (figures_log)."""

    def __init__(self, phases):
        for ph in phases:
            pv.verify_locked(ph)
        self.phases, self.sources, self.unlisted = list(phases), {}, []

    def path(self, rel):
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(rel)
        if rel not in self.sources:
            self.sources[rel] = pv.sha256(p)
        return p

    def data(self, rel, phase):
        """A file under data/. Checked against results/phase<phase>/data_checksums.sha256 (or that phase's
        checksums.sha256). Phases locked before data checksums existed (0-1) leave the file unlisted: allowed, and
        recorded as such in the figures log (CHANGE_LOG 9.1)."""
        p = self.path(rel)
        want = {}
        for lst in (ROOT / f"results/phase{phase}/data_checksums.sha256", ROOT / f"results/phase{phase}/checksums.sha256"):
            if lst.exists():
                for l in lst.read_text().splitlines():
                    if l.strip():
                        d, f = l.split(maxsplit=1); want[f.lstrip("*").strip()] = d
        if rel in want:
            if want[rel] != self.sources[rel]:
                raise RuntimeError(f"{rel}: changed since the phase {phase} lock")
        elif phase >= 2:
            raise RuntimeError(f"{rel}: not in the phase {phase} checksum listings")
        else:
            self.unlisted.append(rel)
        return np.load(p, allow_pickle=False)

    def csv(self, rel):
        return list(csv.DictReader(open(self.path(rel))))

    def json(self, rel):
        return json.loads(self.path(rel).read_text())

    def npz(self, rel):
        return np.load(self.path(rel), allow_pickle=False)


def export(fig, name, supp=False, dpi=600):
    from .style import W2, HMAX
    w, h = fig.get_size_inches()
    assert w <= W2 + 1e-6 and h <= HMAX + 1e-6, f"{name}: {w:.2f} x {h:.2f} in exceeds PLOS limits"
    out = ROOT / "paper/figures" / ("supp" if supp else "")
    (out / "preview").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.tif", dpi=dpi, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(out / "preview" / f"{name}.png", dpi=150)
    return {"name": name, "width_in": round(float(w), 3), "height_in": round(float(h), 3), "dpi": dpi,
            "files": [str((out / f"{name}.{e}").relative_to(ROOT)) for e in ("pdf", "tif")]}

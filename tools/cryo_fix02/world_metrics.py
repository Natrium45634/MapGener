"""CRYO-FIX-02 package: per-world metrics of a generated project (before / after).

Usage: python tools/cryo_fix02/world_metrics.py PROJECT.pkl LABEL OUT_DIR [CELL ...]

Writes OUT_DIR/LABEL_metrics.json (cryo summary, vertical validator, consumers, firn
reservoirs, window edge, handoff), OUT_DIR/LABEL_vertical_rows.csv (every violated cell) and
OUT_DIR/LABEL_thickness_contract.csv (IceSupport contract of the given cells, of the five
thickest body cells and of five partial cells, with the datum of the Earth stage). Works on
worlds built before the fix as well (missing keys are reported as absent, never as zero).
"""

from __future__ import annotations

import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from hexworld.cryo import vertical as VV
from hexworld.cryo.stage import canonical
from hexworld.cryo.support import IceSupport

ABSENT = "absent"


def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return ABSENT
        d = d[k]
    return d


def _flat(layers, k):
    return None if layers is None or k not in layers else np.asarray(layers[k]).ravel()


def consumers(p) -> dict:
    """What each physical consumer read in this world (from its own published summary)."""
    es = (p.earth.summary or {}) if getattr(p, "earth", None) is not None else {}
    bs = (p.biomes.summary or {}) if getattr(p, "biomes", None) is not None else {}
    vs = (p.volcanism.summary or {}) if getattr(p, "volcanism", None) is not None else {}
    out = {
        "earth.ice.load_basis": _get(es, "ice", "load_basis"),
        "earth.ice.sea_level_equivalent_basis": _get(es, "ice", "sea_level_equivalent_basis"),
        "earth.ice.ice_hexes_basis": _get(es, "ice", "ice_hexes_basis"),
        "earth.ice.unsupported_mass_kg": _get(es, "ice", "unsupported_mass_kg"),
        "earth.ice.datum": _get(es, "ice", "datum"),
        "earth.subglacial_lakes": _get(es, "subglacial_lakes"),
        "biomes.volcanic_new_lakes": _get(bs, "volcanic_new_lakes"),
        "volcanism.subglacial_ice_dependency": _get(vs, "subglacial_ice_dependency"),
        "volcanism.subglacial_ice_contact": _get(vs, "subglacial_ice_contact"),
    }
    for name in ("weather", "weather_year", "climate_year"):
        st = getattr(p, name, None)
        if st is not None and isinstance(getattr(st, "summary", None), dict):
            out[f"{name}.glacier_support"] = st.summary.get("glacier_support", ABSENT)
            out[f"{name}.glacier_body_area_km2"] = st.summary.get("glacier_body_area_km2", ABSENT)
    mi = getattr(p, "minerals", None)
    envs = {}
    for attr in ("deposits", "occurrences", "secondary"):
        for d in getattr(mi, attr, None) or []:
            e = d.get("environment") if isinstance(d, dict) else getattr(d, "environment", None)
            if e is not None:
                envs[e] = envs.get(e, 0) + 1
    out["minerals.environments"] = envs or ABSENT
    return out


def firn_reservoirs(C, A) -> dict:
    if C is None:
        return {}
    g = lambda k: _flat(C, k)  # noqa: E731
    out = {}
    for k in ("firn_on_body_kg", "standalone_firn_kg", "firn_unknown_area_kg", "ice_mass_kg"):
        v = g(f"cryo_{k}")
        out[k] = ABSENT if v is None else float(np.nansum(v))
    for k in ("relic_firn_fraction_cell", "standalone_firn_fraction_cell",
              "perennial_snow_fraction_cell", "body_fraction_cell"):  # fmt: skip
        v = g(f"cryo_{k}")
        out[k.replace("fraction_cell", "area_km2")] = (
            ABSENT if v is None else float(np.nansum(np.nan_to_num(v) * A) / 1e6)
        )
    return out


def contract_rows(p, sup, cells):
    E = p.earth.layers if getattr(p, "earth", None) is not None else {}
    H = p.hydro.layers
    sl = float(getattr(p.hydro, "sea_level_m", 0.0) or 0.0)
    rows = []
    for c in cells:
        r = sup.contract_record(c)
        r["hydro_elevation_m"] = float(np.asarray(H["elevation_m"]).ravel()[c])
        r["sea_level_m"] = sl
        for k in ("land_surface_with_ice_m", "bedrock_deflection_m", "land_ice_thickness_m"):
            v = _flat(E, k)
            r[k] = ABSENT if v is None else float(v[c])
        if sup.bed_under_body_m is not None:
            r["bed_under_body_m"] = float(sup.bed_under_body_m[c])
            r["ice_surface_kernel_m"] = r["bed_under_body_m"] + r["H_geom_on_m"]
        rows.append(r)
    return rows


def main(pkl, label, out, extra_cells):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    p = pickle.load(open(pkl, "rb"))
    C, cs = canonical(p)
    n = p.layout.width * p.layout.height
    sup = IceSupport.from_project(p)
    A = sup.area_m2 if sup is not None else np.full(n, p.layout.hex_area_km2 * 1e6)
    rows, vsum = VV.validate(p)
    with open(out / f"{label}_vertical_rows.csv", "w", newline="", encoding="utf-8") as fh:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "check", k != "cell", k))
        w = csv.DictWriter(fh, fieldnames=keys or ["check", "cell"])
        w.writeheader()
        w.writerows(rows)
    cs = cs or {}
    m = {
        "label": label,
        "pickle": str(pkl),
        "cells": n,
        "cryo_owner": cs.get("owner", ABSENT),
        "cryo_status": cs.get("status", ABSENT),
        "statuses": cs.get("statuses", ABSENT),
        "solver": cs.get("solver", ABSENT),
        "revision": cs.get("revision", ABSENT),
        "window_edge": cs.get("window_edge", ABSENT),
        "lapse_rate_k_per_m": cs.get("lapse_rate_k_per_m", ABSENT),
        "flux_handoff_ready": _get(cs, "flux_handoff", "ready_for_water_coupling"),
        "flux_handoff_gate": _get(cs, "flux_handoff", "gate_reasons"),
        "vertical": vsum,
        "consumers": consumers(p),
        "reservoirs": firn_reservoirs(C, A),
        "support_source": None if sup is None else sup.source,
    }
    if sup is not None:
        f = sup.f
        m["body_area_km2"] = float((f * A).sum() / 1e6)
        m["body_cells"] = int((f > 0).sum())
        m["partial_cells"] = int(((f > 0) & (f < 1 - 1e-6)).sum())
        m["display_cells_f05_h10"] = int(sup.display_mask(0.5, 10.0).sum())
        m["unsupported_mass_kg"] = float(sup.unsupported_mass_kg.sum())
        m["morphology"] = {}
        for b in cs.get("body_table", []) or []:
            k = f"{b.get('form')}|{b.get('morphology', ABSENT)}"
            m["morphology"][k] = m["morphology"].get(k, 0) + 1
        h = sup.h_geom_on
        thick = list(np.argsort(-h)[:5])
        part = list(np.nonzero((f > 0) & (f < 0.95))[0][:5])
        cells = [int(c) for c in extra_cells] + [int(c) for c in thick + part]
        rows_c = contract_rows(p, sup, list(dict.fromkeys(cells)))
        with open(out / f"{label}_thickness_contract.csv", "w", newline="",
                  encoding="utf-8") as fh:  # fmt: skip
            w = csv.DictWriter(fh, fieldnames=list(rows_c[0]))
            w.writeheader()
            w.writerows(rows_c)
    json.dump(m, open(out / f"{label}_metrics.json", "w"), indent=1, default=str)
    print(json.dumps({k: m[k] for k in ("label", "cryo_status", "vertical", "body_area_km2",
                                        "flux_handoff_ready") if k in m}, default=str))  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])

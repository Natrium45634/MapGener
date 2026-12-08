"""Polar 2.1 diagnostics export (§9): the CSV contracts of the independent auditors
(``tools/polar/polar_audit.py``, ``tools/polar/spatial_audit.py``) and the funnel of the
sub-type rules. Read-only: nothing is written into the project.

Files (``export(project, out_dir)``):

* ``polar_hexes.csv`` + ``polar_hexes.manifest.json`` - one row per cold / high-latitude land
  hex: fractions, ice thickness, summer warmth, the simplified surface mass balance
  ``smb = snowfall + drift - sublimation - runoff`` (drift is not modelled: 0; runoff is the
  melt of the cryosphere model) and the dominant display label;
* ``polar_breakdown.csv`` - hemisphere x latitude band x elevation band: land, ice, barren
  and the exact area of every surface class;
* ``subbiome_gate_funnel.csv`` - per cold-barren / ice type the area that passes each step
  (realm, parent gate, required predicates, no forbidden predicate, eligible, drawn) and the
  first blocking input;
* ``polar_spatial_nodes_{raw,regional,detail}.csv``, ``polar_spatial_edges.csv`` and
  ``polar_spatial_{raw,regional,detail}.json`` - the complete hex graph of the cold-barren
  parents (wrap edges included on a planet) and its fragmentation metrics.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from . import regions as G
from . import registry as R
from .catalog import MIXED, STATUS_ACTUAL, build

HEX_FIELDS = (
    "hex_id lat_deg area_km2 elevation_m land_fraction grounded_ice_fraction barren_fraction "
    "ice_thickness_m t_warmest_c swi_c_month snowfall_mmwe_yr snow_sublimation_mmwe_yr "
    "drift_net_mmwe_yr runoff_mmwe_yr smb_mmwe_yr history_years subbiome"
).split()
LAT_EDGES = (50, 55, 60, 65, 70, 75, 80, 85, 90)
Z_EDGES = (-np.inf, 500, 1500, 2500, 3000, 4000, 5000, np.inf)
FUNNEL_TYPES = (
    G.FRAMEWORK
    + G.LINEAR
    + (
        "POLAR_CRYPTOGAM_BARREN",
        "POLAR_PATTERNED_GROUND",
        "POLAR_WIND_SCOURED",
        "POLAR_SNOWPATCH_MOSAIC",
        "POLAR_DRY_PERMAFROST",
        "ICE_FIRN_FIELD",
        "ICE_WIND_GLAZED",
        "ICE_CREVASSE_ZONE",
        "ICE_MARGIN_MORAINE_MOSAIC",
        "ICE_BLUE_ABLATION",
        "ICE_DEBRIS_COVER",
        "ICE_CRYOCONITE_HABITAT",
    )
)


def _layer(project, name, n):
    try:
        return np.nan_to_num(np.asarray(project.layer(name), dtype=np.float64).ravel())
    except KeyError:
        return np.zeros(n)


def _hex_mean(project, key: str, n: int):
    u = project.biomes.units
    if key not in u:
        return None
    w = np.asarray(u["unit_weight_hex"], dtype=np.float64)
    hx = np.asarray(u["unit_hex"], dtype=np.int64)
    v = np.nan_to_num(np.asarray(u[key], dtype=np.float64))
    tot = np.bincount(hx, w, minlength=n)
    return np.divide(np.bincount(hx, w * v, minlength=n), tot, out=np.zeros(n), where=tot > 0)


def hex_table(project) -> tuple[dict, dict]:
    """Per-hex columns of ``polar_hexes.csv`` (all hexes) and the provenance notes."""
    lay = project.layout
    n = lay.width * lay.height
    L = lambda k: _layer(project, k, n)  # noqa: E731
    land = np.clip(L("topo_dry_fraction"), 0, 1)
    summ = getattr(project.biomes, "summary", {}) or {}
    cryo = summ.get("cryosphere") or {}
    unified = cryo.get("schema") is not None
    # CRYO-FIX-01: grounded ice is the glacier body; standalone firn holds no ice (U54).
    # A world from before the unification keeps its old definition (glacier ice + firn).
    ice = L("cover_glacier_ice") if unified else L("cover_glacier_ice") + L("cover_firn")
    ice = np.clip(ice, 0, 1)
    barren = np.clip(
        L("cover_bare_soil") + L("cover_rock") + L("cover_sand") + L("cover_salt"), 0, 1
    )
    notes = {}
    # the cover classes are shares of the hex; ice + barren never exceed the dry land
    over = ice + barren - land
    notes["clamped_fraction_hexes"] = int((over > 1e-6).sum())
    ice = np.minimum(ice, land)
    barren = np.minimum(barren, np.maximum(land - ice, 0))
    H = L("ice_thickness_m")
    tm = (getattr(getattr(project, "env", None), "monthly", {}) or {}).get("temperature_monthly_c")
    if tm is not None:
        t_m = np.asarray(tm, dtype=np.float64).reshape(12, -1)
        t_warm = t_m.max(axis=0)
        swi = np.clip(t_m, 0, None).sum(axis=0)
        notes["swi"] = (
            "sum of positive monthly mean temperatures (°C·month), same months as t_warmest"
        )
    else:
        t_warm = L("warmest_month_c")
        swi = np.full(n, np.nan)
        notes["swi"] = "unknown: no monthly temperatures"
    snow = _hex_mean(project, "cryo_annual_snowfall_mm", n)
    melt = _hex_mean(project, "cryo_annual_melt_mm", n)
    bal = _hex_mean(project, "cryo_annual_balance_mm", n)
    sub = _hex_mean(project, "cryo_annual_sublimation_mm", n)
    if sub is None and snow is not None:
        sub = snow - melt - bal
        notes["sublimation"] = (
            "DERIVED as snowfall - melt - balance (old project without the field)"
        )
    else:
        notes["sublimation"] = "stored by the cryosphere model (last spin-up year)"
    notes["drift"] = "not modelled (0): the cryosphere has no wind redistribution of snow"
    notes["runoff"] = "melt of the cryosphere model (last spin-up year), mm w.e."
    notes["smb"] = "cryo_annual_balance_mm = snowfall - melt - sublimation (last spin-up year)"
    years = float(cryo.get("years", cryo.get("spinup_years", np.nan)))
    notes["history_years"] = f"cryosphere spin-up length ({years:g} yr) from an analytic seed"
    notes["grounded_ice"] = (
        "cover_glacier_ice = body of the unified cryosphere (standalone firn excluded)"
        if unified
        else "legacy_inconsistent: cover_glacier_ice + cover_firn of the old kernel"
    )
    s = G.stages(project)
    raw = s["raw"]
    names = {i + 1: t["id"] for i, t in enumerate(R.types())}
    lab = np.array(
        [
            "mixed" if c == MIXED else (names.get(int(c), "unresolved") if c else "unresolved")
            for c in raw
        ],
        dtype=object,
    )
    out = {
        "hex_id": np.arange(n),
        "lat_deg": L("latitude_deg"),
        "area_km2": np.full(n, float(lay.hex_area_km2)),
        "elevation_m": L("elevation_m"),
        "land_fraction": land,
        "grounded_ice_fraction": ice,
        "barren_fraction": barren,
        "ice_thickness_m": np.where(ice > 0, H, 0.0),
        "t_warmest_c": t_warm,
        "swi_c_month": swi,
        "snowfall_mmwe_yr": snow,
        "snow_sublimation_mmwe_yr": sub,
        "drift_net_mmwe_yr": np.zeros(n),
        "runoff_mmwe_yr": melt,
        "smb_mmwe_yr": bal,
        "history_years": np.full(n, years),
        "subbiome": lab,
        "_parent_group": s["parent_group"],
        "_ice_h_without_cover": (ice <= 0) & (H > 0),
    }
    notes["ice_thickness_without_ice_cover_hexes"] = int(out["_ice_h_without_cover"].sum())
    notes["ice_thickness"] = (
        "ice_thickness_m layer (ice-body thickness) where the hex has glacier cover; 0 "
        "elsewhere (hexes with a thickness but no ice cover are counted above, not hidden)"
    )
    return out, notes


def polar_rows(project, tab: dict | None = None) -> np.ndarray:
    """Hexes exported: land at |lat| >= 50° or of a cold-barren parent or with ice."""
    tab = tab or hex_table(project)[0]
    land = tab["land_fraction"] > 0
    return np.flatnonzero(
        land
        & (
            (np.abs(tab["lat_deg"]) >= 50)
            | (tab["_parent_group"] >= 0)
            | (tab["grounded_ice_fraction"] > 0)
        )
    )


def _fmt(v) -> str:
    if isinstance(v, str):
        return v
    v = float(v)
    if not np.isfinite(v):
        return ""
    return f"{v:.6g}"


def _write_csv(path: Path, header, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def breakdown(project, tab: dict, idx: np.ndarray) -> list[list]:
    """Hemisphere x latitude band x elevation band; exact sub-type areas from the records."""
    cat = build(project)
    surf = [t["id"] for t in R.types() if t["axis"] == "surface"]
    area_t = {t: np.zeros(tab["lat_deg"].size) for t in surf}
    for hx, recs in cat["records"].items():
        for r in recs:
            if r["status"] == STATUS_ACTUAL and r["type"] in area_t and r["area_m2"]:
                area_t[r["type"]][hx] += r["area_m2"] / 1e6
    lat = np.abs(tab["lat_deg"])
    rows = []
    for hem, hm in (("N", tab["lat_deg"] >= 0), ("S", tab["lat_deg"] < 0)):
        for a, b in zip(LAT_EDGES[:-1], LAT_EDGES[1:], strict=True):
            for za, zb in zip(Z_EDGES[:-1], Z_EDGES[1:], strict=True):
                m = np.zeros(lat.size, bool)
                m[idx] = True
                z = tab["elevation_m"]
                m &= hm & (lat >= a) & ((lat < b) | (b == 90)) & (z >= za) & (z < zb)
                if not m.any():
                    continue
                A = tab["area_km2"][m]
                row = [
                    hem,
                    f"{a}..{b}",
                    f"{za:g}..{zb:g}",
                    int(m.sum()),
                    _fmt((A * tab["land_fraction"][m]).sum()),
                    _fmt((A * tab["grounded_ice_fraction"][m]).sum()),
                    _fmt((A * tab["barren_fraction"][m]).sum()),
                ]
                row += [_fmt(area_t[t][m].sum()) for t in surf]
                rows.append(row)
    return [["hemisphere", "abs_lat_band", "elevation_band_m", "hexes", "land_km2",
             "grounded_ice_km2", "barren_km2"] + [f"{t}_km2" for t in surf]] + rows  # fmt: skip


def funnel(project) -> list[list]:
    """Area (km²) that passes each step of the rule of every cold type, over the units of
    the cold-barren parents and the grounded ice; the first blocking input by area."""
    from .classify import classify

    k = classify(project)
    rows = k["rows"]
    code = k["code"]
    A = k["area_u"] / 1e6
    gates = k["gates"]
    preds = k["preds"]
    realm = k["realm"]
    from .classify import REALM_CODE

    scope = (gates["cold_barren"] == 1) | (realm == REALM_CODE["grounded_ice"])
    out = [
        [
            "type", "axis", "parent_gate", "scope_area_km2", "realm_ok_km2", "parent_ok_km2",
            "required_true_km2", "not_forbidden_km2", "eligible_km2", "unresolved_km2",
            "drawn_surface_km2", "top_blocker", "top_blocker_km2", "second_blocker",
            "second_blocker_km2",
        ]
    ]  # fmt: skip
    for tid in FUNNEL_TYPES:
        if tid not in code:
            continue
        i = code[tid]
        row = rows[i]
        realm_ok = np.isin(realm, [REALM_CODE[r] for r in row["realm_any"]])
        par = gates[row["parent_gate"]] == 1
        req = np.ones_like(par)
        for p in row["required_all"]:
            req &= preds.get(p, np.zeros_like(realm)) == 1
        forb = np.zeros_like(par)
        for p in row["forbidden_any"]:
            forb |= preds.get(p, np.zeros_like(realm)) == 1
        st = k["status"][i]
        s0 = scope
        s1 = s0 & realm_ok
        s2 = s1 & par
        s3 = s2 & req
        s4 = s3 & ~forb
        drawn = (k["surface"] == i + 1) | (k["habitat"] == i + 1)
        names = R.reason_names(row)
        rs = k["reason"][i]
        blk = {}
        for r in np.unique(rs[s0 & (st != R.ELIGIBLE)]):
            if r < 0:
                continue
            blk[names[int(r)]] = float(A[s0 & (st != R.ELIGIBLE) & (rs == r)].sum())
        top = sorted(blk.items(), key=lambda kv: -kv[1])[:2] + [("", 0.0)] * 2
        out.append(
            [
                tid,
                row["axis"],
                row["parent_gate"],
                _fmt(A[s0].sum()),
                _fmt(A[s1].sum()),
                _fmt(A[s2].sum()),
                _fmt(A[s3].sum()),
                _fmt(A[s4].sum()),
                _fmt(A[s0 & (st == R.ELIGIBLE)].sum()),
                _fmt(A[s0 & (st == R.UNRESOLVED)].sum()),
                _fmt(A[s0 & drawn].sum()) if row["axis"] in ("surface", "habitat") else "",
                top[0][0],
                _fmt(top[0][1]),
                top[1][0],
                _fmt(top[1][1]),
            ]
        )
    return out


def export(project, out_dir, meta: dict | None = None) -> dict:
    """Write every §9 table into ``out_dir``; returns a summary (paths, counts, seconds)."""
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tab, notes = hex_table(project)
    idx = polar_rows(project, tab)
    rows = [[_fmt(tab[f][i]) if f != "subbiome" else tab[f][i] for f in HEX_FIELDS] for i in idx]
    for r in rows:
        r[0] = str(int(float(r[0])))
    _write_csv(out / "polar_hexes.csv", HEX_FIELDS, rows)
    manifest = {
        "contract": "TerraSpan polar 2.1 polar_hexes.csv",
        "rows": len(rows),
        "selection": "land hexes with |lat| >= 50 deg, a cold-barren parent or grounded ice",
        "grid": {
            "width": project.layout.width,
            "height": project.layout.height,
            "spacing_km": project.layout.spacing_km,
            "hex_area_km2": float(project.layout.hex_area_km2),
            "wrap_x": bool(G._grid(project)[2]),
        },
        "fields": {
            "land_fraction": "topo_dry_fraction (lakes and sea excluded)",
            "grounded_ice_fraction": "cover_glacier_ice + cover_firn (share of the hex)",
            "barren_fraction": "cover_bare_soil + cover_rock + cover_sand + cover_salt",
            "elevation_m": "elevation_m above the current sea level",
            "subbiome": "raw display label (>= 55 % of the hex land) or mixed / unresolved",
        },
        "notes": notes,
        "meta": meta or {},
    }
    (out / "polar_hexes.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    br = breakdown(project, tab, idx)
    _write_csv(out / "polar_breakdown.csv", br[0], br[1:])
    fn = funnel(project)
    _write_csv(out / "subbiome_gate_funnel.csv", fn[0], fn[1:])
    edges = None
    spatial = {}
    for stage in ("raw", "regional", "detail"):
        nodes, e = G.spatial_tables(project, stage)
        if edges is None:
            edges = e
            _write_csv(
                out / "polar_spatial_edges.csv",
                ["a", "b", "edge_km"],
                [[x["a"], x["b"], _fmt(x["edge_km"])] for x in e],
            )
        _write_csv(
            out / f"polar_spatial_nodes_{stage}.csv",
            ["hex_id", "parent_id", "scope_id", "area_km2", "subbiome"],
            [
                [x["hex_id"], x["parent_id"], x["scope_id"], _fmt(x["area_km2"]), x["subbiome"]]
                for x in nodes
            ],  # fmt: skip
        )
        from .spatial_metrics import audit

        m = (
            audit(nodes, e, complete_graph=True)
            if nodes
            else {"status": "NO_COLD_BARREN", "nodes": 0, "edges": 0, "groups": []}
        )
        (out / f"polar_spatial_{stage}.json").write_text(
            json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        spatial[stage] = m
    return {
        "rows": len(rows),
        "notes": notes,
        "spatial": spatial,
        "funnel": fn,
        "seconds": round(time.time() - t0, 2),
    }

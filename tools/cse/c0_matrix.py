"""CSE C0: the consumer matrix of the cryosphere fields (Data by Purpose).

Combines a curated description of every published cryosphere field (units, semantics, owner,
class per purpose) with two measured reader lists:

* static - every exact-name hit in ``src/hexworld`` outside the writer modules
  (``cryo/stage.py``, ``cryo/views.py``); assignment sites in other modules are marked;
* runtime - the reads recorded by ``c0_trace.py`` during a real pipeline run (v54 onward).

Writes ``consumer_registry.json`` (machine readable) and ``CONSUMER_MATRIX.md``.

Usage::

    python tools/cse/c0_matrix.py --trace trace_B01.json --out docs/cryo_state
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "hexworld"
WRITERS = ("cryo/stage.py", "cryo/views.py")

# purpose classes (docs/engineering/DATA_BY_PURPOSE.md)
R, D, OPT, E, INT, F = (
    "REQUIRED",
    "DERIVED",
    "OPTIONAL",
    "EVOLUTION_ONLY",
    "INTERNAL_NEEDED",
    "DEFERRED",
)

# name, owner group, unit, dtype/shape, semantics, STATE class, EVOLUTION class,
# derivation in a state engine, removal risk
# fmt: off
FIELDS = [
    # -- kernel stocks ----------------------------------------------------------------------
    ("cryo_ice_mass_kg", "v53", "kg/cell", "f64 (H,W)",
     "dense ice stock of the cell (the conserved quantity)", R, R,
     "primary output of the state builder", "high: IceSupport, export, mass ledger"),
    ("cryo_firn_on_body_kg", "v53", "kg/cell", "f32 (H,W)",
     "firn on the ice body", R, R,
     "state builder (steady firn column)", "high: IceSupport load, export"),
    ("cryo_standalone_firn_kg", "v53", "kg/cell", "f32 (H,W)",
     "firn off the body (perennial firn fields)", R, R,
     "state builder (snow/firn reservoir)", "high: IceSupport load, export"),
    ("cryo_firn_mass_kg", "v53", "kg/cell", "f32 (H,W)",
     "all firn of the cell", D, D, "firn_on_body + standalone_firn", "low"),
    ("cryo_firn_density_kg_m3", "v53", "kg/m3", "f32 (H,W), NaN no firn",
     "column-mean firn density (Herron-Langway with age)", D, R,
     "steady Herron-Langway from T and accumulation (no age history -> steady column)",
     "medium: IceSupport geometry, biome units"),
    # -- cover fractions ----------------------------------------------------------------------
    ("cryo_body_fraction_cell", "v53", "1 (cell plan area)", "f32 (H,W)",
     "ice body share of the full cell", R, R, "state builder", "high: 11 src sites"),
    ("cryo_standalone_firn_fraction_cell", "v53", "1", "f32 (H,W)",
     "standalone firn share of the cell", R, R, "state builder", "high: biomes, IceSupport"),
    ("cryo_perennial_snow_fraction_cell", "v53", "1", "f32 (H,W)",
     "perennial snow share of the cell", R, R, "state builder", "high: biomes, IceSupport"),
    ("cryo_relic_firn_fraction_cell", "v53", "1", "f32 (H,W)",
     "firn without current accumulation (needs history)", OPT, E,
     "NOT_APPLICABLE in STATE (no history)", "low: export only"),
    ("cryo_firn_unknown_area_kg", "v53", "kg/cell", "f32 (H,W)",
     "firn below the detection limit (area unknown)", OPT, OPT, "lazy diagnostic", "low: export"),
    ("cryo_firn_on_glacier_fraction_cell", "v53", "1", "f32 (H,W)",
     "accumulation facies inside the body", OPT, OPT,
     "from SMB > 0 on the body", "low: only the biome view glacier_accumulation_fraction"),
    ("cryo_bare_ice_fraction_cell", "v53", "1", "f32 (H,W)",
     "ablation facies inside the body", OPT, OPT, "from SMB < 0 on the body", "low: export"),
    ("cryo_accumulation_potential_fraction", "v53", "1", "f32 (H,W)",
     "climatological accumulation potential (never cover)", OPT, OPT,
     "climate balance table", "low: one unread biome view"),
    # -- geometry -----------------------------------------------------------------------------
    ("cryo_body_thickness_on_body_m", "v53", "m", "f32 (H,W)",
     "physical body thickness on the body support (ice + firn)", D, D,
     "mass, firn, density, fraction", "high: biomes, erosion, hex report"),
    ("cryo_dense_ice_thickness_on_body_m", "v53", "m", "f32 (H,W)",
     "dense ice on the body support", D, D, "mass / (rho_i f A)", "low: export"),
    ("cryo_ice_equivalent_thickness_on_body_m", "v53", "m i.e.", "f32 (H,W)",
     "ice equivalent of all reservoirs on the body", D, D, "mass terms / (rho_i f A)",
     "low: export"),
    ("cryo_bed_under_body_m", "v53", "m a.s.l.", "f32 (H,W)",
     "bed under the body (facet-weighted)", D, D, "bed facets x cover", "medium: IceSupport"),
    ("cryo_ice_surface_elevation_m", "v53", "m a.s.l.", "f32 (H,W)",
     "bed_under_body + H_geom_on", D, D, "bed + thickness", "low: export"),
    ("cryo_cell_area_m2", "v53", "m2", "f32 (H,W)", "cell area", D, D, "layout",
     "medium: 5 readers (cheap to derive)"),
    ("land_ice_thickness_m", "v53", "m", "f32 (H,W)",
     "legacy v2: dense ice volume / full cell area", D, D, "mass / (rho_i A)",
     "high: shelves, isostasy, minerals, civ, GUI (13 src sites)"),
    # -- balance ------------------------------------------------------------------------------
    ("cryo_smb_kg_m2_yr", "v53", "kg m-2 yr-1", "f32 (H,W)",
     "net surface balance of the cell (current epoch)", OPT, R,
     "climate balance table", "low: export"),
    ("cryo_flux_div_kg_m2_yr", "v53", "kg m-2 yr-1", "f32 (H,W)",
     "ice flux divergence", OPT, E, "transport diagnostic; DERIVED from M1/S1 fluxes",
     "low: export"),
    ("cryo_calving_sea_kg_yr", "v53", "kg/yr", "f32 (H,W)",
     "calving into the sea (feeds the shelves)", INT, INT,
     "terminal flux of the state (Q_out at marine termini)", "high: shelves input"),
    ("cryo_bare_snowfall_mm_yr", "v53", "mm w.e./yr", "f32 (H,W), NaN sea",
     "snowfall on the bare surface", R, R, "climate balance (no ice needed)",
     "medium: biome units"),
    ("cryo_bare_rain_mm_yr", "v53", "mm/yr", "f32 (H,W)", "rain on the bare surface", OPT, OPT,
     "climate balance", "none: no reader"),
    ("cryo_bare_melt_potential_mm_yr", "v53", "mm w.e./yr", "f32 (H,W)",
     "melt potential of the bare surface", R, R, "climate balance", "medium: biome units"),
    ("cryo_bare_sublimation_potential_mm_yr", "v53", "mm w.e./yr", "f32 (H,W)",
     "sublimation potential", R, R, "climate balance", "medium: biome units"),
    ("cryo_bare_balance_mm_yr", "v53", "mm w.e./yr", "f32 (H,W)",
     "bare-surface balance (snowfall - melt - sublimation)", R, R, "climate balance",
     "medium: biome annual balance"),
    ("cryo_body_smb_mm_yr", "v53", "mm w.e./yr", "f32 (H,W), NaN no body",
     "SMB on the body", R, R, "climate balance at the ice surface", "medium: biomes, report"),
    ("cryo_body_snowfall_mm_yr", "v53", "mm w.e./yr", "f32 (H,W)", "body SMB term", R, R,
     "climate balance", "medium: biome units"),
    ("cryo_body_melt_mm_yr", "v53", "mm w.e./yr", "f32 (H,W)", "body SMB term", R, R,
     "climate balance", "medium: biome units"),
    ("cryo_body_sublimation_mm_yr", "v53", "mm w.e./yr", "f32 (H,W)", "body SMB term", R, R,
     "climate balance", "medium: biome units"),
    ("land_ice_smb_m_yr", "v53", "m i.e./yr", "f32 (H,W)", "legacy SMB view", D, D,
     "smb / rho_i", "low: GUI, report"),
    # -- objects ------------------------------------------------------------------------------
    ("cryo_ice_id", "v53", "-", "i32 (H,W), -1 none", "connected ice body id", R, R,
     "topology (connected bodies)", "medium: biomes, export"),
    ("cryo_ice_form", "v53", "enum FORMS", "u8 (H,W)",
     "none/mountain/cap/sheet/unknown", R, R, "topology + morphology",
     "high: 21 sites via ice_form"),
    ("cryo_state_class", "v53", "enum STATE_CLASSES", "u8 (H,W)",
     "accumulation-fed / tongue / relic / firn / snow", R, R,
     "SMB sign + transport (relic -> NOT_APPLICABLE in STATE)", "medium: glacier_state view"),
    # -- dynamics / evolution -----------------------------------------------------------------
    ("ice_velocity_m_yr", "v53", "m/yr", "f32 (H,W)",
     "depth-mean SIA flow speed (not a surface velocity)", D, R,
     "balance velocity Q / (H w) or SIA from H and slope", "medium: erosion, subbiomes, report"),
    ("ice_seed_m", "v53", "m", "f32 (H,W)", "initial (seed) thickness of the spin-up", E, E,
     "provenance flag instead (STATE has no seed)",
     "medium: becomes ice_initial_condition (subbiomes)"),
    ("cryo_firn_facet_kg", "v53", "kg", "f32 (9,H,W)", "restart: firn per facet", E, E,
     "NOT_GENERATED in STATE", "low: restart only"),
    ("cryo_firn_facet_span_yr", "v53", "yr", "f32 (9,H,W)", "restart: firn age span", E, E,
     "NOT_GENERATED in STATE", "low: restart only"),
    ("cryo_dt_level", "v53", "-", "i16 (H,W)", "solver step level", E, E, "none",
     "none: no reader"),
    # -- hydrology hand-off -------------------------------------------------------------------
    ("cryo_handoff_accumulation_kg_yr", "v53", "kg/yr", "f32 (H,W)",
     "current-epoch accumulation (hand-off window)", F, F,
     "climate balance x cover (cheap)", "low now (export only); GWC-D consumer"),
    ("cryo_handoff_melt_kg_yr", "v53", "kg/yr", "f32 (H,W)", "meltwater release", F, F,
     "climate balance x cover", "low now; GWC-D (rivers) needs it"),
    ("cryo_handoff_sublimation_kg_yr", "v53", "kg/yr", "f32 (H,W)", "sublimation loss", F, F,
     "climate balance x cover", "low now"),
    ("cryo_handoff_calving_receiver_kg_yr", "v53", "kg/yr", "f32 (H,W)",
     "calving at the receiver cell", F, F, "terminal flux", "low now"),
    # -- earth stage secondary ----------------------------------------------------------------
    ("shelf_thickness_m", "v53", "m", "f32 (H,W)", "floating shelf thickness", R, R,
     "shelves from calving (unchanged owner)", "high: biomes, wonders, landscape, civ"),
    ("grounding_line", "v53", "bool", "bool (H,W)", "grounding line cells", OPT, OPT,
     "shelves", "low: GUI"),
    ("bedrock_deflection_m", "v53", "m", "f32 (H,W)", "delayed isostatic deflection", OPT, R,
     "isostasy of the load (diagnostic)", "low: GUI, TG2 diagnostics"),
    ("land_surface_with_ice_m", "v53", "m a.s.l.", "f32 (H,W)", "cell-mean surface with ice",
     D, D, "bed + f H + w", "medium: geomorphology reader is broken (see C0_AUDIT)"),
    ("glacial_erosion_mm_yr", "v53", "mm/yr", "f32 (H,W)", "glacial erosion rate", D, R,
     "from velocity and thickness", "medium: subbiomes"),
]
# fmt: on

# biome views (owner v50) whose inputs the contract must keep
VIEWS = [
    ("ice_thickness_m", "cryo_body_thickness_on_body_m"),
    ("ice_form", "cryo_ice_form"),
    ("ice_id", "cryo_ice_id"),
    ("ice_mass_balance_mm", "cryo_body_smb_mm_yr / cryo_bare_balance_mm_yr"),
    ("firn_swe_mm", "cryo_firn_mass_kg / cryo_cell_area_m2"),
    ("perennial_snow_fraction", "units: perennial snow + standalone firn cover"),
    ("glacier_fraction", "units: body cover (cryo_body_fraction_cell)"),
    ("glacier_accumulation_fraction", "cryo_firn_on_glacier_fraction_cell"),
    ("glacier_accumulation_potential_fraction", "cryo_accumulation_potential_fraction"),
    ("snow_months", "biome seasonal snow (v50 own bucket) + perennial cover"),
    ("ice_initial_condition", "ice_seed_m > 0"),
    ("glacier_state", "cryo_state_class"),
    ("cover_glacier_ice", "units: body cover"),
    ("cover_firn", "units: standalone firn cover"),
    ("cover_snow_perennial", "units: perennial snow cover"),
]


def static_readers(name):
    pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])")
    hits = []
    for p in sorted(SRC.rglob("*.py")):
        rel = p.relative_to(SRC).as_posix()
        if rel in WRITERS:
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if pat.search(line):
                write = bool(re.search(r"\[[\"']" + re.escape(name) + r"[\"']\]\s*=", line)) or (
                    re.search(r"[\"']" + re.escape(name) + r"[\"']\s*:\s*grid\(", line) is not None
                )
                hits.append(f"{rel}:{i}" + (" (write)" if write else ""))
    return hits


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", help="c0_trace.py output (runtime reads)")
    ap.add_argument("--out", default=str(ROOT / "docs" / "cryo_state"))
    args = ap.parse_args(argv)
    runtime = {}
    if args.trace:
        tr = json.loads(Path(args.trace).read_text())
        for r in tr["reads"]:
            sites = r.get("get", []) + r.get("in", [])
            runtime.setdefault(r["name"], set()).update(s.split(" ")[0] for s in sites)
    rows = []
    for name, grp, unit, dt, sem, st, ev, deriv, risk in FIELDS:
        st_hits = static_readers(name)
        reads = sorted(h for h in st_hits if not h.endswith("(write)"))
        rows.append({
            "name": name,
            "owner_group": grp,
            "unit": unit,
            "dtype_shape": dt,
            "semantics": sem,
            "class_state": st,
            "class_evolution": ev,
            "derivation": deriv,
            "removal_risk": risk,
            "static_readers": reads,
            "runtime_readers": sorted(runtime.get(name, ())),
        })  # fmt: skip
    views = [{"name": v, "source": s, "static_readers": static_readers(v)} for v, s in VIEWS]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reg = {
        "schema": "cse.consumer_registry.v1",
        "trace": Path(args.trace).name if args.trace else None,
        "fields": rows,
        "biome_views": views,
    }
    (out / "consumer_registry.json").write_text(json.dumps(reg, indent=1) + "\n")
    md = [
        "# CONSUMER_MATRIX — поля криосферы и их потребители (CSE C0)",
        "",
        "Генерируется `tools/cse/c0_matrix.py` из реестра `consumer_registry.json`.",
        "Классы — по `docs/engineering/DATA_BY_PURPOSE.md`: STATE — назначение «состояние",
        "мира», EVOLUTION — явная эволюция. Читатели: статические (точное имя в",
        "`src/hexworld`, вне модулей-писателей) и во время прогона (трассировка B01, от v54).",
        "",
        "## Число полей по классам",
        "",
        "| Класс | STATE | EVOLUTION |",
        "|---|---|---|",
    ]
    for c in (R, D, OPT, E, INT, F):
        ns = sum(r["class_state"] == c for r in rows)
        ne = sum(r["class_evolution"] == c for r in rows)
        md.append(f"| {c} | {ns} | {ne} |")
    md += [
        f"| всего | {len(rows)} | {len(rows)} |",
        "",
        "## Поля",
        "",
        "| Поле | Ед. | STATE | EVOL | Чит. (стат./прогон) | Вывод в CSE | Риск удаления |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| `{r['name']}` | {r['unit']} | {r['class_state']} | {r['class_evolution']} | "
            f"{len(r['static_readers'])} / {len(r['runtime_readers'])} | {r['derivation']} | "
            f"{r['removal_risk']} |"
        )
    md += ["", "## Читатели по полям", ""]
    for r in rows:
        rr = ", ".join(r["runtime_readers"]) or "—"
        sr = ", ".join(r["static_readers"]) or "—"
        md.append(f"- **`{r['name']}`** ({r['semantics']}; {r['dtype_shape']})")
        md.append(f"  - прогон: {rr}")
        md.append(f"  - статически: {sr}")
    md += ["", "## Представления биомов (владелец v50)", "",
           "| Представление | Источник | Читатели (стат.) |", "|---|---|---|"]  # fmt: skip
    for v in views:
        md.append(f"| `{v['name']}` | {v['source']} | {len(v['static_readers'])} |")
    (out / "CONSUMER_MATRIX.md").write_text("\n".join(md) + "\n")
    print(len(rows), "fields,", len(views), "views ->", out)


if __name__ == "__main__":
    main()

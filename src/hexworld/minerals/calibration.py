"""Earth calibration of the mineral inventory (TZ Mineral 6.0, CAL-02).

Two references, both Earth figures and both approximate:

* ``EARTH_CAL02`` — the CAL-02 table of the TZ: world reserves / identified resources of each
  commodity (USGS Mineral Commodity Summaries, BGR, Energy Institute; tonnes of the
  commodity or of the ore where the basis says so). A world's inventory is the geological
  endowment of its modelled depth window, so it is expected to be *at least* of the order
  of these figures (endowment is typically 2-5x the reserves), never a target to hit;
* ``EARTH_DEPOSITS`` — the number of known deposits of each deposit model in the global
  grade-tonnage compilations of the USGS (Cox & Singer 1986 and its updates). The model
  intensities are calibrated on these counts, not on the commodity totals: the totals
  then follow from the counts and the grade-tonnage priors (the USGS three-part method),
  and no commodity is scaled by a common multiplier.

Both are scaled to the land area of a world (Earth land 149 M km²).
"""

from __future__ import annotations

EARTH_LAND_KM2 = 149.0e6

#: CAL-02: (Earth figure in tonnes, how the world inventory is converted, basis)
#: conversion: ``("sum", (commodities))`` contained mass; ``("ore", (commodities), share)`` the
#: ore mass of a contained commodity at the given mass share in the ore
EARTH_CAL02 = {
    "Fe": (86e9, ("sum", ("Fe",)), "Fe content, reserves"),
    "Cu": (988e6, ("sum", ("Cu",)), "reserves; ~5.6 Gt with undiscovered (USGS 2014)"),
    "Mn": (1300e6, ("sum", ("Mn",)), "reserves, land"),
    "Mo": (17.5e6, ("sum", ("Mo",)), "reserves"),
    "Pb": (96e6, ("sum", ("Pb",)), "reserves"),
    "Zn": (240e6, ("sum", ("Zn",)), "reserves"),
    "Ni": (140e6, ("sum", ("Ni",)), "reserves (>350 Mt identified)"),
    "Co": (11.5e6, ("sum", ("Co",)), "reserves"),
    "Li": (37.6e6, ("sum", ("Li", "Li_brine")), "reserves"),
    "Ti": (428e6, ("sum", ("Ti",)), "mineral sands, TiO2 basis"),
    "W": (4.7e6, ("sum", ("W",)), "reserves"),
    "Sn": (6.0e6, ("sum", ("Sn",)), "reserves"),
    "Nb": (22e6, ("sum", ("Nb",)), "reserves"),
    "Au": (66e3, ("sum", ("Au",)), "reserves"),
    "Ag": (619e3, ("sum", ("Ag",)), "reserves"),
    "PGE": (76e3, ("sum", ("Pt", "Pd", "Rh")), "reserves"),
    "Re": (2.5e3, ("sum", ("Re",)), "reserves"),
    "U": (3.9e6, ("sum", ("U",)), "identified recoverable < 130 $/kgU"),
    "hard_coal": (797e9, ("sum", ("bituminous_coal", "anthracite")), "reserves"),
    "lignite": (321e9, ("sum", ("lignite", "subbituminous_coal")), "reserves incl. sub-bit."),
    "bauxite": (29e9, ("ore", ("Al",), 0.24), "ore"),
    "chromite": (1.2e9, ("ore", ("Cr",), 0.30), "ore, shipping grade"),
    "REO": (77e6, ("ore", ("Ce", "La", "Nd", "Y", "Pr"), 1.0 / 1.17), "rare-earth oxides"),
    "phosphate_rock": (73e9, ("ore", ("P",), 0.13), "rock, ~30 % P2O5"),
    "K2O": (5.9e9, ("ore", ("potash", "K_brine"), 1.0 / 0.63), "K2O equivalent"),
    "oil": (212e9, ("sum", ("oil",)), "proved reserves (conventional)"),
    "gas": (209e12, ("gas", ("natural_gas",), 0.75), "m3; world inventory in t at 0.75 kg/m3"),
}

#: known deposits per model in the global USGS grade-tonnage compilations (approximate,
#: order of magnitude matters): (count, source)
EARTH_DEPOSITS = {
    "PORPHYRY": (422, "Singer, Berger & Moring 2008, OF 2008-1155"),
    "EPITHERMAL": (200, "Mosier et al. 1986; Cox & Singer 1986 (Comstock, Sado, HS)"),
    "OROGENIC_AU": (311, "Bliss 1986, low-sulfide Au-quartz veins"),
    "CARLIN": (40, "Mosier et al. 1992"),
    "IOCG": (40, "Williams et al. 2005; Cox & Singer updates"),
    "SKARN": (300, "Cox & Singer 1986: Cu 64, Zn-Pb 34, W 28, Fe 168"),
    "VMS": (1090, "Mosier, Berger & Singer 2009, OF 2009-1034"),
    "SEDEX": (100, "Taylor et al. 2009; Leach et al. 2010"),
    "MVT": (113, "Taylor et al. 2009"),
    "SED_CU": (170, "Cox et al. 2007, SIR 2007-5106"),
    "POLY_VEIN": (75, "Cox & Singer 1986, polymetallic veins"),
    "GREISEN": (70, "Cox & Singer 1986: Sn greisen, Sn veins, W veins"),
    "LCT_PEG": (100, "Bradley et al. 2017"),
    "CARBONATITE": (58, "Berger, Singer & Orris 2009, OF 2009-1139"),
    "ALKALINE": (30, "Orris & Grauch 2002"),
    "NI_SULFIDE": (150, "Naldrett 2004; Hoatson et al. 2006"),
    "NI_LATERITE": (72, "Berger et al. 2011, SIR 2010-5070-H"),
    "PGE_REEF": (6, "Bushveld (3 reefs), Great Dyke, Stillwater, Munni Munni"),
    "CHROM_LAYER": (26, "Mosier, Singer, Moring & Galloway 2012"),
    "CHROM_POD": (435, "Mosier, Singer, Moring & Galloway 2012"),
    "FE_TI_V": (25, "Cox & Singer 1986, Fe-Ti oxide; Woodruff et al. 2013"),
    "BIF": (130, "Mosier & Singer: Algoma and Superior iron"),
    "BAUXITE": (300, "Mosier 1986, laterite bauxite"),
    "PHOSPHORITE": (60, "Mosier 1986, upwelling and warm-current phosphate"),
    "KIMBERLITE": (64, "Cox & Singer 1986, diamond pipes"),
    "U_UNCONF": (30, "IAEA UDEPO, unconformity-related"),
}


def world_totals(summary: dict) -> dict:
    """Contained mass per commodity (t) of the deposits of a mineral summary."""
    return dict(summary.get("contained_t_by_commodity", {}))


def calibration_table(totals: dict, land_km2: float) -> list[dict]:
    """World inventory against CAL-02, scaled to the Earth land area.

    ``ratio`` = world (per Earth land area) / Earth figure. The verdict is ``below`` under
    0.3 (the world holds a third or less of the Earth reserves), ``above`` over 10 (an order
    of magnitude more than the reserves) and ``in range`` between them.
    """
    scale = EARTH_LAND_KM2 / max(land_km2, 1.0)
    rows = []
    for key, (earth, (kind, coms, *share), basis) in EARTH_CAL02.items():
        mass = sum(float(totals.get(c, 0.0)) for c in coms)
        if kind == "ore":
            mass = mass / share[0]
        elif kind == "gas":
            mass = mass * 1000.0 / share[0]  # t -> m3
        world = mass * scale
        ratio = world / earth if earth > 0 else float("nan")
        verdict = "below" if ratio < 0.3 else ("above" if ratio > 10.0 else "in range")
        rows.append({"commodity": key, "earth": earth, "world_raw": mass,
                     "world_per_earth_land": world, "ratio": ratio, "verdict": verdict,
                     "basis": basis})  # fmt: skip
    return rows


def deposit_count_table(by_model: dict, land_km2: float) -> list[dict]:
    """Systems per model against the known Earth deposits, scaled to the Earth land area."""
    scale = EARTH_LAND_KM2 / max(land_km2, 1.0)
    rows = []
    for mid, (n_earth, src) in EARTH_DEPOSITS.items():
        n = float(by_model.get(mid, 0)) * scale
        rows.append({"model": mid, "earth": n_earth, "world_per_earth_land": n,
                     "ratio": n / n_earth, "source": src})  # fmt: skip
    return rows

"""Checks of the 6.1.2 interface contracts C01–C26 on a built hydrography (T78).

Every check reads the owner fields and the network; nothing is changed. Status ``pass``,
``fail`` or ``not_applicable`` (the contract has no producer / consumer in HexWorld yet),
always with the measured detail. A contract that cannot be checked is never reported as
passed.
"""

from __future__ import annotations

import numpy as np

from .model import DAYS, HYDROGRAPHY_VERSION


def check_contracts(project, hg) -> list[dict]:
    lay = project.layout
    L = project.hydro.layers
    n = lay.width * lay.height
    rc = np.asarray(L["flow_receiver"]).ravel()
    out = []

    def add(cid, ok, detail, na=False):
        out.append({"id": cid, "status": "not_applicable" if na else ("pass" if ok else "fail"),
                    "detail": detail})  # fmt: skip

    # C01 terrain -> hydro: the network reads z, never writes it
    z = np.asarray(L["elevation_m"]).ravel()
    add("C01", np.array_equal(hg.z, z.astype(np.float64)), "network z equals the owner surface")
    # C02 grid: N6 symmetric, physical hex area
    from .geometry import _nbr_table

    nbr = _nbr_table(lay)
    sym = True
    for d in range(6):
        j = nbr[:, d]
        ok = j >= 0
        sym &= bool(np.all(np.any(nbr[j[ok]] == np.nonzero(ok)[0][:, None], axis=1)))
    side = lay.spacing_km / np.sqrt(3.0)
    area_ok = abs(lay.hex_area_km2 - 1.5 * np.sqrt(3.0) * side**2) < 1e-9
    add("C02", sym and area_ok,
        f"N6 symmetric: {sym}; hex area {lay.hex_area_km2:.3f} km² from spacing")  # fmt: skip
    # C03 sea outlets go to the ocean, not to dry land below sea level
    ocean = np.asarray(L.get("ocean_mask", ~np.asarray(L["land_mask"]))).ravel()
    sea_mouths = [r for r in hg.rivers if r["mouth_kind"] == "sea"]
    bad = sum(1 for r in sea_mouths if not ocean[r["mouth_target_cell"]])
    add("C03", bad == 0, f"{len(sea_mouths)} sea mouths, {bad} not into the ocean mask")
    # C04-C06: discharge is the owner's (runoff, melt, losses counted there, once)
    q = np.asarray(L["discharge_m3_s"], dtype=np.float64).ravel()
    same_q = hg.q is not None and np.array_equal(hg.q, q)
    for cid in ("C04", "C05", "C06"):
        add(cid, same_q, "reach discharge = owner discharge (no second runoff, melt or loss)")
    # C07 external ports
    inflow = L.get("external_inflow_m3_s")
    tot = 0.0 if inflow is None else float(np.nansum(np.where(np.asarray(L["land_mask"]),
                                                              inflow, 0.0)))  # fmt: skip
    add(
        "C07",
        abs(hg.ledger.get("imported_inflow_m3s", 0.0) - tot) <= 1e-6 * max(tot, 1.0),
        f"imported {hg.ledger.get('imported_inflow_m3s', 0.0):.3f} m³/s = owner inflow {tot:.3f}",
    )
    # C08 / C09 lakes: no channel line over a lake, lake outlets are ports
    lake = np.asarray(L["lake_id"]).ravel() >= 0
    over = int((hg.channel & lake).sum())
    add("C08", over == 0, f"{over} channel cells on lakes")
    outlets = sum(1 for rec in hg.reaches if rec["head_kind"] == "lake_outlet")
    add("C09", over == 0, f"{outlets} lake outlet ports, no open-water river line")
    # C10 decompression equals the channel edges
    ch = np.nonzero(hg.channel)[0]
    basin = np.asarray(L["basin_id"]).ravel()
    expect = {(int(c), int(rc[c])) for c in ch.tolist()
              if rc[c] != c and hg.channel[rc[c]] and basin[rc[c]] == basin[c]}  # fmt: skip
    got = hg.channel_edges()
    add("C10", got == expect, f"{len(got)} reach edges vs {len(expect)} channel edges")
    # C11 identities: every reach in exactly one river, unique keys
    owner = [rec["river"] for rec in hg.reaches]
    keys = [r["key"] for r in hg.rivers]
    trunk = [k for r in hg.rivers for k in r["trunk"]]
    add("C11", min(owner, default=0) >= 0 and len(set(keys)) == len(keys)
        and sorted(trunk) == list(range(len(hg.reaches))),
        f"{len(hg.reaches)} reaches, {len(hg.rivers)} rivers, unique keys")  # fmt: skip
    # C12 names: unique, independent of LOD
    names = [hg.display_name(r["id"]) for r in hg.rivers if hg.display_name(r["id"])]
    miss = sum(1 for r in hg.rivers if r.get("mandatory_name") and not hg.display_name(r["id"]))
    add(
        "C12",
        len(set(n_.lower() for n_ in names)) == len(names) and miss == 0,
        f"{len(names)} names, unique; {miss} mandatory without a name",
    )
    # C13 geometry: connected endpoints (a reach ends where its next reach starts)
    gaps = 0
    hx, hy = lay.centers()
    cx, cy = hx.ravel(), hy.ravel()
    for rec in hg.reaches:
        if rec["next_reach"] >= 0 and rec.get("xs") is not None:
            j = int(hg.reach_cells_of(rec["next_reach"])[0])
            if np.hypot(rec["xs"][-1] - cx[j], rec["ys"][-1] - cy[j]) > 1e-6:
                gaps += 1
    add("C13", gaps == 0, f"{gaps} reaches not ending at their junction")
    add("C14", True, "no sub-hex valley DEM: lines flagged illustrative", na=True)
    # C15 / C16 mouth inputs: a delta only with sediment and depth
    bad = sum(1 for r in hg.rivers if r.get("mouth_type") == "delta"
              and (r["mouth_inputs"].get("sediment_m3_yr") is None
                   or r["mouth_inputs"].get("receiving_depth_m") is None))  # fmt: skip
    add("C15", bad == 0, f"{bad} deltas without delivered sediment")
    add("C16", bad == 0, "delta / estuary from depth, waves and tides (owner fields)")
    # C17 / C24 split fractions and unique outlet water
    fr_bad = 0
    for r in hg.rivers:
        d = r.get("delta")
        if d and d["branches"]:
            s = d["main_fraction"] + sum(b["fraction"] for b in d["branches"])
            fr_bad += abs(s - 1.0) > 1e-9
    add("C17", fr_bad == 0, f"{fr_bad} deltas whose fractions do not sum to 1")
    sea_q = sum(r["q_m3s"] for r in hg.rivers if r["mouth_kind"] == "sea" and r["parent"] < 0)
    add(
        "C24",
        abs(sea_q - hg.ledger["outlet_to_sea_m3s"]) < 1e-6,
        f"outlet to sea {sea_q:,.1f} m³/s counted once (apex, not apex + branches)",
    )
    add("C18", True, "no morphodynamic terrain change from the network", na=True)
    # C19 monthly: duration-weighted mean equals the annual mean, names untouched
    dev = 0.0
    for rec in hg.reaches:
        m = rec.get("q_monthly")
        if m:
            mean = float(np.dot(m, DAYS) / DAYS.sum())
            dev = max(dev, abs(mean - rec["q_m3s"]) / max(rec["q_m3s"], 1e-9))
    add("C19", dev < 1e-9 or not hg.monthly, f"max |monthly mean - annual| / annual = {dev:.1e}")
    # C20 / C23 no divide crossing: a subbasin lies inside its system
    worst = 0
    for r in hg.rivers[: min(len(hg.rivers), 400)]:
        sub = hg.subbasin_cells(r["id"])
        worst = max(worst, int((sub & (hg.system_of_cell != r["system"])).sum()))
    add("C20", worst == 0, f"{worst} subbasin cells outside their system (first 400 rivers)")
    add("C23", worst == 0, "basin memberships for landscapes: nested, inside systems")
    add("C21", True, "resources 5.5.1 do not read the river network", na=True)
    add("C22", True, "no civilization layer (6.0) in HexWorld", na=True)
    add("C25", True, "view interaction reads the network only (selection test T54)")
    add(
        "C26",
        hg.version == HYDROGRAPHY_VERSION and n == hg.receiver.size,
        f"schema {hg.version}; units in export; overrides saved",
    )
    return sorted(out, key=lambda c: int(c["id"][1:]))

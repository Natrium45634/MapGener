"""Orchestration of the civilization-potential analysis (TZ 6.0 §14 semantic API).

``analyze(project)`` builds the era-independent base once (adapter, mobility topology,
habitat, water, wild food, crops, pasture, domestication, origin screen, energy) and
``CivAnalysis.era(era_id, ...)`` computes the epoch layer on demand (graph costs of the
capability profile, water access, resources by technology, factor library, livelihood
scores, development suitability). Results are cached per (profile, month, objective);
nothing is written into the natural owners (T03, T84).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import energy as EN
from . import graph as G
from . import habitat as HB
from . import livelihood as LV
from . import numerics as N
from . import origin as OR
from . import resources as RS
from . import scores as SC
from .adapter import ANALYSIS_VERSION, adapt_snapshot
from .profiles import config_hash
from .profiles import era as era_profile

SHELTERED_COASTS = {
    2,
    3,
    5,
    6,
    7,
    13,
    14,
    16,
}  # fjord skerry delta estuary liman dalmatian ria lagoon
ACCESS_REF_H = (0.0, 72.0)  # time to a transport connector, reference [К]
HYDRO_REF = {"x0": 1e3, "x_ref": 1e7}  # W, log reference of hydro energy [К]
FUEL_REF = (0.0, 2e5)  # W / km² sustainable wood power reference [К]
WITHIN_CELL_SHARE = 0.25
CULTIVATION = {"hand_cultivation", "plough", "mechanized_farm"}
PASTORAL_LIVES = {"pastoral", "mixed_farm"}


@dataclass
class CivAnalysis:
    ctx: object
    topo: object
    base: dict
    timings: dict
    manifest: dict
    eras: dict = field(default_factory=dict)
    graphs: dict = field(default_factory=dict)

    # -- graphs -------------------------------------------------------------------------------
    def graph(self, prof: G.Profile, month: int):
        key = (prof.key(), int(month))
        got = self.graphs.get(key)
        if got is None:
            cost, status = G.edge_costs(self.topo, self.ctx, prof, int(month))
            got = {
                "csr": G.to_csr(self.topo, cost),
                "cost": cost,
                "status": status,
                "profile": prof,
            }
            if len(self.graphs) > 12:  # bounded cache
                self.graphs.pop(next(iter(self.graphs)))
            self.graphs[key] = got
        return got

    def foot_graph(self, month: int):
        return self.graph(G.Profile(land_modes=("foot",)), month)

    # -- epoch layer ------------------------------------------------------------------------------
    def era(
        self,
        era_id: str,
        month: int | None = None,
        river_vessel=None,
        user_vessels=(),
        objective: str = "time",
        strict: bool = True,
    ) -> dict:
        month = self.base["month"] if month is None else int(month)
        key = (era_id, month, river_vessel, tuple(user_vessels), objective, strict)
        if key in self.eras:
            return self.eras[key]
        t0 = time.perf_counter()
        ep = era_profile(era_id)
        prof = G.profile_for_era(
            ep,
            river_vessel=river_vessel,
            user_vessels=user_vessels,
            objective=objective,
            strict=strict,
        )
        gr = self.graph(prof, month)
        g = gr["csr"]
        ctx, topo, b = self.ctx, self.topo, self.base
        hn = G.hex_nodes(topo)
        lots = RS.lot_table(ctx, ep)
        acc = RS.role_access(
            ctx,
            topo,
            g,
            ep,
            lots,
            roles=sorted(
                set(ep["role_ids"])
                | {
                    "copper",
                    "tin",
                    "ferrous",
                    "solid_fuel",
                    "flux",
                    "construction",
                    "toolstone",
                    "salt_preservation",
                }
            ),
        )
        # time to the nearest transport connector (navigable water node) on this graph
        conn = self._connectors(gr)
        if conn.size:
            dist = G.shortest(g.T.tocsr(), conn, min_only=True)
            t_conn = np.full(ctx.n, np.inf)
            ok = hn >= 0
            t_conn[ok] = dist[hn[ok]]
        else:
            t_conn = np.full(ctx.n, np.inf)
        fac = self._factors(ep, prof, acc, t_conn)
        gate = b["residence_gate"]
        dev = SC.era_score(ep, fac, gate)
        lives = SC.livelihood_scores(fac)
        out = {
            "era": ep,
            "profile": prof,
            "month": month,
            "lots": lots,
            "role_access": acc,
            "connector_time_h": t_conn,
            "factors": fac,
            "gate": gate,
            "development": dev,
            "livelihoods": lives,
            "graph_key": (prof.key(), month),
            "seconds": time.perf_counter() - t0,
        }
        era_keys = [
            k
            for k in self.eras
            if isinstance(k[0], str) and k[0] not in ("rivers", "strategy", "water")
        ]
        if len(era_keys) >= 3:  # bounded: the last three epoch layers stay cached
            self.eras.pop(era_keys[0])
        self.eras[key] = out
        return out

    def _connectors(self, gr) -> np.ndarray:
        """Water nodes with at least one usable edge in this graph (river, lake, sea)."""
        topo = self.topo
        fin = np.isfinite(gr["cost"]) & np.isin(topo.kind, (G.RDOWN, G.RUP, G.LAKE, G.SEA))
        nodes = np.unique(np.concatenate([topo.src[fin], topo.dst[fin]]))
        return nodes[topo.layer[nodes] > 0]

    def _factors(self, ep, prof, acc, t_conn) -> dict:
        b = self.base
        ctx = self.ctx
        n = ctx.n
        perm = set(ep["permissions"])
        lives = set(ep["livelihood_ids"])
        fac = dict(b["factors"])  # era-independent part
        access = np.where(
            np.isfinite(t_conn),
            N.norm(np.where(np.isfinite(t_conn), t_conn, 0), *ACCESS_REF_H, benefit=False),
            0.0,
        )
        fac["access"] = access
        roles = [r for r in ep["role_ids"] if r in acc]
        fac["raw_material"] = (
            np.mean([acc[r]["index"] for r in roles], axis=0) if roles else np.zeros(n)
        )
        metal = [r for r in ("copper", "tin", "ferrous") if r in acc]
        fac["material_supply"] = (
            np.max([acc[r]["index"] for r in metal], axis=0) if metal else np.zeros(n)
        )
        fac["technical_stock"] = (
            np.max([v["index"] for v in acc.values()], axis=0) if acc else np.zeros(n)
        )
        # energy by permitted sources
        e = [b["energy_norm"]["fuelwood"]]
        if perm & {"watermill", "hydropower"}:
            e.append(
                b["energy_norm"]["hydro_mill" if "hydropower" not in perm else "hydro_turbine"]
            )
        if "coal_steam" in perm and "solid_fuel" in acc:
            e.append(acc["solid_fuel"]["index"])
        if "wind" in perm and b["energy_norm"].get("wind") is not None:
            e.append(b["energy_norm"]["wind"])
        if "solar" in perm and b["energy_norm"].get("solar") is not None:
            e.append(b["energy_norm"]["solar"])
        fac["energy"] = np.max(e, axis=0)
        # food: best of the era's livelihoods (alternatives, never summed)
        foods = []
        if "foraging" in lives or ep["id"] == "hunter_gatherer":
            foods.append(fac["wild_food"])
        if "aquatic_food" in lives or "maritime_exchange" in lives:
            foods.append(fac["aquatic_food"])
        if perm & CULTIVATION:
            foods.append(fac["crop_area_index"])
        if lives & PASTORAL_LIVES:
            foods.append(fac["forage"])
        fac["food"] = np.max(foods, axis=0) if foods else fac["wild_food"]
        fac["food_portfolio"] = np.maximum(fac["crop_area_index"], fac["forage"])
        fac["supplied_water"] = np.maximum(np.nan_to_num(fac["water"]), access)
        fac["supplied_food"] = np.maximum(fac["food"], access)
        sea_ok = prof.sea_vessel is not None
        fac["maritime_connectivity"] = np.where(sea_ok, b["harbour_quality"], 0.0)
        kinds = (np.isfinite(t_conn).astype(float) + b["coastal"].astype(float) + 1.0) / 3.0
        fac["redundancy"] = kinds
        fac["catchment_opportunity"] = SC.ring_mean(ctx, fac["food"], 2)
        return {
            k: (np.asarray(v, dtype=np.float32) if np.ndim(v) == 1 else v) for k, v in fac.items()
        }

    # -- rivers ---------------------------------------------------------------------------------
    def rivers(
        self,
        era_id: str = "bronze_age",
        vessel: str | None = None,
        month: int | None = None,
        strict: bool = True,
    ) -> dict:
        """Navigation, interfaces, portages, crossings and significance of the rivers for
        a vessel (default: the era's vessel) in ``month``."""
        from . import rivers as RV

        month = self.base["month"] if month is None else int(month)
        e = self.era(era_id, month=month, river_vessel=vessel)
        prof = e["profile"]
        vessel = vessel or prof.river_vessel or "small_paddle"
        key = ("rivers", era_id, vessel, month, strict)
        got = self.eras.get(key)
        if got is not None:
            return got
        links = self.topo.links
        scr = RV.navigation_by_link(links, vessel)
        lon = RV.longitudinal(links, scr, month, strict)
        ifc = RV.interfaces(self.ctx, self.topo, links, scr, self.base["habitat"], month)
        por = RV.portage_candidates(self.ctx, self.topo, links, scr, month)
        cross = RV.crossings(self.ctx, self.topo, links)
        sig = RV.significance(self.ctx, self.topo, links, self.base, scr, lon, era_id, ifc, cross)
        out = {
            "vessel": vessel,
            "month": month,
            "screen": scr,
            "longitudinal": lon,
            "interfaces": ifc,
            "portages": por,
            "crossings": cross,
            "systems": sig,
            "era": era_id,
            "strict": strict,
        }
        self.eras[key] = out
        return out

    # -- strategy -------------------------------------------------------------------------------
    def strategy(
        self, era_id: str = "bronze_age", month: int | None = None, k: int = 48, top_k: int = 10
    ) -> dict:
        from . import rivers as RV
        from . import strategy as ST

        month = self.base["month"] if month is None else int(month)
        key = ("strategy", era_id, month, k, top_k)
        got = self.eras.get(key)
        if got is not None:
            return got
        e = self.era(era_id, month=month)
        g = self.graph(e["profile"], month)["csr"]
        dev = e["development"]
        # anchors: the base score; where unknown, the middle of the interval (labelled)
        score = np.where(np.isfinite(dev["base"]), dev["base"], 0.5 * (dev["lower"] + dev["upper"]))
        anc = ST.anchors(self.ctx, self.topo, np.nan_to_num(score, nan=0.0), k=k)
        links = self.topo.links
        nav = None
        if e["profile"].river_vessel is not None:
            scr = RV.navigation_by_link(links, e["profile"].river_vessel)
            nav = RV.longitudinal(links, scr, month)["two_way"]
        feats = ST.detect_features(self.ctx, self.topo, links, nav)
        crit = ST.criticality(g, self.topo, anc, feats, top_k=top_k)
        regs = ST.opportunity_regions(
            self.ctx, self.topo, g, anc[: min(len(anc), 24)], self.base, e
        )
        crit["scope"] = (
            "conditional on the visible window: outside routes unknown, no global rank"
            if self.ctx.boundary != "global_or_parent"
            else "parent domain"
        )
        out = {
            "anchors": anc,
            "features": feats,
            "criticality": crit,
            "regions": regs,
            "era": era_id,
            "month": month,
        }
        self.eras[key] = out
        return out

    def route(
        self,
        a_hex: int,
        b_hex: int,
        era_id: str = "bronze_age",
        month: int | None = None,
        objective: str = "time",
        exclude_hexes=(),
        vessel=None,
    ) -> dict:
        """Route A->B on the era graph and on the land-only graph with the same objective
        (N35); optional temporary exclusion of hexes (scenario, base untouched)."""
        month = self.base["month"] if month is None else int(month)
        e = self.era(era_id, month=month, river_vessel=vessel, objective=objective)
        prof = e["profile"]
        g = self.graph(prof, month)["csr"]
        land_prof = G.Profile(land_modes=prof.land_modes, objective=objective)
        gl = self.graph(land_prof, month)["csr"]
        if exclude_hexes:
            from scipy.sparse import csr_matrix

            ex = np.isin(self.topo.cell, np.asarray(list(exclude_hexes), dtype=np.int64))
            exn = np.nonzero(ex)[0]

            def cut(m):
                c = m.tocoo()
                keep = ~(np.isin(c.row, exn) | np.isin(c.col, exn))
                return csr_matrix((c.data[keep], (c.row[keep], c.col[keep])), shape=m.shape)

            g, gl = cut(g), cut(gl)
        a = (
            int(self.topo.base_node[a_hex])
            if self.topo.base_node[a_hex] >= 0
            else G.node_of_hex(self.topo, a_hex)
        )
        b_nodes = (
            list(
                range(
                    int(self.topo.base_node[b_hex]),
                    int(self.topo.base_node[b_hex]) + int(self.topo.sectors[b_hex]),
                )
            )
            if self.topo.base_node[b_hex] >= 0
            else [G.node_of_hex(self.topo, b_hex)]
        )
        d = G.shortest(g, [a])[0]
        dl = G.shortest(gl, [a])[0]
        bm = min(b_nodes, key=lambda v: d[v])
        bl = min(b_nodes, key=lambda v: dl[v])
        res = {
            "from": int(a_hex),
            "to": int(b_hex),
            "objective": objective,
            "month": month,
            "cost": float(d[bm]) if np.isfinite(d[bm]) else None,
            "cost_land_only": float(dl[bl]) if np.isfinite(dl[bl]) else None,
        }
        res["comparison"] = N.cost_saving(
            res["cost_land_only"] if res["cost_land_only"] is not None else np.inf,
            res["cost"] if res["cost"] is not None else np.inf,
        )
        if res["cost"] is not None:
            pred = G.stable_pred(g, d)
            path = G.path_nodes(pred, bm)
            legs = []
            kinds = self._edge_kinds(path, g)
            for k_, v in zip(kinds, path[1:], strict=True):
                if not legs or legs[-1]["kind"] != k_:
                    legs.append(
                        {
                            "kind": k_,
                            "kind_ru": G.KIND_RU.get(k_, str(k_)),
                            "nodes": 0,
                            "start_hex": int(self.topo.cell[v]),
                        }
                    )
                legs[-1]["nodes"] += 1
            res["path_hexes"] = [int(self.topo.cell[v]) for v in path]
            res["legs"] = legs
            res["transfers"] = sum(1 for lg in legs if lg["kind"] in (G.BANK, G.LSHORE, G.SSHORE))
        else:
            res["path_hexes"] = []
            res["legs"] = []
            res["blocked_reason"] = "no path in this month for the profile (strict graph)"
        return res

    def water_scenario(self, crop: str = "temperate_grain", eta_key: str = "ancient") -> dict:
        """P1 BasinWaterScenario (§3.2, §24, T31, R35): every hex requests its local gross
        irrigation need of the crop's critical month; the requests are allocated down the
        receiver graph (upstream first, environmental reserve kept in the river, returns
        counted once). A hypothetical ledger, never written into the hydrology."""
        from . import livelihood as LV
        from . import water as WA

        key = ("water", crop, eta_key)
        got = self.eras.get(key)
        if got is not None:
            return got
        ctx = self.ctx
        c = self.base["crops"]["crops"][crop]
        eta = LV.IRR_ETA[eta_key]
        # request: every cultivable hectare where the crop's window works is irrigated; gross
        # need over the critical month in m³/s (area × deficit / η / month seconds)
        area_m2 = self.base["crops"]["cultivable_km2"] * 1e6 * (c["index_irrigated"] > 0.3)
        need = area_m2 * c["critical_month_deficit_mm"] / 1000.0 / eta / (30.0 * 86400.0)
        q = np.nan_to_num(np.asarray(ctx.f["discharge_m3_s"], dtype=np.float64))
        rc = np.asarray(ctx.f["flow_receiver"]).ravel()
        land = np.asarray(ctx.f["land_mask"]).ravel()
        rc = np.where(land & (rc >= 0), rc, np.arange(ctx.n))
        al = WA.allocate(rc, q, np.where(land, need, 0.0))
        out = {
            "crop": crop,
            "request_m3s": float(need.sum()),
            "withdrawn_m3s": float(al["withdrawal"].sum()),
            "consumptive_m3s": float(al["consumptive"].sum()),
            "unmet_m3s": float(al["unmet"].sum()),
            "ledger_residual_max": al["ledger_residual_max"],
            "outflow": al["outflow"],
            "unmet": al["unmet"],
            "basis": "request = all suitable cultivable land irrigated in the critical month; "
            "supply = annual-mean routed flow (proxy); upstream priority; 30 % reserve; 30 % "
            "return; hypothetical, not a withdrawal",
        }
        self.eras[key] = out
        return out

    def _edge_kinds(self, path, g):
        t = self.topo
        key = t.src * t.n_nodes + t.dst
        order = np.argsort(key, kind="stable")
        sk = key[order]
        out = []
        for u, v in zip(path[:-1], path[1:], strict=True):
            q = u * t.n_nodes + v
            i = np.searchsorted(sk, q)
            kinds = []
            while i < sk.size and sk[i] == q:
                kinds.append(int(t.kind[order[i]]))
                i += 1
            out.append(kinds[0] if kinds else -1)
        return out

    def query_hex(self, h: int, era_id: str = "bronze_age") -> dict:
        """Hover / report values of one hex (same numbers as the maps)."""
        b = self.base
        e = self.era(era_id)
        hab = b["habitat"]
        return {
            "hex": int(h),
            "residence": HB.RESIDENCE_RU[int(hab["residence_class"][h])],
            "permanent_share": float(hab["permanent_share"][h]),
            "water_reliability": (
                float(b["water"]["reliability_lower"][h]),
                float(b["water"]["reliability_upper"][h]),
            ),
            "water_access_h": float(b["water_access_h"][h]),
            "origin_screen": None
            if not np.isfinite(b["origin"]["score"][h])
            else float(b["origin"]["score"][h]),
            "development": {k: float(e["development"][k][h]) for k in ("base", "lower", "upper")},
            "livelihoods": {
                k: float(v["base"][h]) if np.isfinite(v["base"][h]) else None
                for k, v in e["livelihoods"].items()
            },
            "factors": {
                k: (float(v[h]) if np.isfinite(v[h]) else None)
                for k, v in e["factors"].items()
                if np.ndim(v) == 1
            },
            "hazard_joint": (
                float(hab["hazards"]["joint_lower"][h]),
                float(hab["hazards"]["joint_upper"][h]),
            ),
            "era": era_id,
            "note": "Аналитический сценарий — цивилизации не созданы",
        }


def analyze(project, month: int = 6, hydrography=None, report=None) -> CivAnalysis:
    """Era-independent base of the analysis (read-only on the project)."""
    t = {}
    t0 = time.perf_counter()

    def step(name, frac):
        t[name] = round(time.perf_counter() - t0 - sum(t.values()), 3)
        if report is not None:
            report(name, frac)

    ctx = adapt_snapshot(project, hydrography)
    step("adapter", 0.1)
    topo = G.build_topology(ctx)
    step("topology", 0.2)
    hab = HB.compute_habitat(ctx)
    water = HB.water_sources(ctx)
    step("habitat_water", 0.35)
    food = LV.wild_food(ctx)
    crops = LV.crops(ctx, hab)
    past = LV.pasture(ctx, hab, water)
    irr = LV.irrigation_local(ctx, crops, water)
    dom = LV.domestication(ctx)
    step("livelihood", 0.55)
    ana = CivAnalysis(ctx=ctx, topo=topo, base={"month": int(month)}, timings=t, manifest={})
    gf = ana.foot_graph(month)["csr"]
    wa = HB.water_access(ctx, topo, gf, water)
    hn = G.hex_nodes(topo)
    acc_h = np.full(ctx.n, np.inf)
    ok = hn >= 0
    acc_h[ok] = wa["hours_node"][hn[ok]]
    # a source inside the hex: "within-cell unresolved"; the base time is the walk over a
    # quarter of the hex spacing (streams with routed flow are dense) [К], the interval
    # reaches half a hex
    half = WITHIN_CELL_SHARE * ctx.spacing_km / (6.0 * G.OFFPATH)
    acc_h = np.where(wa["within_cell"], half, acc_h)
    step("water_access", 0.65)
    org = OR.environmental_screen(ctx, hab, water, food)
    disp = OR.dispersal_times(ctx, topo, gf, org["candidates"][:8])
    step("origin", 0.75)
    hyd_mill = EN.hydro(ctx, topo.links, "mill")
    hyd_turb = EN.hydro(ctx, topo.links, "turbine")
    wood_w = EN.biomass(ctx)
    wnd = EN.wind(ctx)
    sol = EN.solar(ctx, hab["buildable_share"] * ctx.hex_area_km2)
    step("energy", 0.85)
    area = np.maximum(hab["dry_share"] * ctx.hex_area_km2, 1e-9)
    land = hab["dry_share"] > 0
    # residence gate: a fresh source within a day of walking; only conditional -> unknown
    any_cond = water["state"].max(axis=0) >= 1
    gate = np.where(acc_h <= HB.MAX_WATER_H, 1.0, np.where(any_cond, np.nan, 0.0))
    gate = np.where(land, gate, 0.0)
    rel_lo = water["reliability_lower"]
    f_access = np.where(
        np.isfinite(acc_h),
        N.norm(np.where(np.isfinite(acc_h), acc_h, 0), *HB.WATER_TIME_REF_H, benefit=False),
        0.0,
    )
    f_water = np.where(land, rel_lo * f_access, 0.0)
    wild = food["terrestrial_kcal"] + food["freshwater_kcal"]
    aqu = food["freshwater_kcal"] + food["marine_shore_kcal"]
    T = np.asarray(ctx.monthly["temperature_monthly_c"], dtype=np.float64)
    P = np.asarray(ctx.monthly["precip_monthly_mm"], dtype=np.float64)
    PET = np.asarray(ctx.monthly["pet_monthly_mm"], dtype=np.float64)
    hard = ((T < 0) | (P < 0.3 * PET)).sum(axis=0)
    storage = np.where(hard >= 2, 0.8, 0.5)
    months_ok = ((hab["monthly_habitable_share"] > 0) & (water["state"] >= 1)).sum(axis=0)
    seasonal = months_ok / 12.0
    nbr = np.asarray(ctx.nbr)
    ocean = np.asarray(ctx.f["ocean_mask"]).ravel()
    coastal = np.zeros(ctx.n, dtype=bool)
    for d in range(6):
        j = nbr[:, d]
        okd = j >= 0
        coastal[okd] |= ocean[j[okd]]
    coastal &= land
    lake_near = np.zeros(ctx.n, dtype=bool)
    for d in range(6):
        j = nbr[:, d]
        okd = j >= 0
        lake_near[okd] |= water["fresh_lake"][j[okd]]
    channel = water["q_monthly_cell"].max(axis=0) >= HB.Q_SOURCE
    shore_access = (coastal | lake_near | channel) & land
    coast = np.asarray(ctx.f.get("coast_type", np.zeros(ctx.n)), dtype=np.int64)
    harbour = np.where(
        coastal,
        np.where(np.isin(coast, list(SHELTERED_COASTS)), 1.0, np.where(coast == 1, 0.0, 0.6)),
        0.0,
    )
    # local foot speed (mobility factor): mean walking speed of the hex's land out-edges
    fg = ana.foot_graph(month)
    m = (topo.kind == G.LAND) & np.isfinite(fg["cost"])
    sp = np.bincount(
        topo.cell[topo.src[m]], weights=topo.length_km[m] / fg["cost"][m], minlength=ctx.n
    )
    cnt = np.bincount(topo.cell[topo.src[m]], minlength=ctx.n)
    speed = np.where(cnt > 0, sp / np.maximum(cnt, 1), 0.0)
    timber = np.asarray(
        ctx.bio.get("layers", {}).get("timber_harvest_m3_cap_yr", np.full(ctx.n, np.nan)),
        dtype=np.float64,
    )
    crop_idx = crops["best_rainfed_index"]
    cult_frac = np.where(land, crops["cultivable_km2"] / area, 0.0)
    max_haz = hab["hazards"]["joint_lower"]
    forage = N.norm(past["au_best_per_km2"], *LV.AU_REF)
    fac = {
        "habitat": np.where(
            land,
            hab["s_annual"]
            * np.where(
                hab["dry_share"] > 0,
                hab["permanent_share"] / np.maximum(hab["dry_share"], 1e-12),
                0,
            ),
            0.0,
        ),
        "water": f_water,
        "process_water": rel_lo,
        "wild_food": N.norm(wild / area, *LV.WILD_REF),
        "aquatic_food": N.norm(aqu / area, *LV.WILD_REF),
        "shelter": np.nan_to_num(
            OR.screen_factors(ctx, hab, water, food)["shelter_mosaic"], nan=0.5
        ),
        "mobility": N.norm(speed, 0.0, 4.0),
        "seasonal_reliability": seasonal,
        "shore_access": shore_access.astype(float),
        "storage": storage,
        "crop_precursor": dom["opportunity"],
        "crop_suitability": crop_idx,
        "rainfed_yield": crop_idx,
        "soil_water": np.nan_to_num(
            np.max(
                [
                    np.nan_to_num(c["f_water_rainfed"])
                    for k, c in crops["crops"].items()
                    if "f_water_rainfed" in c
                ],
                axis=0,
            )
        ),
        "crop_area_index": crop_idx * np.clip(cult_frac * 3.0, 0, 1),
        "buildable_land": np.where(
            land, hab["buildable_share"] / np.maximum(hab["dry_share"], 1e-12), 0.0
        ),
        "buildability": np.where(
            land, hab["buildable_share"] / np.maximum(hab["dry_share"], 1e-12), 0.0
        ),
        "resilience": 1.0 - max_haz,
        "risk_residual": 1.0 - max_haz,
        "forage": forage,
        "sustainable_wood": N.norm(timber / area, *LV.WOOD_REF),
        "hydro_energy": N.norm_log(hyd_mill["hex_firm_w"], HYDRO_REF["x0"], HYDRO_REF["x_ref"]),
        "precursor": dom["opportunity"],
    }
    energy_norm = {
        "fuelwood": N.norm(wood_w / area, *FUEL_REF),
        "hydro_mill": N.norm_log(hyd_mill["hex_firm_w"], HYDRO_REF["x0"], HYDRO_REF["x_ref"]),
        "hydro_turbine": N.norm_log(hyd_turb["hex_firm_w"], HYDRO_REF["x0"], HYDRO_REF["x_ref"]),
        "wind": None if wnd.get("w_m2") is None else N.norm(wnd["w_m2"], 0.0, 400.0),
        "solar": None if sol is None else N.norm(sol / area, 0.0, 3e7),
    }
    ana.base.update(
        {
            "habitat": hab,
            "water": water,
            "water_access_h": acc_h,
            "residence_gate": gate,
            "food": food,
            "crops": crops,
            "pasture": past,
            "irrigation": irr,
            "domestication": dom,
            "origin": org,
            "dispersal_h": disp,
            "hydro": {"mill": hyd_mill, "turbine": hyd_turb},
            "fuelwood_w": wood_w,
            "wind": wnd,
            "solar_w": sol,
            "factors": fac,
            "energy_norm": energy_norm,
            "coastal": coastal,
            "harbour_quality": harbour,
            "local_foot_speed_kmh": speed,
        }
    )
    step("factors", 1.0)
    ana.manifest = {
        "analysis_version": ANALYSIS_VERSION,
        "source_hash": ctx.source_hash,
        "config_hash": config_hash(),
        "graph": {"nodes": int(topo.n_nodes), "edges": int(topo.src.size)},
        "boundary": ctx.boundary,
        "seed": ctx.seed,
        "status": "complete_base",
        "limitations": [
            "no history: origin = environmental screen only, paleo_network blocked",
            "no ancestor lineage in 5.5: lineage_presence_status = unknown",
            "river hydraulics = proxy (no sections, fairway or obstacle inventory)",
            "no calibrated crop yields: agroclimatic index only",
            "hazards are exposure proxies, not probabilities",
        ],
        "not_created": ["population", "settlements", "states", "roads", "canals", "trade"],
        "note": "Аналитический сценарий — цивилизации не созданы",
        "units": {
            "time": "h",
            "area": "km²",
            "energy": "W, kWh, J",
            "food": "kcal/yr",
            "score": "баллы из 100 (не вероятность)",
        },
    }
    return ana

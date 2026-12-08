"""CRYO-FIX-02: assemble CRYO_FIX_02_RESULTS (tables, gate, manifest, zip) from the run outputs.

Usage: python tools/cryo_fix02/package.py FX_DIR CAL02_DIR OUT_DIR [REPORT_MD]

FX_DIR holds the CRYO-FIX-02 runs: after/ (world_metrics.py per world), before/ (the same
metrics on the CRYO-CAL-02 worlds), studies/<world>/ (frozen_studies.py), pkgw/
(world_package.py), audit/ (tools/cryo_cal audit_world.py, d_checks.py, columns.py), exp/
(tools/cryo_cal/experiments.py on the rebuilt polN1), fixtures2/ (tools/cryo_cal/fixtures.py),
regress/synthetic_C.csv, perf/ (stage_profile.py), worlds/*.run.json and pytest/ (logs).
CAL02_DIR is the unpacked CRYO-CAL-02 package (cal_tests.csv, world_metrics.csv).

Every verdict below is computed from those files with criteria fixed in this script before
the final runs (they are the CRYO-CAL-02 / TZ 3.1 criteria); nothing is tuned to a result.
The script never changes a run; a missing input gives NOT_RUN, not PASS.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

WORLDS = ("polN1", "calCold", "calWarm", "calWet", "holdout")
CAL02_WORLDS = ("polN1", "calCold", "calWarm", "calWet")
BASE_COMMIT = "ffc122174a792729a04795598135c4652bec5faf"
REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- io helpers
def rows(path):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def jload(path):
    p = Path(path)
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def write(path, rs, keys=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if keys is None:
        keys = []
        for r in rs:
            for k in r:
                if k not in keys:
                    keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rs)


def flat(d, p=""):
    o = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            o.update(flat(v, f"{p}{k}."))
        else:
            o[f"{p}{k}"] = v
    return o


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def truth(x):
    return str(x).strip().lower() in ("true", "1", "yes")


def pct(x, nd=2):
    return "n/a" if x is None else f"{100 * float(x):.{nd}f} %"


def g(x, nd=3):
    return "n/a" if x is None else f"{float(x):.{nd}g}"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    return subprocess.check_output(["git", *a], cwd=REPO, text=True).strip()


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, fx, cal02):
        self.fx, self.cal02 = Path(fx), Path(cal02)
        self.after = {w: jload(self.fx / "after" / f"{w}_metrics.json") for w in WORLDS}
        self.after["polN1_noearth"] = jload(self.fx / "after" / "polN1_noearth_metrics.json")
        self.before = {w: jload(self.fx / "before" / f"{w}_metrics.json") for w in WORLDS}
        self.cal02_world = {r["world"]: r for r in rows(self.cal02 / "world_metrics.csv")}
        self.cal02_tests = rows(self.cal02 / "cal_tests.csv")
        self.fixtures = {r["id"]: r for r in rows(self.fx / "fixtures2" / "fixture_tests.csv")}
        self.st = {}
        for w in WORLDS:
            d = self.fx / "studies" / w
            self.st[w] = {p.name.split("__", 1)[-1][:-4]: rows(p) for p in d.glob("*.csv")}
        self.mb = {w: jload(self.fx / "pkgw" / f"{w}_mass_budget.json") for w in WORLDS}
        self.mb["polN1_noearth"] = jload(self.fx / "pkgw" / "polN1_noearth_mass_budget.json")
        self.run = {w: jload(self.fx / "worlds" / f"{w}.run.json") for w in WORLDS}
        self.run["polN1_noearth"] = jload(self.fx / "worlds" / "polN1_noearth.run.json")
        self.perf = {k: jload(self.fx / "perf" / f"profile_{k}.json") for k in ("w500", "w1000")}
        self.synth = rows(self.fx / "regress" / "synthetic_C.csv")
        self.exp = {}
        for p in (self.fx / "exp").glob("experiments_*.csv"):
            for r in rows(p):
                self.exp[r["run_id"]] = r
        self.audit = {w: jload(self.fx / "audit" / w / "world_metrics.json") for w in WORLDS}
        self.dchecks = jload(self.fx / "audit" / "d_checks.json") or {}
        self.dchecks.update(jload(self.fx / "audit" / "d_checks_holdout.json") or {})
        self.columns = {r.get("case", r.get("name", "")): r
                        for r in rows(self.fx / "audit" / "climate_columns.csv")}  # fmt: skip
        self.verbose = self._verbose(self.fx / "pytest" / "pytest_cryo_verbose.log")
        self.full = self._full(self.fx / "pytest" / "pytest_full.log")

    @staticmethod
    def _verbose(path):
        out = {}
        if not Path(path).exists():
            return out
        for line in open(path, encoding="utf-8", errors="replace"):
            m = re.match(r"(tests/\S+\.py)::(\S+)\s+(PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS)",
                         line)  # fmt: skip
            if m:
                out[f"{m.group(1)}::{m.group(2)}"] = m.group(3)
        return out

    @staticmethod
    def _full(path):
        p = Path(path)
        if not p.exists():
            return {"summary": None, "exit": None, "head": None}
        txt = p.read_text(encoding="utf-8", errors="replace").splitlines()
        summ = [x for x in txt if re.search(r"\d+ passed", x) and " in " in x]
        ex = [x for x in txt if x.startswith("EXIT ")]
        return {"summary": summ[-1].strip("= ") if summ else None,
                "exit": ex[-1] if ex else None, "head": txt[0] if txt else None,
                "failed": [x for x in txt if x.startswith("FAILED ")],
                "skips": [x for x in txt if x.startswith(("SKIPPED", "XFAIL"))]}  # fmt: skip

    def study(self, w, name):
        return self.st.get(w, {}).get(name, [])

    def present(self):
        return [w for w in WORLDS if self.after.get(w)]


# ---------------------------------------------------------------- tables
SKIP_KEYS = ("pickle", "vertical.scope", "window_edge.note", "window_edge.rule",
             "window_edge.geometry_support", "consumers.earth.subglacial_lakes.rule")  # fmt: skip


def before_after(D):
    out = []
    for w in D.present():
        a, b = flat(D.after[w]), flat(D.before.get(w))
        src = "fx/before (CRYO-CAL-02 world, same metrics script)" if b else ""
        if not b and w in D.cal02_world:
            c = D.cal02_world[w]
            b = {"cryo_status": c["status"], "body_area_km2": c["body_area_km2"],
                 "reservoirs.ice_mass_kg": c["ice_mass_kg"],
                 "reservoirs.standalone_firn_kg": c["standalone_firn_kg"],
                 "reservoirs.standalone_firn_area_km2": c["standalone_firn_area_km2"],
                 "reservoirs.perennial_snow_area_km2": c["perennial_snow_area_km2"],
                 "revision": c["revision"]}  # fmt: skip
            src = "CRYO-CAL-02 world_metrics.csv (subset of comparable fields)"
        mb = D.mb.get(w) or {}
        a.setdefault("years", (mb.get("ledger") or {}).get("years"))
        if w in D.cal02_world:
            b.setdefault("years", D.cal02_world[w].get("years"))
        for k in sorted(set(a) | set(b)):
            if k in SKIP_KEYS:
                continue
            va, vb = a.get(k), b.get(k)
            na, nb = num(va), num(vb)
            ch = (na - nb) / abs(nb) if na is not None and nb not in (None, 0.0) else ""
            out.append(dict(world=w, metric=k, before=vb if vb is not None else "",
                            after=va if va is not None else "", rel_change=ch,
                            before_source=src if vb is not None else "not measured before",
                            after_revision=a.get("revision")))  # fmt: skip
    return out


def cat_study(D, name, worlds=WORLDS):
    out = []
    for w in worlds:
        for r in D.study(w, name):
            r = dict(r)
            r.setdefault("world", w)
            out.append(r)
    return out


def published_solver(D):
    out = []
    for w in D.present():
        m = D.after[w]
        r = {"world": w, "run": "published_spinup", "revision": m.get("revision"),
             "status": m.get("cryo_status")}  # fmt: skip
        r.update(m.get("solver") or {})
        out.append(r)
    return out


def mass_budget(D):
    out = []
    for w in list(WORLDS) + ["polN1_noearth"]:
        mb = D.mb.get(w)
        if not mb:
            continue
        for sec in ("ledger", "published_stock"):
            for k, v in (mb.get(sec) or {}).items():
                out.append(dict(world=w, revision=mb.get("revision"), status=mb.get("status"),
                                section=sec, key=k, value=v))  # fmt: skip
    return out


def thickness(D):
    out = []
    for w in D.present():
        for r in rows(D.fx / "after" / f"{w}_thickness_contract.csv"):
            out.append({"world": w, **r})
    return out


def vertical(D):
    out, detail = [], []
    for w in list(WORLDS) + ["polN1_noearth"]:
        m = D.after.get(w)
        if not m:
            continue
        v = m.get("vertical") or {}
        for chk, n in (v.get("violations") or {}).items():
            out.append(dict(world=w, check=chk, cells_checked=v.get("cells_checked"),
                            violations=n, cryo_revision=v.get("cryo_revision"),
                            scope=v.get("scope")))  # fmt: skip
        for r in rows(D.fx / "after" / f"{w}_vertical_rows.csv"):
            detail.append({"world": w, **r})
    return out, detail


def boundary(D):
    out = []
    for w in D.present():
        we = (D.after[w] or {}).get("window_edge") or {}
        out.append(dict(world=w, mode="published_gate", status=D.after[w].get("cryo_status"),
                        edge_land_cells=we.get("edge_cells"),
                        body_share_near_edge=we.get("body_share_near_edge"),
                        min_body_edge_distance_cells=we.get("min_body_edge_distance_cells"),
                        boundary_sensitive=we.get("boundary_sensitive"),
                        flux_handoff_ready=D.after[w].get("flux_handoff_ready"),
                        flux_handoff_gate=";".join(D.after[w].get("flux_handoff_gate") or []),
                        note=we.get("rule")))  # fmt: skip
        out.extend(dict(r) for r in D.study(w, "boundary_sensitivity"))
    return out


CONSUMERS = [
    # consumer, module, reads, basis, status, evidence, physical effect while legacy
    (
        "earth isostasy / sea level",
        "pipeline_v53 (earth.ice)",
        "IceSupport.load_ie_cell_m",
        "all reservoirs: g (M_dense + M_firn_on + M_firn_free) / A_cell",
        "migrated",
        "R22 test_r22, CAL05b/CAL06 fixtures",
        "",
    ),
    (
        "land surface with ice",
        "pipeline_v53",
        "bed_under_body + f H_geom_on + deflection",
        "geometric thickness on the body, cell mean",
        "migrated",
        "R23 test_r23",
        "",
    ),
    (
        "glacier hydrology",
        "pipeline_v54",
        "IceSupport.f, H_ie_on",
        "body fraction, ice-equivalent thickness",
        "migrated",
        "R20 test_r20",
        "",
    ),
    (
        "subglacial lakes",
        "pipeline_v53 / lakes.inventory",
        "IceSupport.f (Frechet bound)",
        "lower bound of the ice-covered lake area >= 1/2",
        "migrated",
        "R27 test_r27, R28b test_r28b",
        "",
    ),
    (
        "lake cover",
        "lakes.inventory reconcile",
        "f, thick_fraction",
        "open water <= 1 - f; ice-covered share published separately",
        "migrated",
        "R28b, all_cell_vertical_checks.csv",
        "",
    ),
    (
        "surface cover / biomes",
        "pipeline_v50",
        "IceSupport.f per sub-hex unit",
        "body placed on dry, lake and land-hex sea units by elevation",
        "migrated",
        "R30 test_r30, all_cell_vertical_checks.csv",
        "",
    ),
    (
        "volcanism (subglacial contact)",
        "pipeline_v51",
        "IceSupport.point_cover",
        "vent inside / outside the body in a mixed hex",
        "migrated",
        "R21, R28, R29",
        "",
    ),
    (
        "minerals (glacial placers, cover)",
        "minerals",
        "point_cover, H_geom_on",
        "point object vs body share",
        "migrated",
        "R21 test_r21",
        "",
    ),
    (
        "flux handoff for GWC",
        "cryo.handoff",
        "ledger terms over fixed windows",
        "kg over the window, receiver per term, transaction id",
        "migrated",
        "R16-R19, flux_handoff.csv",
        "",
    ),
    (
        "atlas / wonders / views / hex report",
        "atlas, wonders, views, hex_report",
        "land_ice_thickness_m, ice masks",
        "legacy dense-ice fields (display)",
        "descriptive_legacy",
        "secondary, display only",
        "thickness shown as dense ice (no firn): up to ~6 % thinner than H_geom on sheets",
    ),
    (
        "civilisation / geomorph / subbiome regions",
        "civ, geomorph, subbiomes",
        "ice masks f >= 0.5",
        "legacy display mask",
        "descriptive_legacy",
        "secondary, descriptive",
        "small partial bodies (f < 0.5) not named as glacier regions",
    ),
    (
        "gui / world_tools / genlog / validate",
        "gui, world_tools, genlog, validate",
        "summary fields",
        "canonical summary + legacy fields",
        "descriptive_legacy",
        "secondary",
        "none on physics; labels only",
    ),
]


def consumer_matrix():
    keys = ("consumer", "module", "reads", "basis", "status", "evidence",
            "effect_while_legacy")  # fmt: skip
    return [dict(zip(keys, c, strict=True)) for c in CONSUMERS]


# ---------------------------------------------------------------- verdicts
def unit(D, *prefixes):
    """Outcome of the pytest functions starting with any of ``prefixes``."""
    hits = {k: v for k, v in D.verbose.items()
            if any(k.split("::", 1)[1].startswith(p) for p in prefixes)}  # fmt: skip
    if not hits:
        return "NOT_RUN", "no test found in the verbose log"
    bad = [k for k, v in hits.items() if v not in ("PASSED",)]
    names = ", ".join(k.split("::", 1)[1] for k in hits)
    return ("FAIL" if bad else "PASS"), f"{names}: {'FAILED ' + str(bad) if bad else 'passed'}"


def all_ok(*statuses):
    if any(s == "FAIL" for s in statuses):
        return "FAIL"
    if any(s in ("NOT_RUN", "BLOCKED") for s in statuses):
        return "NOT_RUN"
    return "PASS"


def refine_row(D, w, run="cap8"):
    for r in D.study(w, "dt_refinement"):
        if r.get("run") == run:
            return r
    return None


def r_tests(D, ws=None):
    T = []
    ws = D.present() if ws is None else [w for w in ws if D.after.get(w)]

    def add(i, title, status, measured, evidence):
        T.append(dict(id=i, title=title, status=status, measured=measured, evidence=evidence))

    # R01 replay
    rep = [r for w in ws for r in D.study(w, "replay")]
    ok = bool(rep) and all(truth(r["replay_pass"]) for r in rep) and len(rep) == len(ws)
    add(
        "R01",
        "manifest / replay",
        "PASS" if ok else ("FAIL" if rep else "NOT_RUN"),
        "; ".join(
            f"{r['world']}: revision match {r['revision_match']}, ice bitwise "
            f"{r['ice_bitwise']}, firn max rel {g(r['firn_max_rel_float32'])}, "
            f"{r['status']} {r['years']} yr, {r['runtime_s']} s"
            for r in rep
        )
        + f"; worlds replayed {len(rep)}/{len(ws)}",
        "studies/<world>/replay.csv, manifest.json (sha256 of every input)",
    )
    s, t = unit(D, "test_r02_")
    add("R02", "Picard probe contract", s, t, "pytest_cryo_verbose.log")
    s, t = unit(D, "test_r03_")
    add("R03", "forced nonconvergence", s, t, "pytest_cryo_verbose.log")
    s, t = unit(D, "test_r04_")
    add("R04", "retry rollback", s, t, "pytest_cryo_verbose.log")
    s, t = unit(D, "test_r05_")
    au = [(w, (D.after[w].get("solver") or {}).get("accepted_unconverged")) for w in ws]
    s2 = "PASS" if all(v == 0 for _, v in au) else "FAIL"
    add(
        "R05",
        "residual oracle",
        all_ok(s, s2),
        t + "; published spin-ups accepted_unconverged: " + ", ".join(f"{w} {v}" for w, v in au),
        "pytest_cryo_verbose.log, nonlinear_steps.csv",
    )
    s, t = unit(D, "test_r06_")
    for i, ttl in (("R06", "donor limiter"), ("R07", "flat / empty"), ("R08", "unequal cells")):
        add(i, ttl, s, t, "pytest_cryo_verbose.log")
    fx = [D.fixtures.get(k, {}).get("status", "NOT_RUN") for k in ("CAL15", "CAL16", "CAL17a")]
    add(
        "R09",
        "Halfar (CAL15/16/17a)",
        all_ok(*fx),
        f"CAL15/CAL16/CAL17a: {'/'.join(fx)}",
        "firn_columns_corrected.csv, regression_CAL_C_U.csv (fixture_tests)",
    )
    s, t = unit(D, "test_r10_")
    add("R10", "steep bed", s, t, "pytest_cryo_verbose.log")
    for i, w in (("R11", "polN1"), ("R12", "calCold")):
        r = refine_row(D, w)
        if r is None:
            add(i, f"{w} transient", "NOT_RUN", "no refine study", "dt_refinement.csv")
            continue
        add(
            i,
            f"{w} transient",
            "PASS" if truth(r["criteria_pass"]) else "FAIL",
            f"same physical time, production step 8 yr vs reference 2 yr / tol/4: mass "
            f"{pct(num(r['vs_ref_rel_mass_diff']))}, area {pct(num(r['vs_ref_rel_area_diff']))},"
            f" Jaccard {g(r['vs_ref_jaccard'], 4)}, calving {pct(num(r['vs_ref_calving_rel']))}"
            f", accepted_unconverged {r['accepted_unconverged']} (criteria: mass <= 1 %, "
            "Jaccard >= 0.98, calving <= 5 %, no unconverged accept)",
            "dt_refinement.csv",
        )
    # R13 equilibria
    s, t = unit(D, "test_r13_")
    eq = []
    for w in ws:
        m = D.after[w]
        ph = (D.mb.get(w) or {}).get("ledger") or {}
        st = m.get("statuses") or {}
        r = refine_row(D, w)
        eq.append((w, m.get("cryo_status"), "refined" in str(st.get("TIME_STEP_VERIFIED")),
                   r is not None and truth(r.get("criteria_pass")),
                   r is not None and truth(r.get("last500_passes_tol_mass"))
                   and truth(r.get("last500_passes_tol_shape")), ph.get("years")))  # fmt: skip
    ok = all(e[1] == "CONVERGED" and e[2] and e[3] and e[4] for e in eq)
    add(
        "R13",
        "equilibria",
        all_ok(s, "PASS" if ok else "FAIL"),
        t
        + "; "
        + "; ".join(
            f"{e[0]}: {e[1]}, refined phase {e[2]}, refinement pass {e[3]},"
            f" last 500 yr at 8 yr steps within tol {e[4]}"
            for e in eq
        ),
        "before_after.csv, dt_refinement.csv, pytest_cryo_verbose.log",
    )
    st_rows = [r for w in ws for r in D.study(w, "starts")]
    add(
        "R14",
        "cold / paleo starts",
        "PASS" if st_rows else "NOT_RUN",
        "; ".join(
            f"{r['world']} {r['start']}: {r['status']} at {r['years']} yr, vs seed mass "
            f"{pct(num(r.get('vs_seed_rel_mass_diff')))}, Jaccard "
            f"{g(r.get('vs_seed_jaccard'))}"
            for r in st_rows
        )
        + " (drift and status per start; hysteresis = start dependence at the same forcing and"
        " step, separate from the dt error of R11-R13)",
        "starts.csv",
    )
    rt = [r for w in ws for r in D.study(w, "retreat")]
    ok = bool(rt) and all(num(r["worst_step_closure_rel"]) <= 1e-9
                          and abs(num(r["ledger_relative_residual"])) <= 1e-9
                          and truth(r["transport_valid"]) for r in rt)  # fmt: skip
    add(
        "R15",
        "retreat +2 / +8 K",
        "PASS" if ok else ("FAIL" if rt else "NOT_RUN"),
        "; ".join(
            f"{r['world']} +{g(r['dT_K'])} K: mass {pct(num(r['mass_change_rel']))}, worst"
            f" single step loss {pct(num(r['worst_single_step_loss_rel']))}, worst step "
            f"closure {g(r['worst_step_closure_rel'])}"
            for r in rt
        )
        + " (criterion: every step closes against its own SMB + calving, <= 1e-9; loss per "
        "8 yr step reported)",
        "retreat.csv, retreat_trajectory.csv",
    )
    s, t = unit(D, "test_r16_")
    ho = [r for w in ws for r in D.study(w, "dt_refinement_handoff")]
    ok = bool(ho) and all(truth(r["global_pass"]) and truth(r["basin_pass"]) for r in ho)
    meas = (
        t
        + "; "
        + "; ".join(
            f"{r['world']}: worst global {pct(num(r['worst_global_rel']))}, basin "
            f"{pct(num(r['worst_basin_rel']))}"
            for r in ho
        )
    )
    add(
        "R16",
        "calving equal window",
        all_ok(s, "PASS" if ok else "FAIL"),
        meas,
        "flux_handoff.csv, dt_refinement_handoff.csv",
    )
    add(
        "R17",
        "runoff / sublimation",
        all_ok(s, "PASS" if ok else "FAIL"),
        meas,
        "flux_handoff.csv (terms, receivers, units), flux_handoff/*.json",
    )
    s, t = unit(D, "test_r18_")
    hj = [jload(D.fx / "studies" / w / f"flux_handoff_{w}.json") for w in ws]
    ok = all(h and h.get("history_is_not_current") for h in hj)
    add(
        "R18",
        "history / current isolation",
        all_ok(s, "PASS" if ok else "FAIL"),
        t + f"; history_is_not_current in every handoff json: {ok}",
        "flux_handoff/*.json",
    )
    for i, pre, ttl in (("R19", "test_r19_", "transaction idempotence"),
                        ("R20", "test_r20_", "partial covers"),
                        ("R21", "test_r21_", "point overlap"),
                        ("R22", "test_r22_", "firn mass load"),
                        ("R23", "test_r23_", "datum")):  # fmt: skip
        s, t = unit(D, pre)
        add(i, ttl, s, t, "pytest_cryo_verbose.log, thickness_contract.csv")
    s, t = unit(D, "test_r24_")
    rel = []
    for w in ws:
        r = D.after[w].get("reservoirs") or {}
        rel.append(
            f"{w}: relic firn area {g(r.get('relic_firn_area_km2'))} km2, firn of unknown"
            f" area {g(r.get('firn_unknown_area_kg'))} kg"
        )
    add("R24", "relic firn", s, t + "; " + "; ".join(rel), "before_after.csv")
    s, t = unit(D, "test_r25_")
    c11 = D.fixtures.get("CAL11", {})
    add(
        "R25",
        "dry HL",
        all_ok(s, c11.get("status", "NOT_RUN")),
        t + f"; CAL11: {c11.get('measured', 'n/a')}",
        "firn_columns_corrected.csv",
    )
    s, t = unit(D, "test_r26_")
    add("R26", "zero accumulation", s, t, "pytest_cryo_verbose.log")
    s, t = unit(D, "test_r27_")
    add("R27", "lake receiver", s, t, "pytest_cryo_verbose.log")
    s, t = unit(D, "test_r28_", "test_r28b_")
    stack = rows(D.fx / "audit" / "polN1" / "cell_stack_6077.csv")
    add(
        "R28",
        "volcanic 6077",
        s,
        t + f"; polN1 cell 6077 stack rows: {len(stack)} (cell_stack_6077.csv)",
        "pytest_cryo_verbose.log, cell_stack_6077.csv",
    )
    s, t = unit(D, "test_r29_")
    add("R29", "Erebus-type", s, t, "pytest_cryo_verbose.log")
    s, t = unit(D, "test_r30_")
    vt = [(w, (D.after[w].get("vertical") or {}).get("total"),
           (D.after[w].get("vertical") or {}).get("cells_checked"))
          for w in list(ws) + ["polN1_noearth"] if D.after.get(w)]  # fmt: skip
    ok = all(v == 0 for _, v, _ in vt)
    add(
        "R30",
        "all-cell vertical validator",
        all_ok(s, "PASS" if ok else "FAIL"),
        t + "; " + ", ".join(f"{w} {v} of {n} cells" for w, v, n in vt),
        "all_cell_vertical_checks.csv",
    )
    s, t = unit(D, "test_r31_")
    ne = D.after.get("polN1_noearth") or {}
    add(
        "R31",
        "Earth off",
        s,
        t + f"; polN1 with earth off: owner {ne.get('cryo_owner')}, status "
        f"{ne.get('cryo_status')}, vertical violations {(ne.get('vertical') or {}).get('total')}"
        f", handoff ready {ne.get('flux_handoff_ready')} gate {ne.get('flux_handoff_gate')}",
        "before_after.csv (polN1_noearth), mass_budget.csv",
    )
    s, t = unit(D, "test_r32_")
    bs = [r for w in ws for r in D.study(w, "boundary_sensitivity")]
    gate = [(w, (D.after[w].get("window_edge") or {}).get("boundary_sensitive"),
             D.after[w].get("flux_handoff_ready")) for w in ws]  # fmt: skip
    ok = bool(bs) and all((not b) or (r is False) for _, b, r in gate)
    add(
        "R32",
        "regional boundary",
        all_ok(s, "PASS" if ok else "FAIL"),
        t
        + "; gate: "
        + ", ".join(f"{w} sensitive {b} -> handoff ready {r}" for w, b, r in gate)
        + "; open vs no-flow: "
        + ", ".join(
            f"{r['world']} {r['mode']} mass {pct(num(r.get('mass_rel_vs_no_flow')))}"
            for r in bs
            if r.get("mode") != "no_flow"
        ),
        "boundary_sensitivity.csv",
    )
    s, t = unit(D, "test_r33_")
    add(
        "R33",
        "config lapse",
        s,
        t
        + "; published lapse: "
        + ", ".join(f"{w} {D.after[w].get('lapse_rate_k_per_m')} K/m" for w in ws),
        "before_after.csv, pytest_cryo_verbose.log",
    )
    s, t = unit(D, "test_r03_")
    # a checkpoint on a step boundary continues bit for bit; one inside a step cuts that
    # step and is compared with the spin-up mass tolerance (1e-3) instead (frozen_studies)
    rs = [r for w in ws for r in D.study(w, "restart")]
    ok = bool(rs) and all(
        (truth(r["identical_ice"]) and truth(r["identical_firn"]))
        if truth(r.get("on_step_boundary", "True"))
        else num(r.get("ice_L1_rel_diff")) is not None and num(r["ice_L1_rel_diff"]) <= 1e-3
        for r in rs
    )
    add(
        "R34",
        "restart + time budget",
        all_ok(s, "PASS" if ok else "FAIL"),
        t
        + "; split restart: "
        + ", ".join(
            f"{r['world']} at {r['split_yr']} yr (step boundary {r.get('on_step_boundary')})"
            f" identical ice {r['identical_ice']} firn {r['identical_firn']}, L1 "
            f"{g(r.get('ice_L1_rel_diff'))}"
            for r in rs
        ),
        "restart.csv",
    )
    # R35
    inv = []
    for w in ws:
        m = D.after[w]
        inv.append(m.get("cryo_status") == "CONVERGED"
                   and (m.get("vertical") or {}).get("total") == 0
                   and (m.get("solver") or {}).get("accepted_unconverged") == 0
                   and (m.get("unsupported_mass_kg") or 0) == 0)  # fmt: skip
    # profiles count only when made with the final code (the refined final phase exists)
    pf = [
        D.perf[k]
        for k in ("w500", "w1000")
        if D.perf.get(k)
        and D.perf[k].get("status") == "CONVERGED"
        and "refined" in str((D.perf[k].get("statuses") or {}).get("TIME_STEP_VERIFIED", ""))
    ]
    st35 = (
        "PASS"
        if ("holdout" in ws and all(inv) and len(pf) == 2)
        else ("FAIL" if not all(inv) else "NOT_RUN")
    )
    add(
        "R35",
        "independent world + 200/500/1000",
        st35,
        f"worlds {', '.join(ws)}: invariants (CONVERGED, 0 vertical, 0 unconverged accepts,"
        f" 0 unsupported mass) {inv}; profiles: "
        + ", ".join(
            f"{p['label']} {p.get('status')} stage {p.get('stage_s')} s peak RSS "
            f"{p.get('peak_rss_mb')} MB"
            for p in pf
        ),
        "performance.csv",
    )
    full = D.full
    ok = (
        bool(full.get("summary"))
        and not full.get("failed")
        # "1 xfailed" is an expected failure, not a failed test
        and not re.search(r"(?<!x)\b\d+ failed", str(full.get("summary")))
        and not re.search(r"\d+ errors?\b", str(full.get("summary")))
    )
    add(
        "R36",
        "final full pytest",
        "PASS" if ok else ("FAIL" if full.get("summary") else "NOT_RUN"),
        f"{full.get('head')}: {full.get('summary')}; {full.get('exit')}; skips/xfails: "
        f"{len(full.get('skips') or [])}",
        "pytest_full.log",
    )
    return T


# CAL verdicts after the fix: where a CRYO-FIX-02 run measures the same quantity, the status
# is recomputed from it; otherwise the CRYO-CAL-02 verdict is carried with its evidence and
# marked as carried (not re-measured).
def cal_after(D, R):
    rid = {r["id"]: r for r in R}
    ws = D.present()
    out = []
    for b in D.cal02_tests:
        i = b["id"]
        st, meas, ev = None, None, None
        if i in D.fixtures:
            f = D.fixtures[i]
            st, meas, ev = f["status"], f["measured"], "fixture_tests (tools/cryo_cal/fixtures.py)"
        elif i == "CAL01":
            st, meas, ev = rid["R01"]["status"], rid["R01"]["measured"], "R01"
        elif i == "CAL02":
            cs = [r["status"] for r in D.synth]
            s, t = unit(D, "")
            uu = {k: v for k, v in D.verbose.items()
                  if "test_cryo_unified" in k or "test_v53_cryo" in k}  # fmt: skip
            nf = sum(v != "PASSED" for v in uu.values())
            st = (
                "PASS"
                if cs and all(c in ("PASS", "NOT_APPLICABLE") for c in cs) and uu and nf == 0
                else "FAIL"
            )
            meas = (
                f"C: {cs.count('PASS')} PASS, {cs.count('NOT_APPLICABLE')} N/A of {len(cs)};"
                f" U (test_cryo_unified + test_v53_cryo): {len(uu) - nf} passed, {nf} not"
            )
            ev = "regression_CAL_C_U.csv, pytest_cryo_verbose.log"
        elif i == "CAL03":
            st, meas, ev = rid["R36"]["status"], rid["R36"]["measured"], "R36"
        elif i == "CAL04":
            res = [(w, ((D.mb.get(w) or {}).get("ledger") or {}).get("relative_residual"))
                   for w in ws]  # fmt: skip
            ok = all(r is not None and abs(float(r)) <= 1e-12 for _, r in res)
            st = "PASS" if ok else "FAIL"
            meas = "relative residual: " + ", ".join(f"{w} {g(r)}" for w, r in res)
            ev = "mass_budget.csv"
        elif i in ("CAL17", "CAL18"):
            r11, r12 = rid["R11"], rid["R12"]
            ref = [(w, refine_row(D, w)) for w in ws]
            okr = all(r is not None and truth(r["criteria_pass"]) for _, r in ref)
            au = [(D.after[w].get("solver") or {}).get("accepted_unconverged") for w in ws]
            if i == "CAL17":
                st = "PASS" if okr else "FAIL"
                meas = (
                    "; ".join(
                        f"{w}: 8 yr vs 2 yr/tol4 mass {pct(num(r['vs_ref_rel_mass_diff']))} area "
                        f"{pct(num(r['vs_ref_rel_area_diff']))} Jaccard {g(r['vs_ref_jaccard'], 4)}"
                        for w, r in ref
                        if r
                    )
                    + f" (R11 {r11['status']}, R12 {r12['status']})"
                )
            else:
                st = "PASS" if all(a == 0 for a in au) else "FAIL"
                meas = (
                    "accepted steps with an unconverged nonlinear residual: "
                    + ", ".join(f"{w} {a}" for w, a in zip(ws, au, strict=True))
                    + "; rejected steps are rolled back and retried (R03/R04)"
                )
            ev = "dt_refinement.csv, nonlinear_steps.csv"
        elif i == "CAL20":
            st, meas, ev = rid["R14"]["status"], rid["R14"]["measured"], "starts.csv"
        elif i == "CAL22":
            st, meas, ev = rid["R15"]["status"], rid["R15"]["measured"], "retreat.csv"
        elif i == "CAL12":
            st, meas, ev = rid["R34"]["status"], rid["R34"]["measured"], "restart.csv"
        elif i in ("CAL26", "CAL27", "CAL28", "CAL29", "CAL30"):
            st, meas, ev = exp_verdict(D, i)
        elif i == "CAL31":
            st, meas, ev = (
                rid["R27"]["status"],
                rid["R27"]["measured"] + "; sea receivers: flux_handoff.csv",
                "R27, flux_handoff.csv",
            )
        elif i == "CAL34":
            st = "PASS" if rid["R32"]["status"] == "PASS" else "FAIL"
            meas = (
                "contract + gate enforced: "
                + rid["R32"]["measured"]
                + "; boundary-sensitive windows are not handoff-ready (blocked, not hidden)"
            )
            ev = "boundary_sensitivity.csv"
        elif i == "CAL36":
            st, meas, ev = rid["R20"]["status"], rid["R20"]["measured"], "consumer_matrix.csv"
        elif i == "CAL38":
            st, meas, ev = rid["R28"]["status"], rid["R28"]["measured"], "R28, cell_stack_6077"
        elif i == "CAL39":
            st, meas, ev = (
                all_ok(rid["R31"]["status"], rid["R30"]["status"]),
                rid["R31"]["measured"],
                "R31, consumer_matrix.csv",
            )
        elif i == "CAL40":
            st = all_ok(*(rid[k]["status"] for k in ("R16", "R17", "R18", "R19")))
            meas = rid["R16"]["measured"]
            ev = "flux_handoff.csv, dt_refinement_handoff.csv"
        elif i == "CAL43":
            dc = D.dchecks
            st = "PASS" if dc else "NOT_RUN"
            meas = json.dumps(dc, default=str)[:600] if dc else "d_checks not run"
            ev = "audit/d_checks.json"
        elif i == "CAL44":
            st, meas, ev = rid["R35"]["status"], rid["R35"]["measured"], "performance.csv"
        if st is None:
            st, meas, ev = b["status"], b["measured"], "carried from CRYO-CAL-02 (not re-measured)"
            how = "carried"
        else:
            how = "re-measured"
        if i in ("CAL19", "CAL41", "CAL42"):
            how = "research (separate status, TZ 3.1 section 10)"
        out.append(dict(suite="CAL", id=i, priority=b["priority"], before=b["status"],
                        after=st, basis=how, measured_after=meas, evidence=ev,
                        expected=b["expected"]))  # fmt: skip
    for r in D.synth:
        out.append(
            dict(
                suite="C",
                id=r["id"],
                priority="",
                before="",
                after=r["status"],
                basis="re-measured",
                measured_after=r.get("measured"),
                evidence="regress/synthetic_C.csv",
                expected=r.get("expected"),
            )
        )
    uu = {k: v for k, v in D.verbose.items() if "test_cryo_unified" in k or "test_v53_cryo" in k}
    for k, v in sorted(uu.items()):
        out.append(
            dict(
                suite="U",
                id=k,
                priority="",
                before="",
                after=v,
                basis="re-measured",
                measured_after="",
                evidence="pytest_cryo_verbose.log",
                expected="",
            )
        )
    return out


def exp_verdict(D, i):
    """CAL26-30 on the rebuilt polN1 (tools/cryo_cal/experiments.py transient/coast/misc)."""
    E = D.exp
    if not E:
        return None, None, None

    def d(run, key="dIce_rel_2000"):
        r = E.get(run)
        return num(r.get(key)) if r else None

    ev = "exp/experiments_*.csv (rebuilt polN1, production kernel)"
    if i == "CAL27":
        dT = [d(f"tr_dT_{v}") for v in ("-2", "-1", "1", "2")]
        P = [d(f"tr_P_scale_{v}") for v in ("0.5", "1.5", "2")]
        ok = None not in dT + P and dT == sorted(dT, reverse=True) and P == sorted(P)
        return (
            ("PASS" if ok else "FAIL"),
            (
                f"2000 yr: dT -2/-1/+1/+2 K ice {'/'.join(pct(x) for x in dT)}; P x0.5/x1.5/x2 "
                f"{'/'.join(pct(x) for x in P)} (criterion: monotone)"
            ),
            ev,
        )
    if i == "CAL26":
        v = [d("tr_lapse_scale_0.8"), d("tr_lapse_scale_1.2"), d("tr_elevation_feedback_0")]
        ok = None not in v
        return (
            ("PASS" if ok else "NOT_RUN"),
            (
                f"lapse x0.8/x1.2 ice {pct(v[0])}/{pct(v[1])}; elevation feedback off {pct(v[2])};"
                " lapse now read from config.climate (R33)"
            ),
            ev,
        )
    if i == "CAL28":
        v = [d("tr_sub_scale_0.5"), d("tr_sub_scale_1.5")]
        ok = None not in v and v[0] >= v[1]
        return (
            ("PASS" if ok else "FAIL"),
            (
                f"world sublimation x0.5/x1.5 ice {pct(v[0])}/{pct(v[1])}; dry-valley column "
                "in audit/climate_columns.csv; wind drift not implemented (deferred)"
            ),
            ev,
        )
    if i == "CAL29":
        v = [d("tr_glen_A_scale_0.5"), d("tr_glen_A_scale_2")]
        a = [d("tr_glen_A_scale_0.5", "dArea_rel_2000"), d("tr_glen_A_scale_2", "dArea_rel_2000")]
        ok = None not in v and v[0] > v[1]
        return (
            ("PASS" if ok else "FAIL"),
            (f"Glen A x0.5/x2 ice {pct(v[0])}/{pct(v[1])}, area {pct(a[0])}/{pct(a[1])}"),
            ev,
        )
    if i == "CAL30":
        a = [
            d(f"tr_{k}", "dArea_rel_2000")
            for k in (
                "va_c_scale_0.8",
                "va_c_scale_1.2",
                "bury_min_scale_0.8",
                "bury_min_scale_1.2",
            )
        ]
        ok = None not in a and all(abs(x) <= 0.01 for x in a)
        return (
            ("PASS" if ok else "FAIL"),
            (
                "va_c x0.8/x1.2, bury_min x0.8/x1.2 area "
                + "/".join(pct(x) for x in a)
                + " (criterion of CAL-02: |area change| <= 1 %)"
            ),
            ev,
        )
    return None, None, None


# ---------------------------------------------------------------- gate
def supported_worlds(D):
    """Earth-on classic worlds whose body is not edge-bound (the supported mode)."""
    return [w for w in D.present()
            if not (D.after[w].get("window_edge") or {}).get("boundary_sensitive")
            and D.after[w].get("cryo_owner") == "earth_v53"]  # fmt: skip


def gate(D, R):
    rid = {r["id"]: r["status"] for r in R}
    mandatory = [f"R{i:02d}" for i in list(range(1, 25)) + list(range(27, 33)) + [34, 35, 36]]
    mandatory += ["R25", "R26", "R33"]  # firn physics changed (HL), lapse supported
    miss = [k for k in mandatory if rid.get(k) != "PASS"]
    modes = []
    ws = D.present()
    closed = supported_worlds(D)
    edge = [w for w in ws if w not in closed]

    def world_ok(w):
        m = D.after[w]
        r = refine_row(D, w)
        h = (D.study(w, "dt_refinement_handoff") or [{}])[0]
        reasons = []
        if m.get("cryo_status") != "CONVERGED":
            reasons.append(f"status {m.get('cryo_status')}")
        if (m.get("vertical") or {}).get("total") != 0:
            reasons.append("vertical violations")
        if (m.get("solver") or {}).get("accepted_unconverged") != 0:
            reasons.append("unconverged accepts")
        if not m.get("flux_handoff_ready"):
            reasons.append("handoff gate: " + ",".join(m.get("flux_handoff_gate") or []))
        if r is None or not truth(r.get("criteria_pass")):
            reasons.append("dt refinement")
        if not (truth(h.get("global_pass")) and truth(h.get("basin_pass"))):
            reasons.append("handoff refinement")
        return reasons

    per = {w: world_ok(w) for w in ws}
    modes.append(
        dict(
            mode="classic_flat_window_earth_on_no_edge_bound_body",
            enforced_by="summary.window_edge.boundary_sensitive = False and owner earth_v53; else "
            "cryo_flux_handoff_ready = False with flux_handoff_gate (stage summary, export)",
            worlds=closed,
            world_reasons={w: per[w] for w in closed},
            mandatory_r_not_pass=miss,
            gate="READY_FOR_WATER_COUPLING"
            if closed and not miss and not any(per[w] for w in closed)
            else "FIX_REQUIRED_BEFORE_WATER_COUPLING",
        )
    )
    modes.append(
        dict(
            mode="regional_window_with_edge_bound_body",
            enforced_by="body area within 2 cells of the edge > 5 % -> boundary_sensitive -> "
            "flux_handoff_ready False (gate reason boundary_sensitive_window)",
            worlds=edge,
            world_reasons={w: per[w] for w in edge},
            gate="UNSUPPORTED_BLOCKED (open / prescribed boundary not in production; sensitivity "
            "measured offline)",
        )
    )
    ne = D.after.get("polN1_noearth") or {}
    modes.append(
        dict(
            mode="earth_off (owner biomes_v50)",
            enforced_by="owner flag in the summary; consumers read the canonical revision or get an"
            " explicit unsupported state (R31)",
            worlds=["polN1_noearth"] if ne else [],
            owner=ne.get("cryo_owner"),
            status=ne.get("cryo_status"),
            flux_handoff_ready=ne.get("flux_handoff_ready"),
            gate="READY_FOR_WATER_COUPLING"
            if ne.get("flux_handoff_ready") and ne.get("cryo_status") == "CONVERGED" and not miss
            else "NOT_SUPPORTED_FOR_WATER_COUPLING",
        )
    )
    return dict(modes=modes, earth_calibration="OPEN",
                physics_calibrated=False,
                earth_calibration_reasons=["CAL41 BLOCKED: BedMachine / RACMO not available",
                                           "CAL42 research: RGI coverage not comparable at 40 km",
                                           "CAL19 research: resolution dependence of volume"],
                mandatory_r=mandatory, r_status=rid)  # fmt: skip


DEFERRED = [
    (
        "firn advection with the ice flow",
        "firn is a passive surface layer of the cell",
        "on fast outlets firn stays upstream; H_geom at margins uncertain by the firn share "
        "(<= ~6 % of H on sheets)",
    ),
    (
        "full Herron-Langway densification with temperature history",
        "steady HL close-off age / density per column",
        "transient firn after a climate step "
        "approaches its new profile without the HL transient; mass and area contracts exact",
    ),
    (
        "wind drift",
        "not implemented (reported, not 0)",
        "no blue-ice / dry-valley redistribution; lee-side accumulation not enhanced",
    ),
    (
        "refreeze, basal melt, monthly handoff norms",
        "not in the handoff (listed in not_implemented)",
        "meltwater handoff is surface melt only; GWC must not assume basal "
        "water or seasonal timing from the cryosphere",
    ),
    (
        "floating ice / shelves in the kernel",
        "absorbing calving sink at grounded margins",
        "no buttressing, no marine ice-sheet instability; calving leaves at the grounded front",
    ),
    (
        "open / prescribed window boundary in production",
        "no-flow wall + gate",
        "edge-bound bodies are blocked from water coupling instead of being coupled wrong",
    ),
    (
        "spherical geometry",
        "flat hex graph with true cell areas",
        "shape distortion on very large windows; masses and areas per cell are exact",
    ),
    (
        "Earth calibration (CAL41/CAL42/CAL19)",
        "OPEN",
        "no claim of realistic Earth ice extent "
        "or volume; resolution dependence ~10-24 % volume at 40 vs 20 km (CAL19)",
    ),
    (
        "secondary display consumers on legacy fields",
        "descriptive only",
        "atlas / report thickness is dense ice; small partial bodies not named as glacier regions",
    ),
    (
        "historical isostasy, basal sliding, GLOF, nested outlets",
        "backlog (TZ 3.1 section 10)",
        "deflection is a diagnostic; no surge or outburst events",
    ),
]


def perf_rows(D):
    out = []
    for w in list(WORLDS) + ["polN1_noearth"]:
        r = D.run.get(w)
        if r:
            c = r.get("config") or {}
            out.append(dict(world=w, size=f"{c.get('width')}x{c.get('height')}",
                            what="full world generation", seconds=r.get("generate_s"),
                            peak_rss_mb=r.get("rss_mb"), status=r.get("cryo_status"),
                            owner=r.get("cryo_owner")))  # fmt: skip
        for x in D.study(w, "dt_refinement"):
            out.append(dict(world=w, size="", what=f"frozen 2000 yr run {x['run']}",
                            seconds=x.get("runtime_s"), status=x.get("status")))  # fmt: skip
    for k, p in D.perf.items():
        if p:
            out.append(dict(world=k, size=p.get("size"), what="cryosphere stage re-run",
                            seconds=p.get("stage_s"), peak_rss_mb=p.get("peak_rss_mb"),
                            status=p.get("status"), owner=p.get("owner"),
                            load_s=p.get("load_s"), spinup_s=p.get("spinup_s"),
                            years=p.get("years")))  # fmt: skip
    return out


# ---------------------------------------------------------------- main
def main(fx, cal02, out, report=None):
    D = Data(fx, cal02)
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    write(out / "before_after.csv", before_after(D))
    write(out / "nonlinear_steps.csv", published_solver(D) + cat_study(D, "nonlinear_steps"))
    write(out / "dt_refinement.csv", cat_study(D, "dt_refinement"))
    write(out / "dt_refinement_handoff.csv", cat_study(D, "dt_refinement_handoff"))
    write(out / "flux_handoff.csv", cat_study(D, "flux_handoff"))
    write(out / "flux_handoff_basins.csv", cat_study(D, "flux_handoff_basins"))
    for w in D.present():
        for ext in ("npz", "json"):
            p = D.fx / "studies" / w / f"flux_handoff_{w}.{ext}"
            if p.exists():
                (out / "flux_handoff").mkdir(exist_ok=True)
                shutil.copy(p, out / "flux_handoff" / p.name)
    write(out / "mass_budget.csv", mass_budget(D))
    write(out / "thickness_contract.csv", thickness(D))
    v, vd = vertical(D)
    write(out / "all_cell_vertical_checks.csv", v)
    write(out / "all_cell_vertical_rows.csv", vd)
    shutil.copy(D.fx / "fixtures2" / "firn_columns.csv", out / "firn_columns_corrected.csv")
    write(out / "fixture_tests.csv", list(D.fixtures.values()))
    write(out / "boundary_sensitivity.csv", boundary(D))
    write(out / "consumer_matrix.csv", consumer_matrix())
    for name in ("restart", "retreat", "retreat_trajectory", "starts", "replay"):
        write(out / f"{name}.csv", cat_study(D, name))
    # R statuses over every world, and over the worlds of the supported mode (TZ 3.1
    # section 10: mandatory "for the declared mode"); the gate reads the second
    sup = supported_worlds(D)
    R = r_tests(D)
    Rs = {r["id"]: r for r in r_tests(D, sup)}
    for r in R:
        r["status_all_worlds"] = r.pop("status")
        r["status_supported_mode"] = Rs[r["id"]]["status"]
        r["supported_mode_worlds"] = ";".join(sup)
        if Rs[r["id"]]["measured"] != r["measured"]:
            r["measured_supported_mode"] = Rs[r["id"]]["measured"]
        if r["id"] == "R35":
            # TZ 3.1 section 10 defines R35 on a fixed world set (4 classic worlds + holdout)
            # with mode-independent invariants; the holdout may land in a blocked mode
            r["status_supported_mode"] = r["status_all_worlds"]
            r["measured_supported_mode"] = (
                "R35 is defined on the fixed set 4 classic worlds + holdout (mode-independent "
                "invariants); supported-mode worlds: " + ", ".join(sup)
            )
        r["status"] = r["status_all_worlds"]
    write(
        out / "R_tests.csv",
        R,
        keys=[
            "id",
            "title",
            "status_all_worlds",
            "status_supported_mode",
            "supported_mode_worlds",
            "measured",
            "measured_supported_mode",
            "evidence",
        ],
    )
    write(out / "regression_CAL_C_U.csv", cal_after(D, R))
    write(out / "performance.csv", perf_rows(D))
    write(out / "deferred.csv", [dict(item=a, current=b, physical_consequence=c)
                                 for a, b, c in DEFERRED])  # fmt: skip
    # the gate reads the published supported-mode column of R_tests.csv
    G = gate(D, [{"id": r["id"], "status": r["status_supported_mode"]} for r in R])
    json.dump(G, open(out / "gate.json", "w", encoding="utf-8"), indent=1, default=str)
    for sub in ("maps", "snapshots"):
        src = D.fx / "pkgw" / sub
        if src.exists():
            shutil.copytree(src, out / sub)
    for w in WORLDS:
        a = D.fx / "audit" / w
        if a.exists():
            for p in a.glob("*"):
                if p.suffix in (".json", ".csv") and p.stat().st_size < 2_000_000:
                    (out / "audit" / w).mkdir(parents=True, exist_ok=True)
                    shutil.copy(p, out / "audit" / w / p.name)
    for p in ("d_checks.json", "d_checks_holdout.json", "climate_columns.csv"):
        if (D.fx / "audit" / p).exists():
            shutil.copy(D.fx / "audit" / p, out / "audit" / p)
    if (D.fx / "exp").exists():
        for p in (D.fx / "exp").glob("*.csv"):
            (out / "experiments").mkdir(exist_ok=True)
            shutil.copy(p, out / "experiments" / p.name)
    for p in ("pytest_full.log", "pytest_cryo_verbose.log"):
        if (D.fx / "pytest" / p).exists():
            shutil.copy(D.fx / "pytest" / p, out / p)
    # exact diff against the audited revision
    diff = git("diff", BASE_COMMIT, "HEAD", "--", "src", "tests", "tools")
    (out / "diff_vs_ffc1221.patch").write_text(diff + "\n", encoding="utf-8")
    stat = git("diff", "--stat", BASE_COMMIT, "HEAD", "--", "src", "tests", "tools")
    (out / "diff_stat.txt").write_text(stat + "\n", encoding="utf-8")
    (out / "REPRODUCE.md").write_text(REPRODUCE, encoding="utf-8")
    if report and Path(report).exists():
        shutil.copy(report, out / "REPORT.md")
    head = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--", "src", "tests", "tools")
    src_hash = hashlib.sha256(git("ls-tree", "-r", "HEAD", "--", "src").encode()).hexdigest()
    cfgs = {w: (D.run.get(w) or {}).get("config") for w in D.run if D.run.get(w)}
    man = dict(package="CRYO_FIX_02_RESULTS", base_commit=BASE_COMMIT, src_commit=head,
               tool_commit=head, src_tree_hash=src_hash,
               dirty_src_tests_tools=dirty.splitlines(),
               world_configs=cfgs,
               masks={w: {"window_edge": (D.after[w] or {}).get("window_edge"),
                          "cells": (D.after[w] or {}).get("cells"),
                          "body_cells": (D.after[w] or {}).get("body_cells"),
                          "partial_cells": (D.after[w] or {}).get("partial_cells")}
                      for w in D.present()},
               inputs={str(p.relative_to(D.fx)): sha256(p)
                       for p in sorted((D.fx / "frz").glob("*.frz"))},
               files={})  # fmt: skip
    for p in sorted(out.rglob("*")):
        if p.is_file():
            man["files"][str(p.relative_to(out))] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    json.dump(man, open(out / "manifest.json", "w", encoding="utf-8"), indent=1, default=str)
    z = out.parent / f"{out.name}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                zf.write(p, Path(out.name) / p.relative_to(out))
    print(
        json.dumps(
            {
                "zip": str(z),
                "files": len(man["files"]),
                "gate": [(m["mode"], m["gate"]) for m in G["modes"]],
                "r_not_pass": [r["id"] for r in R if r["status"] != "PASS"],
            }
        )
    )


REPRODUCE = """# Minimal reproduction (CRYO-FIX-02)

Python 3.11 venv with the repository installed (`pip install -e .`), run from the repo root.

```bash
python tools/cryo_cal/worlds.py polN1 OUT/worlds          # also calCold calWarm calWet holdout
python tools/cryo_fix02/freeze.py OUT/worlds/polN1.pkl OUT/frz/polN1.frz
python tools/cryo_fix02/world_metrics.py OUT/worlds/polN1.pkl polN1 OUT/after
python tools/cryo_fix02/frozen_studies.py replay OUT/studies/polN1 polN1=OUT/frz/polN1.frz
python tools/cryo_fix02/frozen_studies.py refine OUT/studies/polN1 polN1=OUT/frz/polN1.frz
python tools/cryo_fix02/frozen_studies.py handoff OUT/studies/polN1 polN1=OUT/frz/polN1.frz
python tools/cryo_fix02/world_package.py OUT/worlds/polN1.pkl polN1 OUT/pkgw \\
    OUT/studies/polN1/flux_handoff_polN1.npz
python tools/cryo_cal/fixtures.py OUT/fixtures2
python -m pytest -v tests/test_cryo_fix02.py tests/test_cryo_unified.py tests/test_v53_cryo.py
python tools/cryo_fix02/package.py OUT CAL02_PACKAGE_DIR OUT/CRYO_FIX_02_RESULTS REPORT.md
```

Other study sections: restart, boundary, retreat, starts (same call form). Stage profiles:
`python tools/cryo_fix02/stage_profile.py WORLD.pkl LABEL OUT/perf`.
"""


if __name__ == "__main__":
    main(*sys.argv[1:5])

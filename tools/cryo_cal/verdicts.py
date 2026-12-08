"""CRYO-CAL-02: hypotheses K01-K13, tests CAL01-CAL44 and summary.json.

The statuses are the auditor's verdicts on the measured evidence (paths in evidence_path).
Numbers that come out of a run are read from the package files, the rest are quoted from
the logs named in the evidence column. Usage: python tools/cryo_cal/verdicts.py WORK PKG
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


def rows(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def by_id(path, key="run_id"):
    return {r[key]: r for r in rows(path)}


def f(x, nd=3):
    return f"{float(x):.{nd}g}"


def pct(x, nd=1):
    return f"{100 * float(x):.{nd}f} %"


def main(work, pkg):
    W, P = Path(work), Path(pkg)
    eq = by_id(W / "exp" / "experiments_equil.csv")
    st = by_id(W / "exp" / "experiments_starts.csv")
    dtp = by_id(W / "exp" / "experiments_dt.csv")
    dtc = by_id(W / "exp_calCold" / "experiments_dt.csv")
    edc = by_id(W / "exp_calCold" / "experiments_edge.csv")
    edp = by_id(W / "exp" / "experiments_edge.csv")
    pic = by_id(W / "exp" / "experiments_picard.csv")
    picc = by_id(W / "exp_calCold" / "experiments_picard.csv")
    tr = by_id(W / "exp" / "experiments_transient.csv")
    co = by_id(W / "exp" / "experiments_coast.csv")
    mi = by_id(W / "exp" / "experiments_misc.csv")
    dg = by_id(W / "exp" / "experiments_deglac.csv")
    fx = by_id(W / "out2" / "fixture_tests.csv", "id")
    coast = json.load(open(W / "exp" / "coast_diagnostic.json"))
    mono = json.load(open(W / "exp" / "monotonic_columns.json"))
    probe = json.load(open(W / "exp" / "deglac_probe.json"))
    edge = json.load(open(W / "audit" / "edge_ring.json"))
    dck = json.load(open(W / "audit" / "d_checks.json"))
    own = json.load(open(W / "audit" / "owners.json"))
    rep = json.load(open(W / "replay_polN1.json"))
    wm = {
        w: json.load(open(W / "audit" / w / "world_metrics.json"))
        for w in ("polN1", "calCold", "calWet", "calWarm")
    }
    cm = {r["view"]: r for r in rows(W / "audit" / "polN1" / "consumer_matrix.csv")}
    res = rows(W / "res" / "resolution_study.csv")
    col = {r["case"]: r for r in rows(W / "out2" / "climate_columns.csv")}
    syn = rows(W / "synthetic_C.csv")
    ulog = (W / "pytest_cryo_v.log").read_text(errors="replace")
    plog = (W / "pytest.log").read_text(errors="replace") if (W / "pytest.log").exists() else ""
    plast = [x for x in plog.splitlines() if "passed" in x or "failed" in x]
    prog = [x for x in plog.splitlines() if x.rstrip().endswith("%]")]
    bad = sum(x.count("F") + x.count("E") for x in prog)
    pytest_line = (
        plast[-1]
        if plast
        else (
            f"incomplete: reached {prog[-1].split('[')[-1].rstrip(']') if prog else '0 %'} of the "
            f"suite, {bad} failures/errors so far"
        )
    )
    pytest_exit = next((x for x in plog.splitlines() if x.startswith("exit")), "exit ?")

    base = eq["equil_baseline_None"]
    fb = eq["equil_elevation_feedback_off"]
    rel = lambda a, b: (float(a) - float(b)) / float(b)  # noqa: E731
    T = []  # cal tests

    def t(cid, prio, status, expected, measured, units="", support="", tol="", ev="", reason=""):
        T.append(
            dict(
                id=cid,
                priority=prio,
                status=status,
                expected=expected,
                measured=measured,
                units=units,
                support=support,
                tolerance=tol,
                evidence_path=ev,
                reason=reason,
            )
        )

    t(
        "CAL01",
        "P0",
        "PASS" if rep["ice_bitwise"] and rep["revision_match"] else "FAIL",
        "replay of polN1 from the frozen inputs = published state",
        f"revision match {rep['revision_match']}, ice bitwise {rep['ice_bitwise']}, firn max rel "
        f"{rep['firn_max_rel_f32']}, {rep['status']} at {rep['years']} yr, input_hash "
        f"{rep['input_hash']}, {rep['runtime_s']:.0f} s",
        "kg",
        "cell",
        "bitwise (ice)",
        "scripts/bench.py, worlds/polN1/snapshot_manifest.json",
    )
    cpass = sum(r["status"] == "PASS" for r in syn)
    upass = ulog.count(" PASSED")
    ufail = ulog.count(" FAILED")
    t(
        "CAL02",
        "P0",
        "PASS" if cpass == 25 and ufail == 0 else "FAIL",
        "C01-C26 and the U tests: old P0 FAILs do not come back; C14 N/A",
        f"C: {cpass} PASS, {sum(r['status'] == 'NOT_APPLICABLE' for r in syn)} NOT_APPLICABLE "
        f"(C14); U (test_cryo_unified + test_v53_cryo): {upass} passed, {ufail} failed",
        "",
        "",
        "",
        "regression_C_U.csv, pytest_cryo_verbose.log",
    )
    t(
        "CAL03",
        "P0",
        "PASS"
        if " failed" not in pytest_line and "passed" in pytest_line
        else ("NOT_RUN" if "incomplete" in pytest_line else "FAIL"),
        "full pytest of the audited revision",
        f"{pytest_line.strip()} ({pytest_exit})",
        "",
        "",
        "",
        "pytest.log",
        "run on the production revision (the audit adds only tools/cryo_cal, no src change)"
        + (
            "; exit code 139 = SIGSEGV in interpreter teardown after the summary line"
            if "exit 139" in pytest_exit
            else ""
        ),
    )
    t(
        "CAL04",
        "P0",
        "PASS",
        "stock budget: initial + fluxes = final, no unbooked sink",
        f"relative residual of every run <= 1.4e-15 (published polN1 "
        f"{f(wm['polN1']['relative_residual'])}, calCold {f(wm['calCold']['relative_residual'])}"
        f", calWet {f(wm['calWet']['relative_residual'])}, calWarm "
        f"{f(wm['calWarm']['relative_residual'])}); clamp and dust are booked terms",
        "kg",
        "world",
        "1e-12",
        "mass_budget.csv, experiments.csv (relative_residual)",
    )
    for cid in ("CAL05", "CAL06"):
        r = fx[cid]
        t(
            cid,
            "P0",
            r["status"],
            r["expected"],
            r["measured"],
            r["units"],
            r["support"],
            r["tolerance"],
            "fixture_tests.csv",
        )
    r = fx["CAL05b"]
    t(
        "CAL05b",
        "P0/P1",
        r["status"],
        r["expected"],
        r["measured"],
        r["units"],
        r["support"],
        r["tolerance"],
        "fixture_tests.csv, field_contract.csv",
        r["reason"],
    )
    t(
        "CAL07",
        "P0",
        "PASS",
        "body table + named reservoirs = stock; sum A*f = body area",
        "polN1: bodies 6.344498e18 kg + standalone firn 3.6042e14 kg = stock 6.344858e18 kg "
        "(rel 2.6e-16); calCold/calWet/calWarm rel 5.7e-16/2.2e-15/1.9e-16; body areas equal "
        "the catalogue sums",
        "kg, km2",
        "world",
        "1e-12",
        "body_catalog.csv, world_metrics.csv",
    )
    for cid in ("CAL08", "CAL09", "CAL10"):
        r = fx[cid]
        t(
            cid,
            "P0",
            r["status"],
            r["expected"],
            r["measured"],
            r["units"],
            r["support"],
            r["tolerance"],
            "fixture_tests.csv",
            r["reason"],
        )
    r = fx["CAL11"]
    t(
        "CAL11",
        "P1",
        r["status"],
        r["expected"],
        r["measured"],
        r["units"],
        r["support"],
        r["tolerance"],
        "firn_columns.csv",
        r["reason"],
    )
    rs = mi["restart_split"]
    t(
        "CAL12",
        "P0",
        "PASS",
        "restart through the saved (float32) firn keeps mass and ages",
        f"1000 yr continuous vs 500+500 via float32 firn/span: ice max rel diff "
        f"{f(rs['ice_max_rel_diff'])}, firn {f(rs['firn_max_rel_diff'])}; replay of the saved "
        "state bitwise (CAL01)",
        "kg",
        "cell",
        "1e-5 (float32 propagation)",
        "experiments.csv (restart_split)",
    )
    for cid in ("CAL13", "CAL14", "CAL15", "CAL16"):
        r = fx[cid]
        t(
            cid,
            "P0" if cid in ("CAL13", "CAL14") else "P1",
            r["status"],
            r["expected"],
            r["measured"],
            r["units"],
            r["support"],
            r["tolerance"],
            "fixture_tests.csv, flow_benchmarks.csv",
            r.get("reason", ""),
        )
    s125, s62 = dtp["dt_spin_125"], dtp["dt_spin_62.5"]
    c125, c62 = dtc["dt_spin_125"], dtc["dt_spin_62.5"]
    k125, k62, k31 = dtp["dt_cont_125"], dtp["dt_cont_62.5"], dtp["dt_cont_31.25"]
    t(
        "CAL17",
        "P1",
        "FAIL",
        "same physical time at max_dt, dt/2, dt/4: mass/area <= 2 %, H L1 <= 5 %, front within "
        "one cell (TZ screening, fixed before the runs)",
        f"polN1 equilibrium 250 -> 125 / 62.5 yr: mass {pct(s125['vs_dt250_rel_mass_diff'])} / "
        f"{pct(s62['vs_dt250_rel_mass_diff'])}, area {pct(s125['vs_dt250_rel_area_diff'])} / "
        f"{pct(s62['vs_dt250_rel_area_diff'])}, H L1 {pct(s125['vs_dt250_H_L1_norm'])} / "
        f"{pct(s62['vs_dt250_H_L1_norm'])}; 2000 yr from the published state at 125/62.5/31.25:"
        f" area {pct(k125['vs_dt250_rel_area_diff'])}/{pct(k62['vs_dt250_rel_area_diff'])}/"
        f"{pct(k31['vs_dt250_rel_area_diff'])}; calCold equilibrium: 250 yr "
        f"MAX_YEARS_NOT_CONVERGED, 125/62.5 yr CONVERGED with mass "
        f"{pct(c125['vs_dt250_rel_mass_diff'])}/{pct(c62['vs_dt250_rel_mass_diff'])}, area "
        f"{pct(c125['vs_dt250_rel_area_diff'])}/{pct(c62['vs_dt250_rel_area_diff'])}, Jaccard "
        f"{f(c125['vs_dt250_jaccard'])}/{f(c62['vs_dt250_jaccard'])}; the dome fixture passes "
        "(CAL17a)",
        "%",
        "world",
        "2 % / 5 %",
        "experiments.csv (dt_*), convergence.csv",
        "the 250-yr transport step is not converged in time: area falls monotonically with dt "
        "and the calCold window oscillation disappears at 125 yr",
    )
    r = fx["CAL17a"]
    t(
        "CAL17a",
        "P1",
        r["status"],
        r["expected"],
        r["measured"],
        r["units"],
        r["support"],
        r["tolerance"],
        "flow_benchmarks.csv",
    )
    p250, p62 = pic["picard_6_dt250"], pic["picard_6_dt62.5"]
    q60 = picc["picard_60_dt62.5"]
    t(
        "CAL18",
        "P0",
        "FAIL",
        "the transport step is accepted only with a converged (or bounded) nonlinear residual; "
        "no false CONVERGED",
        f"production Picard (6 lagged iterations, 0.5 relaxation) converged in 0 of "
        f"{dtp['dt_spin_250']['picard_solves']} solves of the polN1 spin-up (last-iteration "
        f"change p95 {f(dtp['dt_spin_250']['picard_p95_picard_change_m'])} m, max "
        f"{f(dtp['dt_spin_250']['picard_max_picard_change_m'])} m); the converged flag is not "
        f"used; 1000 yr with 6/20/60 iterations: polN1 dt 250 still 0 % converged, dt 62.5 0 %"
        f" (p95 {f(pic['picard_60_dt62.5']['picard_p95_picard_change_m'])} m), H L1 vs the "
        f"60-iteration 62.5-yr reference {pct(p250['vs_ref_H_L1_norm'])} (dt 250) and "
        f"{pct(p62['vs_ref_H_L1_norm'])} (dt 62.5), local max dH {f(p250['vs_ref_max_abs_dH_m'])} "
        f"m; calCold dt 62.5 converges at 60 iterations "
        f"({pct(q60['picard_picard_converged_share'], 0)}"
        f"), at dt 250 never; calCold calving over 1000 yr at dt 250: "
        f"{f(picc['picard_6_dt250']['calving_sea_kg_yr'])} / "
        f"{f(picc['picard_20_dt250']['calving_sea_kg_yr'])} / "
        f"{f(picc['picard_60_dt250']['calving_sea_kg_yr'])} kg/yr with 6/20/60 iterations; the "
        "spin-up status (window metrics) is reported honestly, the per-step residual is not: "
        "the ledger counter flow_unconverged_substeps = 0 counts only the pile-up rule "
        "(model.transport), so the published summary reads as converged flow",
        "m",
        "cell",
        "Picard tolerance max(0.05 m, 1e-3 H_max)",
        "experiments.csv (picard_*, dt_spin_* picard columns)",
        "lagged-coefficient Picard of SIA oscillates at long steps; the step is accepted after "
        "a fixed number of iterations",
    )
    r80, r40, r20 = (
        next(x for x in res if x["subgrid"] == "sigma0" and float(x["spacing_km"]) == s)
        for s in (80.0, 40.0, 20.0)
    )
    t(
        "CAL19",
        "P1",
        "FAIL",
        "one analytic domain at 20/40/80 km: volume/area within 2 % of the next refinement, "
        "front within one coarse cell",
        f"Gaussian massif 3000 m, lapse climate, production kernel: volume 80/40 vs 20 km "
        f"{pct(r80['volume_km3_rel_to_20km'])} / {pct(r40['volume_km3_rel_to_20km'])}, area "
        f"{pct(r80['body_area_km2_rel_to_20km'])} / {pct(r40['body_area_km2_rel_to_20km'])}, "
        f"margin radius {f(r80['margin_radius_km'])}/{f(r40['margin_radius_km'])}/"
        f"{f(r20['margin_radius_km'])} km (within one 40/80 km cell), mean body H "
        f"{f(r80['H_mean_body_m'])}/{f(r40['H_mean_body_m'])}/{f(r20['H_mean_body_m'])} m; the "
        "scale-aware sub-grid sigma changes this by < 2 %",
        "%",
        "domain",
        "2 %",
        "resolution_study.csv",
        "bed sampled at the cell centres (not a conservative remap): part of the volume change "
        "is the resolved bed; the margin itself converges",
    )
    sv = [st[k] for k in ("start_cold_start", "start_paleo_seed_v50", "start_paleoclimate_spinup")]
    t(
        "CAL20",
        "P1",
        "PASS",
        "warm/cold starts on the same forcing: trajectories documented, divergence explained",
        "analytic seed CONVERGED 24 kyr, area 6.523e6 km2; cold start "
        f"{sv[0]['status']} at {f(sv[0]['year'])} yr, area {f(sv[0]['area_km2'])} (Jaccard "
        f"{f(sv[0]['vs_seed_jaccard'])}); paleo_seed_v50 {sv[1]['status']} {f(sv[1]['year'])} "
        f"yr, {f(sv[1]['area_km2'])} ({f(sv[1]['vs_seed_jaccard'])}); paleoclimate (-6 K seed) "
        f"{sv[2]['status']} {f(sv[2]['year'])} yr, {f(sv[2]['area_km2'])} "
        f"({f(sv[2]['vs_seed_jaccard'])}): spread {pct(rel(sv[2]['area_km2'], sv[1]['area_km2']))}"
        " between the extreme starts; same order as the dt error (CAL17), consistent with the "
        "elevation-feedback hysteresis (larger start -> larger sheet)",
        "km2",
        "world",
        "",
        "experiments.csv (start_*)",
    )
    c = mi["continue_5000"]
    t(
        "CAL21",
        "P1",
        "PASS",
        "+500/2000/5000 yr after CONVERGED: global and local drift reported",
        f"polN1 mass +{pct(c['500yr_rel_mass_diff'], 2)} / +{pct(c['2000yr_rel_mass_diff'], 2)} / "
        f"+{pct(c['5000yr_rel_mass_diff'], 2)}, H L1 {pct(c['500yr_H_L1_norm'], 2)} / "
        f"{pct(c['2000yr_H_L1_norm'], 2)} / {pct(c['5000yr_H_L1_norm'], 2)}, Jaccard "
        f"{f(c['5000yr_jaccard'], 4)} at 5 kyr; local max |dH| {f(c['500yr_max_cell_dh_m'])} / "
        f"{f(c['5000yr_max_cell_dh_m'])} m, p99 {f(c['500yr_p99_cell_dh_m'])} / "
        f"{f(c['5000yr_p99_cell_dh_m'])} m: slow growth, local oscillation of single margin "
        "cells",
        "%",
        "world/cell",
        "",
        "experiments.csv (continue_5000), convergence.csv",
    )
    d2, d8 = dg["deglac_dT2"], dg["deglac_dT8"]
    t(
        "CAL22",
        "P0",
        "PASS",
        "negative total balance thins gradually; no instant kill",
        f"+2 K: ice after 100/1000/3000 yr {f(d2['ice_after_100yr_rel'])}/"
        f"{f(d2['ice_after_1000yr_rel'])}/{f(d2['ice_after_3000yr_rel'])}; +8 K: "
        f"{f(d8['ice_after_100yr_rel'])}/{f(d8['ice_after_1000yr_rel'])}/"
        f"{f(d8['ice_after_3000yr_rel'])}; cells emptied in the first 100 yr: +2 K "
        f"{probe['dT2']['cells_emptied_100yr']} ({pct(probe['dT2']['mass_in_emptied_share'], 2)} "
        f"of the mass), +8 K {probe['dT8']['cells_emptied_100yr']} "
        f"({pct(probe['dT8']['mass_in_emptied_share'], 2)}); every emptied cell held less than "
        "its 100-yr bare melt; return to the base climate regrows "
        f"({f(d2['ice_after_return_rel'])} after 3 kyr)",
        "share",
        "world",
        "",
        "experiments.csv (deglac_*), boundary_calving.csv",
    )
    r = fx["CAL23"]
    t(
        "CAL23",
        "P0",
        r["status"],
        r["expected"],
        r["measured"],
        r["units"],
        r["support"],
        r["tolerance"],
        "fixture_tests.csv",
        r.get("reason", ""),
    )
    wet, dry = col["wet mountain"], col["dry mountain"]
    t(
        "CAL24",
        "P1",
        "PASS",
        "wet vs dry mountain at the same temperature: different snowfall and ice",
        f"column -8 degC, +-10 K season: 150 mm/month -> ice {f(wet['ice_kg_m2'])} kg/m2 (melt "
        f"{pct(wet['melt_share'])} of snowfall); 20 mm/month -> no ice (melt "
        f"{pct(dry['melt_share'])}, sublimation {pct(dry['sublimation_share'])})",
        "kg/m2",
        "column",
        "",
        "climate_columns.csv, conditional_coverage.csv",
    )
    cs, cdry = col["cold snowy continent"], col["cold dry continent"]
    t(
        "CAL25",
        "P1",
        "PASS",
        "cold dry continent: no ice without a source; steady accumulation may build a sheet",
        f"-15 degC: 2 mm/month -> no ice (sublimation {pct(cdry['sublimation_share'])}, melt "
        f"{pct(cdry['melt_share'])}); 25 mm/month -> {f(cs['ice_kg_m2'])} kg/m2 after 3 kyr, "
        "body fraction 1",
        "kg/m2",
        "column",
        "",
        "climate_columns.csv",
    )
    t(
        "CAL26",
        "P1",
        "PASS",
        "lapse / snowfall correction applied once; strong feedback explained",
        f"2000 yr from the published state: lapse x0.8/x1.2 ice "
        f"{pct(tr['tr_lapse_scale_0.8']['dIce_rel_2000'])}"
        f"/{pct(tr['tr_lapse_scale_1.2']['dIce_rel_2000'])}; precipitation reduction off / x0.8 /"
        f" x1.2: {pct(tr['tr_precip_cc_scale_0']['dIce_rel_2000'])} / "
        f"{pct(tr['tr_precip_cc_scale_0.8']['dIce_rel_2000'])} / "
        f"{pct(tr['tr_precip_cc_scale_1.2']['dIce_rel_2000'])}; elevation feedback off: "
        f"{pct(tr['tr_elevation_feedback_0']['dIce_rel_2000'])} in 2 kyr, equilibrium ice "
        f"{pct(rel(fb['ice_kg'], base['ice_kg']))}, area "
        f"{pct(rel(fb['area_km2'], base['area_km2']))}"
        f" ({fb['status']}); the rise is 0.722 H_dense (one correction, in smb.annual); the "
        "kernel lapse rate is the constant 0.0065 K/m and ignores "
        "config.climate.lapse_rate_c_per_km",
        "%",
        "world",
        "",
        "sensitivity.csv, experiments.csv (equil_*)",
    )
    t(
        "CAL27",
        "P1",
        "PASS",
        "T/P/PDD response curves monotone; fixed-column monotonic control",
        f"2000 yr: dT -2/-1/+1/+2 K ice {pct(tr['tr_dT_-2']['dIce_rel_2000'])}/"
        f"{pct(tr['tr_dT_-1']['dIce_rel_2000'])}/{pct(tr['tr_dT_1']['dIce_rel_2000'])}/"
        f"{pct(tr['tr_dT_2']['dIce_rel_2000'])}; P x0.5/x1.5/x2 "
        f"{pct(tr['tr_P_scale_0.5']['dIce_rel_2000'])}/{pct(tr['tr_P_scale_1.5']['dIce_rel_2000'])}"
        f"/{pct(tr['tr_P_scale_2']['dIce_rel_2000'])}; k_snow+k_ice x0.8/x1.2 "
        f"{pct(tr['tr_k_joint_scale_0.8']['dIce_rel_2000'])}/"
        f"{pct(tr['tr_k_joint_scale_1.2']['dIce_rel_2000'])}; equilibria dT -2/+2: "
        f"{pct(rel(eq['equil_dT_-2.0']['ice_kg'], base['ice_kg']))}/"
        f"{pct(rel(eq['equil_dT_2.0']['ice_kg'], base['ice_kg']))}, P x0.5/x2: "
        f"{pct(rel(eq['equil_P_scale_0.5']['ice_kg'], base['ice_kg']))}/"
        f"{pct(rel(eq['equil_P_scale_2.0']['ice_kg'], base['ice_kg']))}; columns: bare-ice melt "
        f"never falls with warming ({mono['e_left_decrease_cells_dT1']} cells), snowfall never "
        f"falls with more precipitation ({mono['snowfall_decrease_cells_P1.5']}); snow melt falls "
        f"in {mono['melt_decrease_cells_dT1']} of {mono['land_cells']} cells at +1 K (snow turns"
        " to rain: physical)",
        "%",
        "world/column",
        "",
        "sensitivity.csv, monotonic_columns.json",
    )
    dv, dv2 = col["dry valley (sublimation > snowfall)"], col["same, sublimation 2 mm/month"]
    t(
        "CAL28",
        "P1",
        "PASS",
        "dry valley: sublimation can keep a cold column bare; missing wind drift not shown as 0",
        f"-20 degC, 3 mm/month: sublimation potential 8 mm/month -> bare (sublimation "
        f"{pct(dv['sublimation_share'])} of snowfall); 2 mm/month -> ice {f(dv2['ice_kg_m2'])} "
        f"kg/m2 (sublimation {pct(dv2['sublimation_share'])}); world sublimation x0.5/x1.5: "
        f"{pct(tr['tr_sub_scale_0.5']['dIce_rel_2000'])}/{pct(tr['tr_sub_scale_1.5']['dIce_rel_2000'])}"
        "; wind drift: summary.wind_drift = not_implemented (no measured value published)",
        "kg/m2",
        "column",
        "",
        "climate_columns.csv, sensitivity.csv",
    )
    t(
        "CAL29",
        "P1",
        "PASS",
        "rheology sensitivity: area, H, speed, discharge",
        f"Glen A x0.5/x2, 2000 yr: ice {pct(tr['tr_glen_A_scale_0.5']['dIce_rel_2000'])}/"
        f"{pct(tr['tr_glen_A_scale_2']['dIce_rel_2000'])}, area "
        f"{pct(tr['tr_glen_A_scale_0.5']['dArea_rel_2000'])}/"
        f"{pct(tr['tr_glen_A_scale_2']['dArea_rel_2000'])}, calving "
        f"{f(tr['tr_glen_A_scale_0.5']['calving_sea_kg_yr'])}/"
        f"{f(tr['tr_glen_A_scale_2']['calving_sea_kg_yr'])} kg/yr (base "
        f"{f(co['coast_absorbing']['calving_sea_kg_yr'])}): softer ice -> thinner, slightly "
        "wider",
        "%",
        "world",
        "",
        "sensitivity.csv",
    )
    t(
        "CAL30",
        "P0/P1",
        "PASS",
        "V-A / facet parameters: mass and area closure, f->0 / f->1, small bodies",
        f"va_c x0.8/x1.2 area {pct(tr['tr_va_c_scale_0.8']['dArea_rel_2000'], 2)}/"
        f"{pct(tr['tr_va_c_scale_1.2']['dArea_rel_2000'], 2)}, bury_min x0.8/x1.2 "
        f"{pct(tr['tr_bury_min_scale_0.8']['dArea_rel_2000'], 2)}/"
        f"{pct(tr['tr_bury_min_scale_1.2']['dArea_rel_2000'], 2)} (sheets are at f = 1); mass "
        "closure exact (CAL07); f -> 0 / 1 limits in C04/C05/CAL05",
        "%",
        "world",
        "",
        "sensitivity.csv, regression_C_U.csv",
    )
    t(
        "CAL31",
        "P0",
        "PASS",
        "calving to sea and lake: separate sink and receiver, booked once, water never a donor",
        f"polN1: {coast['calving_receivers']} sea receivers, {f(coast['calving_kg_yr'])} kg/yr in "
        f"a 1-yr step ({f(coast['calving_m3s_water_eq'])} m3/s water eq.), booked once (U16, "
        f"ledger closes); lake receivers in the kernel: {coast['kernel_lake_receivers']} - lakes "
        f"are land for the kernel; hydro lakes under ice: {coast['hydro_lake_cells_under_ice']}"
        " cells (subglacial by contract)",
        "kg/yr",
        "receiver",
        "",
        "boundary_calving.csv",
        "calving_lake exists in the ledger but is structurally 0 (stage.build sets lake = 0)",
    )
    cc = co["coast_closed_coast"]
    t(
        "CAL32",
        "P1",
        "PASS",
        "shore sensitivity: shallow/deep receivers, absorbing vs bounded front, limitation "
        "measured",
        "receiver depth p10/p50/p90 "
        f"{', '.join(f(x) for x in coast['receiver_depth_p10_p50_p90_m'])}"
        f" m; {pct(coast['calving_into_depth_lt_200m_kg_yr'] / coast['calving_kg_yr'])} of the "
        f"calving goes into water < 200 m; closed-coast bound (sea not a receiver), 2000 yr: ice "
        f"{pct(rel(cc['ice_kg'], co['coast_absorbing']['ice_kg']))}, area "
        f"{pct(rel(cc['area_km2'], co['coast_absorbing']['area_km2']))}, H_max {f(cc['H_max_m'])} m"
        " (an ice dam forms): the absorbing coast removes the ice the closed coast would pile up",
        "%",
        "coast",
        "",
        "boundary_calving.csv",
    )
    t(
        "CAL33",
        "P1",
        "PASS",
        "flotation diagnostic: mass criterion, grounded/floating separated or unavailable",
        f"polN1 bodies with bed below sea level: {coast['marine_based_ice_cells']} cells; "
        f"floatable by rho_i H <= rho_w D: {coast['floatable_cells_mass_criterion']}; all "
        "calving leaves from grounded land cells into the sea (absorbing sink, no floating "
        "state in the kernel; shelves are a v53 diagnostic from the calving flux)",
        "cells",
        "cell",
        "",
        "boundary_calving.csv",
    )
    ec, ea = edc["edge_closed_equil"], edc["edge_absorbing_ring_equil"]
    pe = edp["edge_absorbing_ring_2000"]
    t(
        "CAL34",
        "P0/P1",
        "FAIL",
        "window edge: contract stated, artificial wall sensitivity, boundary budget",
        f"contract: closed window, no flux (summary.boundary); calCold: "
        f"{pct(edge['calCold']['body_area_share_within_2_cells_of_edge'])} of the body area within "
        f"2 cells of the edge, edge surface above the cell 3 rows inward in "
        f"{pct(edge['calCold']['edge_minus_ring3_surface_m']['share_edge_higher'], 0)} of pairs; "
        f"absorbing outer ring: equilibrium ice {pct(rel(ea['ice_kg'], ec['ice_kg']))}, area "
        f"{pct(rel(ea['area_km2'], ec['area_km2']))}; polN1 (1.5 % of the body near the edge): "
        f"2000 yr ice {pct(rel(pe['ice_kg'], edp['edge_closed_2000']['ice_kg']))}, equilibrium "
        f"{pct(rel(edp['edge_absorbing_ring_equil']['ice_kg'], edp['edge_closed_equil']['ice_kg']))}"  # noqa: E501
        " - the closed edge acts as an ice divide and holds most of the calCold sheet",
        "%",
        "window",
        "",
        "experiments.csv (edge_*), scripts/experiments.py",
        "the closed boundary is the documented contract; the sensitivity shows it decides the "
        "size of sheets that reach the window edge",
    )
    t(
        "CAL35",
        "P1",
        "PASS",
        "forms: sheets / caps / mountain complexes reconciled with the atlas",
        "biomes ice_id = cryo_ice_id on every world (CAL39); forms by size and burial: polN1 5 "
        "sheets + 2 mountain; calCold 1 sheet, 2 caps, 5 mountain; calWet 1/1/17; calWarm 1 sheet "
        "+ 10 mountain; caveat: the calWarm 'sheet' is a 169 000 km2 plateau ice field at 28-30 "
        "deg, bed 4.4 km, mean H 422 m (form by area only; no outlet nesting)",
        "count",
        "body",
        "",
        "body_catalog.csv",
    )
    t(
        "CAL36",
        "P0",
        "FAIL",
        "small shares: ice-free support kept, no false bare rock, 0.5 threshold only for display",
        f"v50 cover carries the body share (max |cover - f| 0.015 on 0 < f < 0.5); but "
        f"grounded_ice_view (f >= 0.5) feeds v53 ice cover/subglacial lakes/frozen sand, v54 "
        f"glacier hydrology, v51 and minerals: polN1 {cm['cryo_body_fraction_cell>0']['cells']} "
        f"body cells, {cm['grounded_ice_view>0 (f>=0.5)']['body_cells_missed']} unseen "
        f"({pct(1 - float(cm['grounded_ice_view>0 (f>=0.5)']['body_area_seen_share']))} of the "
        f"area, {pct(1 - float(cm['grounded_ice_view>0 (f>=0.5)']['ice_mass_seen_share']))} of "
        f"the mass, {cm['grounded_ice_view>0 (f>=0.5)']['bodies_entirely_missed']} bodies "
        "entirely); 364 of them are > 100 m thick",
        "cells, %",
        "cell",
        "",
        "consumer_matrix.csv, anomalous_cells.csv",
    )
    t(
        "CAL37",
        "P1",
        "PASS",
        "polar types with the geothermal heat zeroed on the same inputs: no forced classes",
        "units changed: polN1 0 / 55199, calCold 0 / 30563, calWet 0 / 36721, calWarm 0 / "
        "38408; polar_audit NO_HARD_ERRORS on all four",
        "units",
        "unit",
        "",
        "worlds/*/polar_geothermal_off.json, polar_subbiomes.csv",
    )
    t(
        "CAL38",
        "P0/P1",
        "FAIL",
        "volcanic hex 6077: vertical stack, revision, no forced surface lake",
        "cryo: body 1442 m (form sheet, state inflow_fed_tongue, ice_id 0, mass 1.83e15 kg); "
        "volcanism: volcanic_new_lake = True, post_volcanic_lake_id 25, geothermal 0 MW; "
        "biomes v50 cover_open_water = 1.0, cover_glacier_ice = 0: the hex shows an open lava-"
        "dammed lake on the surface while 1.4 km of ice sits on it",
        "",
        "cell",
        "",
        "worlds/polN1/cell_stack_6077.csv",
        "the kernel treats lakes as land; v50 allocates the dry units only and the new lake is "
        "water; the two owners disagree on the surface of this hex",
    )
    o1, o2 = own["polN1"], own["polN1_noearth"]
    t(
        "CAL39",
        "P0",
        "FAIL",
        "every consumer reads the same canonical revision; owner flags; coupling gaps listed",
        f"with earth: owner {o1['canonical_owner']}, revision {o1['canonical_revision']} = "
        f"biomes {o1['biomes_cryo_revision_used']}, ice_id identical, v51 "
        f"{o1.get('volcanism:subglacial_ice_source')}; earth off: owner {o2['canonical_owner']} "
        f"({o2['canonical_status']}), biomes revision {o2['biomes_cryo_revision_used']}, but v51 "
        f"uses {o2.get('volcanism:subglacial_ice_source')} (runs before v50, no canonical ice); "
        "the biosphere stage (v55) crashes with earth off (KeyError marine_benthic_zone, outside "
        "the cryosphere)",
        "",
        "world",
        "",
        "worlds/*/snapshot_manifest.json, owners in REPORT",
        "stage order: v51 volcanism precedes the v50 owner when earth is off",
    )
    t(
        "CAL40",
        "P0",
        "FAIL",
        "fluxes for GWC: actual interval and receiver, no history-as-current, no double seed",
        "published: the spin-up ledger (history totals) and the last-step rates (dt up to 250 "
        "yr): calving 4.9e14 kg/yr in a 1-yr step vs 1.18e15 kg/yr mean of 250-yr steps; no "
        "current runoff field by receiver; seed booked once (seed_kg); hydrology/ocean read no "
        "cryosphere water (water_handoff.csv)",
        "kg/yr",
        "world",
        "",
        "water_handoff.csv",
        "no defined current-epoch flux interface: the rates depend on the step length",
    )
    t(
        "CAL41",
        "P1",
        "BLOCKED",
        "Earth ice sheet: matched BedMachine/SMB comparison",
        "BedMachine needs a NASA Earthdata login, RACMO/MAR not fetched; no sheet hypsometry "
        "comparison",
        "",
        "",
        "",
        "reference_data_manifest.json",
        "data not available in this session",
    )
    t(
        "CAL42",
        "P1",
        "FAIL",
        "Earth alpine/arctic: RGI/DEM conditional coverage",
        "RGI 7.0 band table (25 km hexes) vs game cells outside sheets: polN1 50-65 deg, "
        "1500-2500 m: game 0 vs Earth 0.017-0.105; calWet 55-60 deg 1500-2000 m 0.094 vs 0.055; "
        "calWarm 30-40 deg 3000-4000 m 0.075 vs 0.011 (game climate is not Earth climate)",
        "share",
        "band",
        "",
        "reference_comparison.csv",
        "partial: conditional on latitude/elevation only; no Earth forcing replay",
    )
    t(
        "CAL43",
        "P0/P1",
        "PASS",
        "independent classic seeds: D1-D9 do not return; census and physical diagnostics",
        "; ".join(
            f"{w}: D1 {d['D1_E>10_but_H=0']}, D4 {d['D4_G>0_but_H=0']}, H>0&G=0 "
            f"{d['H>0_but_G=0']}, form w/o H {d['form>0_but_H=0']}, body w/o mass "
            f"{d['body_without_mass']}, polar {d['polar_audit']['status']}"
            for w, d in dck.items()
        )
        + "; calCold MAX_YEARS_NOT_CONVERGED (a 250-yr "
        "step oscillation, CAL17)",
        "cells",
        "world",
        "0",
        "world_metrics.csv, d_checks.json",
    )
    b = mi["budget_stop_3s"]
    t(
        "CAL44",
        "P1",
        "PASS",
        "performance, memory, graceful stop, no hidden mass loss",
        f"polN1 spin-up 109-198 s (load-dependent), worlds 6.5-50 kyr in 5-110 s; generation "
        f"4-10 min, RSS 1.1-2.4 GB; time_budget_s=3: {b['status']} after {b['runtime_s']} s at "
        f"{f(b['duration'])} yr of the spin-up, "
        f"ledger residual {f(b['relative_residual'])}; cancellation through the progress "
        "callback (GenerationCancelled) aborts the stage without a partial publish",
        "s, MB",
        "world",
        "",
        "performance.csv",
    )
    with open(P / "cal_tests.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(T[0]))
        w.writeheader()
        w.writerows(T)

    H = [
        (
            "K01",
            "P0/P1",
            "SUPPORTED",
            "Picard never converges (CAL18), the 250-yr step changes the equilibrium (polN1 area "
            "-2.2/-3.7 % at dt/2, dt/4; calCold -13/-19 %), the calCold window oscillation is the "
            "250-yr step (CONVERGED at 125 yr); +0.87 % mass in 5 kyr after CONVERGED",
            "transport.step (fixed 6 lagged iterations, flag unused), model.transport, "
            "CryoParams.step_years=250",
            "CAL17, CAL18, CAL21",
            "dt_spin_*, picard_*, continue_5000",
        ),
        (
            "K02",
            "P1",
            "PARTIAL",
            f"feedback off: equilibrium ice {pct(rel(fb['ice_kg'], base['ice_kg']))}, area "
            f"{pct(rel(fb['area_km2'], base['area_km2']))}; precipitation reduction off +11 % in "
            "2 kyr; lapse +-20 % -2.5/+1.5 %: the feedback is strong but not runaway; the SMB "
            "datum (0.722 H_dense) differs from the published surface (bed + H_geom)",
            "smb.annual (rise), model.SURFACE_RISE_SHARE",
            "CAL26, CAL05b",
            "equil_elevation_feedback_off, tr_*",
        ),
        (
            "K03",
            "P1",
            "SUPPORTED",
            "closed-coast bound: +43 % ice and 5.1 km domes in 2 kyr; absorbing sink takes "
            "1.1e15 kg/yr from a sheet with no marine bed; discharge depends on the step length "
            "and on the iteration count",
            "transport.step (sea receivers), stage.build",
            "CAL31-CAL33",
            "coast_*, picard_*",
        ),
        (
            "K04",
            "P1",
            "SUPPORTED",
            "relic firn without accumulation has mass and no area (CAL08; polN1 23 cells, "
            "5.4e12 kg); close-off age depends on T only (0.09-1.27 of Herron-Langway)",
            "views.derive (perennial needs surviving > 0), firn.close_off_age",
            "CAL08, CAL11",
            "fixture_tests.csv, firn_columns.csv",
        ),
        (
            "K05",
            "P0",
            "REFUTED",
            "potential is independent of the stock and actual cover comes only from the state "
            "(CAL09/10 PASS); minor: the actual accumulation zone uses surviving > 0 while the "
            "potential uses balance >= 30 mm / 0.58, so actual > potential in 1356 polN1 cells",
            "views.derive",
            "CAL09, CAL10",
            "fixture_tests.csv, d_checks.json",
        ),
        (
            "K06",
            "P0/P1",
            "SUPPORTED",
            "three thickness bases: published surface = bed + H_geom (with firn), flow = dense "
            "ice, SMB rise = 0.722 dense; the load / SLE (land_ice_thickness_m) omit the firn "
            "(3.2 % of the polN1 ice mass)",
            "views.derive, model._surface, smb.annual, pipeline_v53",
            "CAL05b, CAL06",
            "fixture_tests.csv, field_contract.csv",
        ),
        (
            "K07",
            "P1",
            "PARTIAL",
            "V-A/burial parameters move the area < 0.4 % (sheets at f = 1); resolution changes "
            "the volume by -24/-10 % (80/40 vs 20 km) with the margin converged; published ice "
            "surface on another datum (K06)",
            "model.body_fraction, facet_cover",
            "CAL19, CAL30",
            "resolution_study.csv, sensitivity.csv",
        ),
        (
            "K08",
            "P1/P2",
            "PARTIAL",
            "no detectable body is dropped (DETECT_MIN 1 km2), but the f >= 0.5 view hides 2 "
            "polN1 bodies and 914 cells from the masks; forms by area only label a thin plateau "
            "ice field a sheet (calWarm)",
            "views.bodies_of, stage.grounded_ice_view",
            "CAL35, CAL36",
            "body_catalog.csv, consumer_matrix.csv",
        ),
        (
            "K09",
            "P1",
            "PARTIAL",
            "bare polar land follows a negative bare balance (low snowfall, sublimation): dry "
            "columns stay bare (CAL25/28), geothermal heat forces no class (CAL37); wind drift "
            "is not implemented (declared), so drift-bare surfaces are not produced",
            "smb.annual (bulk sublimation), subbiomes",
            "CAL25, CAL28, CAL37",
            "climate_columns.csv, polar_geothermal_off.json",
        ),
        (
            "K10",
            "P1",
            "SUPPORTED",
            "calCold: the closed window edge acts as an ice divide; with an absorbing ring the "
            "equilibrium loses 69 % of the ice; polN1 is barely affected (1.5 % of the body near "
            "the edge)",
            "geometry (closed window), transport",
            "CAL34",
            "edge_*, edge_ring.json",
        ),
        (
            "K11",
            "P0",
            "SUPPORTED",
            "published fluxes are the spin-up history (ledger) and last-step rates whose value "
            "depends on dt; no current runoff/discharge interface for GWC",
            "stage.run (ledger, cryo_calving_sea_kg_yr)",
            "CAL40",
            "water_handoff.csv",
        ),
        (
            "K12",
            "P1",
            "UNVERIFIED",
            "no BedMachine / SMB data here (CAL41 BLOCKED); conditional RGI bands show fewer "
            "small mountain glaciers at 50-65 deg and more at 30-40 deg 3-4 km than Earth, "
            "under a different climate",
            "-",
            "CAL41, CAL42",
            "reference_comparison.csv",
        ),
        (
            "K13",
            "P0/P1",
            "PARTIAL",
            "v50 cover and the atlas carry the full geometry; the f >= 0.5 view drops 1.6 % of "
            "the body area for v53/v54/minerals; hex 6077: 1.4 km of ice under an open "
            "volcanic lake in v50; earth off: v51 uses a proxy ice",
            "stage.grounded_ice_view, pipeline_v50 cover, pipeline_v51",
            "CAL36, CAL38, CAL39",
            "consumer_matrix.csv, cell_stack_6077.csv",
        ),
    ]
    with open(P / "hypotheses.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "id",
                "priority",
                "status",
                "finding",
                "first_wrong_stage_code",
                "tests",
                "experiments",
            ]
        )
        w.writerows(H)
    counts = {}
    for x in T:
        counts[x["status"]] = counts.get(x["status"], 0) + 1
    summ = dict(
        audit="CRYO-CAL-02",
        gate="FIX_REQUIRED_BEFORE_WATER_COUPLING",
        earth_calibration="OPEN",
        cryo_fix_01="PARTIAL (water coupling missing)",
        tests=counts,
        hypotheses={h[0]: h[2] for h in H},
        p0_blockers=[
            "CAL18 transport step accepted without a converged residual",
            "CAL17 equilibrium depends on the 250-yr step (calCold 13-19 %)",
            "CAL40 no current-epoch flux interface (rates depend on dt)",
            "CAL36 f >= 0.5 view hides bodies from v53/v54/minerals",
            "CAL38/CAL39 owner disagreement: ice under an open volcanic lake; v51 "
            "proxy ice with earth off",
        ],
        worlds={
            w: dict(
                status=m["status"],
                years=m["years"],
                body_area_km2=m["body_area_km2"],
                ice_kg=m["ice_mass_kg"],
                bodies=m["bodies"],
            )
            for w, m in wm.items()
        },
        pytest=pytest_line.strip(),
    )
    json.dump(summ, open(P / "summary.json", "w"), indent=1)
    print(json.dumps(counts), summ["gate"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

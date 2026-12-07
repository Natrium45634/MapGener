"""Small-lake calibration on the ensemble: even seeds calibrate, odd seeds check.
argv: npz files... ; prints the fit and the hold-out check against HydroLAKES (0.1-40 km2)."""

import json
import sys

import numpy as np
from scipy.optimize import minimize, minimize_scalar

TARGET = {
    "0-27": 0.129,
    "27-50": 0.379,
    "50-66": 2.13,
    "66-90": 3.12,
    "mtn 27-66": 0.236,
    "low 27-66": 1.156,
}
FIT_ON = ("0-27", "27-50", "50-66", "mtn 27-66")
files = sorted(sys.argv[1:])
W = []
for f in files:
    d = np.load(f)
    seed = f.split("_")[-1].split(".")[0]
    idx = int(seed[-2:]) if seed[-2:].isdigit() else int(seed[-1])
    land = d["land"]
    # hexes where the model set no small lakes although the formula would: ice cover
    W.append(
        dict(
            idx=idx,
            f=f,
            land=land,
            lat=np.abs(d["lat"]),
            mtn=d["mtn"],
            small=d["small"],
            frac=d["frac"],
            ai=d["aridity"],
            g=d["glacial"],
            p=d["permafrost"],
            relief=d["relief_m"],
            slope=d["slope"] if "slope" in d else None,
            A=float(d["A"]),
        )
    )
FLOOR = 0.1


def model(w, F0, KG, KP, ST, form, SF=40.0):
    wet = np.clip((np.nan_to_num(w["ai"]) - 0.2) / 0.8, 0, 1)
    flat = np.clip(1 - w["relief"] / 800, 0.25, 1)
    p = w["p"]
    if form == "slope" and w["slope"] is not None:
        p = p * np.clip(1 - w["slope"] / ST, 0, 1)  # thermokarst needs a flat lowland
    if form == "slope2":
        p = p * np.clip(1 - w["slope"] / ST, 0, 1)
        flat = np.minimum(
            flat, np.clip(1 - w["slope"] / SF, FLOOR, 1)
        )  # steep terrain: few small basins
    f = F0 * wet * flat * (1 + KG * w["g"] + KP * p)
    f = np.where(w["land"], np.minimum(f, 0.3), 0)
    f = np.minimum(f, 0.5 * np.clip(1 - w["frac"], 0, 1))
    # ice: no small lakes where the run had none although the old formula gave some
    old = np.minimum(
        np.where(
            w["land"], np.minimum(0.0012 * wet * flat * (1 + 44 * w["g"] + 50 * w["p"]), 0.3), 0
        ),
        0.5 * np.clip(1 - w["frac"], 0, 1),
    )
    return np.where((old > 1e-9) & (w["small"] <= 0), 0, f)


def groups(w):
    lat, land, m = w["lat"], w["land"], w["mtn"]
    return {
        "0-27": land & (lat < 27),
        "27-50": land & (lat >= 27) & (lat < 50),
        "50-66": land & (lat >= 50) & (lat < 66),
        "66-90": land & (lat >= 66),
        "mtn 27-66": m & (lat >= 27) & (lat < 66),
        "low 27-66": land & ~m & (lat >= 27) & (lat < 66),
    }


def score(ws, params, form, SF=40.0):
    num, den = {}, {}
    for w in ws:
        f = model(w, *params, form, SF)
        for k, msk in groups(w).items():
            num[k] = num.get(k, 0) + float(f[msk].sum())
            den[k] = den.get(k, 0) + float(msk.sum())
    return {k: (100 * num[k] / den[k] if den[k] > 50 else None, int(den[k])) for k in num}


def loss(ws, params, form, SF=40.0):
    s = score(ws, params, form, SF)
    return sum(np.log(max(s[k][0], 1e-6) / TARGET[k]) ** 2 for k in FIT_ON if s[k][0] is not None)


W = [w for w in W if w["slope"] is not None]
cal = [w for w in W if w["idx"] % 2 == 0]
hold = [w for w in W if w["idx"] % 2 == 1]
print("worlds", len(W), "cal", len(cal), "hold", len(hold))
base = (0.0012, 44.0, 50.0, 5.0)
for form in ("old", "slope"):
    print("\n== form", form)
    for name, ws in (("cal", cal), ("hold", hold)):
        print(
            " current consts",
            name,
            {
                k: (round(v[0], 3) if v[0] is not None else None, v[1])
                for k, v in score(ws, base, form).items()
            },
        )
    res = minimize(
        lambda x, form=form: loss(cal, (np.exp(x[0]), np.exp(x[1]), 50.0, 5.0), form),
        [np.log(0.0012), np.log(44)],
        method="Nelder-Mead",
    )
    F0, KG = float(np.exp(res.x[0])), float(np.exp(res.x[1]))
    print(f" fit on cal: F0 {F0:.5f} K_G {KG:.1f} (K_P 50, S_T 5 m/km) loss {res.fun:.3f}")
    for name, ws in (("cal", cal), ("hold", hold)):
        s = score(ws, (F0, KG, 50.0, 5.0), form)
        print(
            " fitted",
            name,
            {
                k: (
                    round(v[0], 3) if v[0] is not None else None,
                    round(v[0] / TARGET[k], 2) if v[0] else None,
                )
                for k, v in s.items()
            },
        )

print(f"\n== form slope2 (fit F0, K_G, S_F; floor {FLOOR:.2f}, K_P 50, S_T 5)")
res = minimize(
    lambda x: loss(cal, (np.exp(x[0]), np.exp(x[1]), 50.0, 5.0), "slope2", np.exp(x[2])),
    [np.log(0.0012), np.log(44), np.log(40)],
    method="Nelder-Mead",
    options={"maxiter": 600},
)
F0, KG, SF = (float(np.exp(v)) for v in res.x)
print(f" fit on cal: F0 {F0:.5f} K_G {KG:.1f} S_F {SF:.1f} m/km loss {res.fun:.3f}")
for name, ws in (("cal", cal), ("hold", hold)):
    s = score(ws, (F0, KG, 50.0, 5.0), "slope2", SF)
    print(
        " fitted",
        name,
        {
            k: (
                round(v[0], 3) if v[0] is not None else None,
                round(v[0] / TARGET[k], 2) if v[0] else None,
            )
            for k, v in s.items()
        },
    )

print(
    "\n== form slope2, priors kept (F0 0.0012, K_G 44, K_P 50, S_T 5):"
    " fit S_F on the cal mountains only"
)
r = minimize_scalar(
    lambda x: (
        np.log(
            max(score(cal, (0.0012, 44.0, 50.0, 5.0), "slope2", np.exp(x))["mtn 27-66"][0], 1e-6)
            / TARGET["mtn 27-66"]
        )
        ** 2
    ),
    bounds=(np.log(2), np.log(200)),
    method="bounded",
)
SF = float(np.exp(r.x))
print(f" S_F {SF:.1f} m/km")
for name, ws in (("cal", cal), ("hold", hold)):
    s = score(ws, (0.0012, 44.0, 50.0, 5.0), "slope2", SF)
    print(
        " ",
        name,
        {
            k: (
                round(v[0], 3) if v[0] is not None else None,
                round(v[0] / TARGET[k], 2) if v[0] else None,
            )
            for k, v in s.items()
        },
    )
    s0 = score(ws, (0.0012, 44.0, 50.0, 5.0), "old")
    print(
        " ",
        name,
        "before",
        {
            k: (
                round(v[0], 3) if v[0] is not None else None,
                round(v[0] / TARGET[k], 2) if v[0] else None,
            )
            for k, v in s0.items()
        },
    )

print(
    "\n== form slope2: fit F0 and S_F on the cal worlds"
    " (bands 0-27, 27-50, 50-66 + mountains 27-66); K_G 44, K_P 50, S_T 5"
)
res = minimize(
    lambda x: loss(cal, (np.exp(x[0]), 44.0, 50.0, 5.0), "slope2", np.exp(x[1])),
    [np.log(0.0012), np.log(20)],
    method="Nelder-Mead",
)
F0, SF = (float(np.exp(v)) for v in res.x)
print(f" F0 {F0:.5f} S_F {SF:.1f} m/km loss {res.fun:.3f}")
for name, ws in (("cal", cal), ("hold", hold), ("all", W)):
    s = score(ws, (F0, 44.0, 50.0, 5.0), "slope2", SF)
    print(
        " ",
        name,
        {
            k: (
                round(v[0], 3) if v[0] is not None else None,
                round(v[0] / TARGET[k], 2) if v[0] else None,
            )
            for k, v in s.items()
        },
    )
json.dump(
    {
        "F0": F0,
        "S_F": SF,
        "K_G": 44.0,
        "K_P": 50.0,
        "S_T": 5.0,
        "floor": FLOOR,
        "cal_worlds": [w["f"].split("/")[-1] for w in cal],
        "hold_worlds": [w["f"].split("/")[-1] for w in hold],
    },
    open(__file__.replace("calib.py", "calib_fit.json"), "w"),
    indent=1,
)

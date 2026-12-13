"""Mass ledger of the land cryosphere over one period: ``dS = P + I - R - E - D`` (CSE C1).

Terms (kg over the period, float64, whole domain):

==  =====================================  ========================================
P   accumulation into the cryo reservoirs   snow surviving into firn / onto the body
I   inflow across the domain boundary       0 for a closed or wrapped window
R   liquid release (firn + ice melt)         gross melt; refreeze not modelled, so the
                                            liquid release equals the melt; routing
                                            belongs to the water cycle (GWC-D)
E   vapour loss (firn + ice sublimation)    to the atmospheric column
D   solid discharge (calving sea + lake)    a solid export, never liquid runoff
N   numerical terms (dust removal, clamp)   reported apart; not physical sources
==  =====================================  ========================================

The seasonal snow cycle (snowfall, rain, snow melt) belongs to hydrology v45 and is not a
term here (no double count). A term that is not known makes the closure INDETERMINATE -
never a zero. The HARD closure tolerance is relative to the throughput of the period.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import contract as C

CLOSURE_REL_TOL = 1e-9  # HARD invariant (TZ CSE 9), relative to the period throughput

TERM_KEYS = {
    "P": ("accumulation",),
    "I": ("boundary",),
    "R": ("firn_melt", "ice_melt"),
    "E": ("firn_sublimation", "ice_sublimation"),
    "D": ("calving_sea", "calving_lake"),
}


@dataclass
class Ledger:
    years: float | None
    terms: dict = field(default_factory=dict)  # "P"/"I"/"R"/"E"/"D" -> kg or None
    status: dict = field(default_factory=dict)  # term -> status
    numerical_kg: float | None = None  # clamp - dust (added to the storage change)
    storage_change_kg: float | None = None
    source: str = ""

    def closure(self) -> dict:
        """``{"status": PASS/FAIL/INDETERMINATE, "residual_kg", "relative", "missing"}``."""
        missing = [k for k in ("P", "I", "R", "E", "D") if self.status.get(k) != C.VALID]
        if self.storage_change_kg is None:
            missing.append("dS")
        if self.numerical_kg is None:
            missing.append("N")
        if missing:
            return {"status": "INDETERMINATE", "residual_kg": None, "relative": None,
                    "missing": missing}  # fmt: skip
        t = self.terms
        expect = t["P"] + t["I"] - t["R"] - t["E"] - t["D"] + self.numerical_kg
        res = self.storage_change_kg - expect
        thr = max(t["P"], t["R"] + t["E"] + t["D"], abs(self.storage_change_kg), 1.0)
        rel = abs(res) / thr
        return {
            "status": "PASS" if rel <= CLOSURE_REL_TOL else "FAIL",
            "residual_kg": res,
            "relative": rel,
            "throughput_kg": thr,
            "missing": [],
        }


def from_handoff(summary, years: float = 1.0) -> Ledger:
    """Ledger of the current-epoch handoff window of ``years`` (the published state continued
    on a copy). Not materialised / stale handoff: every term has that status."""
    ho = (summary or {}).get("flux_handoff") or {}
    hs = ho.get("status")
    led = Ledger(years=years, source=f"flux_handoff window {years:g} yr")
    if hs in (C.STALE, C.NOT_GENERATED):
        for k in TERM_KEYS:
            led.terms[k] = None
            led.status[k] = hs
        return led
    win = None
    for w in ho.get("windows", []) or []:
        if abs(float(w.get("years", -1.0)) - years) < 1e-9:
            win = w
            break
    if win is None:
        st = hs if hs in (C.STALE, C.NOT_GENERATED) else C.NOT_GENERATED
        for k in TERM_KEYS:
            led.terms[k] = None
            led.status[k] = st
        return led
    terms = win["terms"]
    for k, keys in TERM_KEYS.items():
        known = all(kk in terms and terms[kk].get("known", True) for kk in keys)
        led.terms[k] = float(sum(terms[kk]["kg"] for kk in keys)) if known else None
        led.status[k] = C.VALID if known else C.UNKNOWN
    dust = terms.get("dust_removed", {}).get("kg")
    clamp = win.get("clamp_correction_kg")
    led.numerical_kg = None if dust is None or clamp is None else float(clamp) - float(dust)
    sc = win.get("storage_change_kg")
    led.storage_change_kg = None if sc is None else float(sc)
    return led

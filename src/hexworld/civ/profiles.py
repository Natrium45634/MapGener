"""Provisional scenario profiles of TZ 6.0 / 6.0.1 (package data, validated on load)."""

from __future__ import annotations

import hashlib
import json
from functools import cache
from importlib import resources


@cache
def _raw(name: str) -> str:
    return resources.files("hexworld.civ.data").joinpath(f"{name}.json").read_text(encoding="utf-8")


def load(name: str) -> dict:
    """A fresh copy of a profile file (callers may edit a scenario copy freely)."""
    return json.loads(_raw(name))


def config_hash() -> str:
    h = hashlib.sha256()
    for nm in (
        "era_profiles",
        "livelihood_profiles",
        "origin_profiles",
        "reference_profile",
        "resource_roles",
        "river_navigation_profiles",
    ):
        h.update(_raw(nm).encode())
    return h.hexdigest()[:16]


def era(era_id: str) -> dict:
    for p in load("era_profiles")["profiles"]:
        if p["id"] == era_id:
            return p
    raise KeyError(f"unknown era profile {era_id!r}")


def livelihood(lid: str) -> dict:
    for p in load("livelihood_profiles")["profiles"]:
        if p["id"] == lid:
            return p
    raise KeyError(f"unknown livelihood profile {lid!r}")


def validate() -> list:
    """T50: every era profile has valid weights, known permissions, roles and livelihoods."""
    errs = []
    roles = {r["id"] for r in load("resource_roles")["roles"]}
    lives = {p["id"] for p in load("livelihood_profiles")["profiles"]}
    rivers = {p["era_id"]: p for p in load("river_navigation_profiles")["era_river_profiles"]}
    vessels = {v["id"] for v in load("river_navigation_profiles")["vessels"]}
    for p in load("era_profiles")["profiles"]:
        w = p["weights"]
        if any(v < 0 for v in w.values()) or abs(sum(w.values()) - 1.0) > 1e-6:
            errs.append(f"{p['id']}: weights must be >= 0 and sum to 1")
        for r in p["role_ids"]:
            if r not in roles:
                errs.append(f"{p['id']}: unknown role {r}")
        for lv in p["livelihood_ids"]:
            if lv not in lives:
                errs.append(f"{p['id']}: unknown livelihood {lv}")
        rp = rivers.get(p["id"])
        if rp is None:
            errs.append(f"{p['id']}: no river profile")
        else:
            cw = rp["river_composite_weights"]
            if abs(sum(cw.values()) - 1.0) > 1e-6:
                errs.append(f"{p['id']}: river composite weights do not sum to 1")
            for v in rp["allowed_vessel_ids"] + rp["optional_user_enabled_vessel_ids"]:
                if v not in vessels:
                    errs.append(f"{p['id']}: unknown vessel {v}")
    for p in load("livelihood_profiles")["profiles"]:
        if abs(sum(p["factor_weights"].values()) - 1.0) > 1e-6:
            errs.append(f"{p['id']}: livelihood weights do not sum to 1")
    return errs

"""Export of the Toponymy 2.0 registry (TZ §14): JSONL and CSV of the names, the language
profiles, provinces and a summary with the §16 metrics and verdict."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from . import diagnostics as D
from .api import registry

CSV_FIELDS = (
    "feature_id", "feature_type", "display_ru", "display_en", "label_ru", "canonical_name",
    "origin_model", "origin_status", "family_id", "profile_id", "province_id",
    "province_zone", "derived_from_feature_id", "locked", "user_supplied",
    "fallback_level", "fallback_unresolved", "legacy_name", "aliases", "evidence",
)  # fmt: skip


def _row(r: dict) -> dict:
    ev = "; ".join(
        f"{e.get('predicate')}={e.get('value')} ({e.get('rule')})"
        for e in r.get("evidence") or []
        if isinstance(e, dict)
    )
    return {
        "feature_id": r.get("feature_id"),
        "feature_type": r.get("feature_type"),
        "display_ru": r.get("display_names", {}).get("ru"),
        "display_en": r.get("display_names", {}).get("en"),
        "label_ru": r.get("label_ru"),
        "canonical_name": r.get("canonical_name"),
        "origin_model": r.get("origin_model"),
        "origin_status": r.get("origin_status"),
        "family_id": r.get("family_id"),
        "profile_id": r.get("profile_id"),
        "province_id": r.get("province_index"),
        "province_zone": r.get("province_zone"),
        "derived_from_feature_id": r.get("derived_from_feature_id"),
        "locked": bool(r.get("locked")),
        "user_supplied": bool(r.get("user_supplied")),
        "fallback_level": r.get("fallback_level", 0),
        "fallback_unresolved": bool(r.get("fallback_unresolved")),
        "legacy_name": r.get("legacy_name"),
        "aliases": " | ".join(r.get("aliases") or []),
        "evidence": ev,
    }


def summary(reg: dict) -> dict:
    rows = D.rows_from_v2(reg["records"])
    m = D.metrics(rows)
    return {
        "schema": reg.get("schema"),
        "algorithm_version": reg.get("algorithm_version"),
        "name_seed": reg.get("name_seed"),
        "config_hash": reg.get("config_hash"),
        "active": bool(reg.get("active")),
        "objects": len(reg["records"]),
        "metrics": m,
        "verdict": D.verdict(m),
        "timings": (reg.get("diagnostics") or {}).get("timings"),
    }


def export(project, out) -> list[str]:
    """Write ``names.jsonl``, ``names.csv``, ``profiles.json``, ``provinces.json`` and
    ``summary.json`` into ``out``. Raises ValueError when the world has no v2 names."""
    reg = registry(project)
    if not reg or not reg.get("records"):
        raise ValueError("no Toponymy 2.0 names in this world (generate them first)")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    recs = [reg["records"][k] for k in sorted(reg["records"])]
    with (out / "names.jsonl").open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    with (out / "names.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in recs:
            w.writerow(_row(r))
    (out / "profiles.json").write_text(
        json.dumps(reg.get("profiles"), ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (out / "provinces.json").write_text(
        json.dumps(reg.get("provinces"), ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (out / "summary.json").write_text(
        json.dumps(summary(reg), ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )
    return ["names.jsonl", "names.csv", "profiles.json", "provinces.json", "summary.json"]

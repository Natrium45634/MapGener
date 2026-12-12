"""World bank B01..B10, synthetic maps, memory guard and the test/rebuild CLI forms
(TSG Performance 2.0, P6/P7/P11)."""

import numpy as np
import pytest

from hexworld.cli import build_parser
from hexworld.perf import devcli
from hexworld.perf import worldbank as wb


def test_bank_has_the_ten_worlds_of_the_tz():
    assert list(wb.WORLDS) == [f"B{i:02d}" for i in range(1, 11)]
    sizes = {n: w.size for n, w in wb.WORLDS.items()}
    assert sizes["B05"] == sizes["B09"] == "360x240"
    assert sizes["B08"] == "1000x800" and wb.WORLDS["B08"].heavy
    assert all(s == "500x300" for n, s in sizes.items() if n not in ("B05", "B08", "B09"))
    for n in wb.WORLDS:
        c = wb.world_config(n)
        assert (c.width, c.height) == (wb.WORLDS[n].width, wb.WORLDS[n].height)
        assert c.seed == wb.WORLDS[n].seed
    assert wb.world_config("b03").climate.latitude_center_deg == 66.0
    with pytest.raises(ValueError):
        wb.world("B11")


def test_synthetic_maps_have_their_feature():
    r = wb.synthetic("ridge")
    assert r.z.max() > 3000 and r.sea.any()
    d = wb.synthetic("depression")
    assert d.z.min() < 0 and not d.sea.any()  # dry land below sea level
    s = wb.synthetic("strait")
    lay = s.layout
    z = s.z.reshape(lay.height, lay.width)
    mid = z[lay.height // 2]
    assert (mid > 0).sum() > 0 and (mid < 0).sum() >= 1  # land - water - land
    c = wb.synthetic("chunk_river")
    assert c.layout.width > c.chunk_cols
    v = wb.synthetic("volcano")
    assert (~v.sea).sum() >= 1 and v.sea.mean() > 0.9  # one island in the ocean
    sh = wb.synthetic("shelf")
    assert ((sh.z < -40) & (sh.z > -200)).any() and sh.z.min() < -3000
    for name in wb.SYNTHETIC:  # deterministic
        assert np.array_equal(wb.synthetic(name).z, wb.synthetic(name).z)


def test_memory_guard_refuses_and_force_runs(monkeypatch):
    c = wb.world_config("B08")
    monkeypatch.setenv("HEXWORLD_WORKERS", "auto")  # memory_check may lower it
    monkeypatch.setattr(wb, "available_gb", lambda: 4.0)
    msg = devcli.memory_check(c)
    assert msg and "not started" in msg
    assert devcli.memory_check(c, force=True) is None
    monkeypatch.setattr(wb, "available_gb", lambda: None)  # unknown: do not block
    assert devcli.memory_check(c) is None
    monkeypatch.setattr(wb, "available_gb", lambda: 64.0)
    assert devcli.memory_check(c) is None
    # 14 GB free (this machine): 4 threads would not fit B08, one thread does
    monkeypatch.setenv("HEXWORLD_WORKERS", "4")
    monkeypatch.setattr(wb, "available_gb", lambda: 14.0)
    assert devcli.memory_check(c) is None
    assert int(__import__("os").environ["HEXWORLD_WORKERS"]) < 4


def test_auto_workers_follow_free_memory():
    from hexworld.perf import parallel

    assert parallel.auto_workers(None) == 1
    assert parallel.auto_workers(2.0) == 1
    many = parallel.auto_workers(64.0)
    assert 1 <= many <= parallel.MAX_DEFAULT
    assert parallel.auto_workers(4.5) <= 2  # 3.6 GB budget: 3.0 + 0.6 at most


def test_test_and_rebuild_forms_of_the_tz():
    p = build_parser()
    a = p.parse_args(["test", "--world", "B03", "--system", "cryosphere"])
    assert a.func is devcli.cmd_run and a.system == "cryosphere" and a.from_ is None
    a = p.parse_args(["rebuild", "--world", "B01", "--from", "hydrology"])
    assert a.func is devcli.cmd_run and a.from_ == "hydrology" and a.system is None
    a = p.parse_args(["dev", "bank"])
    assert a.func is devcli.cmd_bank


def test_export_profiles_write_only_what_they_ask_for(tmp_path):
    """P8 on a tiny world stopped after tectonics: the physics is the same for every
    profile (same fingerprint), only the written files differ."""
    import json

    from hexworld.cli import main

    base = ["test", "--seed", "ExpT", "--size", "24x16", "--system", "tectonics",
            "--cache-dir", str(tmp_path / "ck"), "--quiet"]  # fmt: skip
    files = {}
    for prof in ("none", "minimal", "system", "maps", "debug"):
        out = tmp_path / prof
        assert main([*base, "--export", prof, "--export-dir", str(out)]) == 0
        files[prof] = sorted(p.name for p in out.iterdir()) if out.exists() else []
    assert files["none"] == []
    assert files["minimal"] == ["metrics.json", "performance_report.json"]
    assert "system_layers.npz" in files["system"] and "maps" not in files["system"]
    assert "maps" in files["maps"] and "project" not in files["maps"]
    assert {"project", "maps", "fingerprint.json"} <= set(files["debug"])
    m = json.loads((tmp_path / "debug" / "metrics.json").read_text())
    assert m["ok"] and "v2" in m["groups"] and m["export"]["profile"] == "debug"
    rep = json.loads((tmp_path / "debug" / "performance_report.json").read_text())
    assert set(rep["export"]["export_s"]) >= {"project", "maps", "fingerprint"}


def test_generation_profiles_change_only_listed_settings():
    import dataclasses

    from hexworld.config import Config
    from hexworld.perf import profiles

    base = Config(seed="ProfT", width=20, height=12)
    assert profiles.apply(base, "standard") == base
    for name in ("fast", "fast_b", "reference"):
        cfg = profiles.apply(base, name)
        changed = set()
        for f in dataclasses.fields(base):
            a, b = getattr(base, f.name), getattr(cfg, f.name)
            if dataclasses.is_dataclass(a):
                changed |= {(f.name, g.name) for g in dataclasses.fields(a)
                            if getattr(a, g.name) != getattr(b, g.name)}  # fmt: skip
            elif a != b:
                changed.add(("", f.name))
        listed = {(s, k) for s, v in profiles.PROFILES[name].items() for k in v}
        assert changed == listed
        notes = profiles.differences(name)
        experimental = name in profiles.EXPERIMENTAL
        assert len(notes) == len(listed) + experimental
        assert experimental == notes[0].startswith("experimental")
    assert profiles.EXPERIMENTAL == {"fast", "fast_b"}


def test_lake_indicator_counts_resolved_bodies_only():
    from types import SimpleNamespace

    z = np.array([[100.0, 4500.0, 4600.0], [200.0, 300.0, 5000.0]])
    layers = {
        "elevation_m": z,
        "land_mask": np.ones_like(z, bool),
        # the statistical sub-hex lakes make the total fraction positive everywhere
        "lake_fraction_total": np.full_like(z, 0.02),
        "lake_body_id": np.array([[-1, 3, -1], [0, -1, -1]], np.int32),
    }
    project = SimpleNamespace(hydro=SimpleNamespace(layers=layers, summary={}))
    out = wb.reference_metrics(project)
    assert out["lake_hexes"] == 2 and out["lake_hexes_above_4km"] == 1

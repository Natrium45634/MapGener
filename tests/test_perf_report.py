"""TSG Performance 2.0, P12: the performance report of a run."""

from __future__ import annotations

import json
import time

from hexworld.perf.report import REPORT_NAME, SCHEMA, RunMeter, write_report


class _Project:
    timings = {"plates": 0.1, "crust": 0.2, "total": 0.3}
    stats = {"reused_stages": ["plates"]}
    warnings = ["w1"]
    config = None
    layout = None


def test_meter_reports_stages_cache_and_memory(tmp_path):
    m = RunMeter(kind="warm_cache", label="t")
    rep = m.wrap()
    rep("plates", 0.0)
    time.sleep(0.3)
    rep("crust", 0.5)
    _ = bytearray(8 << 20)
    time.sleep(0.3)
    out = m.finish(_Project())
    assert out["schema"] == SCHEMA and out["kind"] == "warm_cache"
    assert [s["stage"] for s in out["stages"]] == ["plates", "crust"]
    assert out["stages"][0]["wall_s"] >= 0.25
    assert out["cache"]["hit"] == ["plates"] and out["cache"]["miss"] == ["crust"]
    assert out["wall_s"] >= out["cpu_s"] - 0.05 and out["wait_s"] >= 0
    assert out["peak_rss_bytes"] and out["peak_rss_bytes"] > 1 << 20
    assert out["warnings_count"] == 1
    path = write_report(out, tmp_path)
    assert path.name == REPORT_NAME
    assert json.loads(path.read_text())["kind"] == "warm_cache"

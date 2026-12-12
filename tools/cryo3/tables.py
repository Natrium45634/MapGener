"""Markdown tables of the C3-2a minilab report from the analysis outputs.

python tools/cryo3/tables.py AN_DIR [AN_DIR ...] --ttol TTOL.json --timing TIMING_DIR > OUT.md
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path


def f(x, fmt):
    return "—" if x is None else format(x, fmt)


def short(status):
    s = str(status)
    if s == "converged":
        return "сошёлся"
    if s.startswith("d1_failed"):
        return "D1: застой ε=" + s.split("_")[3]
    if s == "d3_max_pseudo":
        return "D3: предел псевдошагов"
    if s == "no_steady_state":
        return "нет стационара (обнаружено)"
    return s


def runs_table(rows):
    out = [
        "| Прогон | Итог | Время, с | Итер. | Невязка, м/год | Баланс | Окно: ΔV / ΔS / IoU "
        "| К эталону: ΔV / ΔS / IoU / край p95 | Эталон |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        w = r.get("window") or {}
        v = r.get("vs_ref") or {}
        win = (
            f"{w['volume_rel']:+.1e} / {w['area_rel']:+.1e} / {w['iou']:.3f}"
            + (" ✓" if w.get("pass") else " ✗")
            if w
            else "—"
        )
        ref = (
            f"{v['volume_rel']:+.4f} / {v['area_rel']:+.3f} / {v['iou']:.3f} / "
            f"{v['margin_p95']:.1f}"
            if v
            else "—"
        )
        steady = (
            max(r.get("steady_ice") or 0, r.get("steady_free") or 0) if "steady_ice" in r else None
        )
        out.append(
            f"| `{r['tag']}` | {short(r['status'])} | {f(r.get('wall_s'), '.2f')} | "
            f"{r.get('iterations', '—')} | {f(steady, '.1e')} | {f(r.get('bal_rel'), '.0e')} | "
            f"{win} | {ref} | {r.get('ref_kind', '—')} |"
        )
    return "\n".join(out)


def convergence_matrix(rows):
    cell = defaultdict(lambda: [0, 0])
    for r in rows:
        k = (r["case"], r["res"], r["solver"])
        cell[k][1] += 1
        cell[k][0] += r["status"] == "converged"
    cases = sorted({(k[0], k[1]) for k in cell})
    out = ["| Задача | Сетка, км | D1 | D3 | D1+D3 |", "|---|---|---|---|---|"]
    for c, res in cases:
        vals = [cell[(c, res, s)] for s in ("d1", "d3", "d13")]
        out.append(f"| {c} | {res:g} | " + " | ".join(f"{a}/{b}" for a, b in vals) + " |")
    return "\n".join(out)


def timing_table(tdir, ttol):
    t = defaultdict(list)
    for p in Path(tdir).glob("*_rep*.json"):
        d = json.loads(p.read_text())
        key = (d["case"], d["res_km"], d["solver"])
        t[key].append((d["wall_s"], d["status"], d.get("peak_rss_mb"), d["counters"]))
    out = [
        "| Задача | Сетка | Решатель | Время, с (медиана, min–max) | Итог | Итерации / сборки / "
        "факторизации | RAM, МБ | Переходный до допуска, с (с нуля / с засева D0) | Доля |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for (c, res, s), v in sorted(t.items()):
        w = [x[0] for x in v]
        cnt = v[0][3]
        tz = ttol.get(f"{c}_r{res:g}_dt1", {}).get("wall_to_tol_s")
        td = ttol.get(f"{c}_r{res:g}_dt1_d0", {}).get("wall_to_tol_s")
        share = f"{st.median(w) / tz:.1f}×" if tz and v[0][1] == "converged" else "—"
        out.append(
            f"| {c} | {res:g} | {s} | {st.median(w):.2f} ({min(w):.2f}–{max(w):.2f}) | "
            f"{short(v[0][1])} | {cnt.get('iterations')} / {cnt.get('assemblies')} / "
            f"{cnt.get('factorizations')} | {f(st.median([x[2] for x in v]), '.0f')} | "
            f"{f(tz, '.1f')} / {f(td, '.1f')} | {share} |"
        )
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("an", nargs="+")
    p.add_argument("--ttol", required=True)
    p.add_argument("--timing", required=True)
    a = p.parse_args()
    ttol = json.loads(Path(a.ttol).read_text())
    for d in a.an:
        rows = json.loads((Path(d) / "runs.json").read_text())
        print(f"### {Path(d).name}\n")
        print(convergence_matrix(rows) + "\n")
        print(runs_table(rows) + "\n")
    print("### Время (3 повтора)\n")
    print(timing_table(a.timing, ttol))


if __name__ == "__main__":
    main()

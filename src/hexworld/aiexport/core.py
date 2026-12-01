"""Pure building blocks of the AI export (TZ 6.1.4): profiles, sector grid, short IDs,
area-weighted aggregation, river and deposit arithmetic, deterministic selection and the
text budget allocator. Nothing here reads a world; every function is tested on synthetic
numbers (N01–N12, A13–A24)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources

import numpy as np

UNKNOWN, NA, APPROX, ZERO, LOWER = "?", "—", "~", "0", "≥"
RELATION_STATUSES = (
    "natural_passable",
    "natural_blocked",
    "unknown",
    "hypothetical_portage",
    "hypothetical_engineering",
    "outside_scope",
)
NATURAL_STATUSES = frozenset(RELATION_STATUSES[:3])


@lru_cache(maxsize=1)
def profiles() -> dict:
    """The export profiles (CONFIG of the TZ, provisional caps)."""
    path = resources.files("hexworld.aiexport") / "data" / "export_profiles.json"
    return json.loads(path.read_text(encoding="utf-8"))


def profile(name: str) -> dict:
    p = profiles()["profiles"]
    if name not in p:
        raise KeyError(f"unknown export profile {name!r}; known: {sorted(p)}")
    return p[name]


# -- sectors --------------------------------------------------------------------------------


@dataclass(frozen=True)
class SectorGrid:
    """Search grid of the map: columns A.. west→east, rows 1.. from the top of the map.
    Half-open cells except the far edge (N09). ``y_down`` tells whether y grows towards the
    bottom of the map (HexWorld: y south) or towards the top (y north)."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float
    cols: int = 8
    rows: int = 6
    y_down: bool = True

    def col_row(self, x: float, y: float) -> tuple[int, int]:
        fx = (x - self.xmin) / (self.xmax - self.xmin)
        fy = (y - self.ymin) / (self.ymax - self.ymin)
        if not self.y_down:
            fy = 1.0 - fy
        c = min(self.cols - 1, max(0, int(math.floor(fx * self.cols))))
        r = min(self.rows - 1, max(0, int(math.floor(fy * self.rows))))
        return c, r

    def sector(self, x: float, y: float) -> str:
        c, r = self.col_row(x, y)
        return f"{chr(ord('A') + c)}{r + 1}"

    def span(self, xs, ys) -> str:
        """Sector range of a footprint: «B2–D3» (bounding sectors), or one sector."""
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        if xs.size == 0:
            return UNKNOWN
        cr = [self.col_row(float(x), float(y)) for x, y in zip(xs, ys, strict=True)]
        c0, c1 = min(c for c, _ in cr), max(c for c, _ in cr)
        r0, r1 = min(r for _, r in cr), max(r for _, r in cr)
        a = f"{chr(ord('A') + c0)}{r0 + 1}"
        b = f"{chr(ord('A') + c1)}{r1 + 1}"
        return a if a == b else f"{a}–{b}"


# -- short ids ------------------------------------------------------------------------------


def assign_short_ids(prefix: str, items: list, key=lambda it: it) -> dict:
    """``{source_id: 'R01'}`` in the given canonical order; source ids must be unique.
    Two digits up to 99, three after (no collisions inside a package)."""
    out: dict = {}
    width = 2 if len(items) < 100 else 3
    for i, it in enumerate(items):
        sid = key(it)
        if sid in out:
            raise ValueError(f"duplicate source id {sid!r} for prefix {prefix}")
        out[sid] = f"{prefix}{i + 1:0{width}d}"
    return out


# -- aggregation (§7 [Ф]) ---------------------------------------------------------------------


def area_share(known_area, eligible_area, qualifying_area) -> dict:
    """Share of qualifying land among the *known* eligible area and the coverage of the
    knowledge (N01): 30 of 60 known out of 100 eligible -> 50 % of known, coverage 60 %."""
    known, total, q = float(known_area), float(eligible_area), float(qualifying_area)
    return {
        "share_of_known": (q / known) if known > 0 else None,
        "coverage": (known / total) if total > 0 else None,
        "qualifying_km2": q,
        "known_km2": known,
        "eligible_km2": total,
    }


def weighted_mean(values, areas):
    """Area-weighted mean over valid cells (N02); None when nothing is known."""
    v = np.asarray(values, float)
    a = np.asarray(areas, float)
    ok = np.isfinite(v) & np.isfinite(a) & (a > 0)
    if not ok.any():
        return None
    return float((v[ok] * a[ok]).sum() / a[ok].sum())


def sum_distinct(items, key="id", value="t") -> float:
    """Sum of a quantity over *distinct* records (a lot referenced twice counts once; N03)."""
    seen: dict = {}
    for it in items:
        seen.setdefault(it[key], float(it[value]))
    return float(sum(seen.values()))


def sum_same_unit(items, unit: str) -> float:
    """Sum only records of one unit; mixing units raises (A20: ore, metal, carats, yield)."""
    units = {it["unit"] for it in items}
    if units - {unit}:
        raise ValueError(f"refusing to add {sorted(units)} to {unit}")
    return float(sum(float(it["value"]) for it in items))


def outlet_discharge(branch_q) -> float:
    """Discharge of a split mouth: disjoint outlets summed once, the trunk not added (N04)."""
    return float(sum(float(q) for q in branch_q))


def continuous_length(segments) -> float:
    """Length navigable without a break from the start (N05): segments (km, passable) in
    order from the mouth; stops at the first impassable one."""
    total = 0.0
    for km, ok in segments:
        if not ok:
            break
        total += float(km)
    return total


def disjoint_total(areas: dict, partition: set) -> float:
    """Total of an exclusive partition only (N10); overlays are never added in."""
    return float(sum(v for k, v in areas.items() if k in partition))


def fmt_share(x) -> str:
    """Percent with a non-zero small value shown as «<0.1 %», unknown as «?»."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return UNKNOWN
    p = 100.0 * float(x)
    if 0.0 < p < 0.1:
        return "<0,1 %"
    return f"{p:.0f} %" if p >= 10 else f"{p:.1f} %".replace(".", ",")


def fmt_num(x, sig: int = 3, unit: str = "") -> str:
    """Number with significant digits and thin grouping; unknown → «?», zero → «0»."""
    if x is None:
        return UNKNOWN
    x = float(x)
    if not math.isfinite(x):
        return UNKNOWN
    if x == 0:
        return ZERO + (f" {unit}" if unit else "")
    mag = int(math.floor(math.log10(abs(x))))
    nd = max(0, sig - 1 - mag)
    r = round(x, nd)
    s = f"{r:,.{nd}f}".replace(",", " ").replace(".", ",")
    return s + (f" {unit}" if unit else "")


def fmt_mass_t(t) -> str:
    if t is None or not math.isfinite(float(t)):
        return UNKNOWN
    t = float(t)
    for div, unit in ((1e9, "млрд т"), (1e6, "млн т"), (1e3, "тыс. т")):
        if t >= div:
            return fmt_num(t / div, 2, unit)
    return fmt_num(t, 2, "т")


# -- selection (§7) ---------------------------------------------------------------------------


def select(candidates: list, cap: int, metrics: list, protect=lambda c: False, stratum=None):
    """Deterministic selection under a cap.

    ``candidates`` are dicts with ``id``; ``metrics`` are key functions (higher first,
    None = unknown, never treated as zero, ranked after known values). Protected candidates
    are taken first (A15, N12); then the top of every metric in round robin, alternating
    strata (landmass, type) so small strategic objects are not crowded out by one continent.
    Returns (selected, info) where info lists the cutoff tie and the protected overflow."""
    by_id = {c["id"]: c for c in candidates}
    order = sorted(by_id)  # stable tie-break by id
    chosen: list = []
    prot = [i for i in order if protect(by_id[i])]
    info = {"protected": len(prot), "protected_overflow": max(0, len(prot) - cap), "ties": []}
    for i in prot[:cap]:
        chosen.append(i)
    if len(chosen) >= cap:
        return [by_id[i] for i in chosen], info

    def ranked(fn):
        known = [(fn(by_id[i]), i) for i in order]
        k = sorted([(v, i) for v, i in known if v is not None], key=lambda t: (-t[0], t[1]))
        u = [i for v, i in known if v is None]
        return [i for _v, i in k] + u

    lists = [ranked(fn) for fn in metrics] or [order]
    if stratum is not None:
        # round robin across strata inside every metric list
        def interleave(lst):
            groups: dict = {}
            for i in lst:
                groups.setdefault(stratum(by_id[i]), []).append(i)
            first = {i: k for k, i in enumerate(lst)}
            keys = sorted(groups, key=lambda g: first[groups[g][0]])
            out, k = [], 0
            while any(groups[g] for g in keys):
                g = keys[k % len(keys)]
                if groups[g]:
                    out.append(groups[g].pop(0))
                k += 1
            return out

        lists = [interleave(lst) for lst in lists]
    pos = [0] * len(lists)
    while len(chosen) < cap and any(p < len(lst) for p, lst in zip(pos, lists, strict=True)):
        for m, lst in enumerate(lists):
            while pos[m] < len(lst) and lst[pos[m]] in chosen:
                pos[m] += 1
            if pos[m] < len(lst) and len(chosen) < cap:
                chosen.append(lst[pos[m]])
                pos[m] += 1
    # tie at the natural cutoff of the first metric (its cap-th value): disclose it
    if metrics and len(chosen) == cap and len(lists[0]) > cap:
        first = ranked(metrics[0])
        v = metrics[0](by_id[first[cap - 1]])
        if v is not None:
            tied = [i for i in order if i not in chosen and metrics[0](by_id[i]) == v]
            if tied:
                info["ties"] = tied
    return [by_id[i] for i in chosen], info


# -- Markdown and the budget allocator (§3) ----------------------------------------------------


def md_escape(s) -> str:
    return str(s).replace("|", "/").replace("\n", " ").strip()


def md_table(header: list, rows: list) -> list:
    """Lines of a Markdown table (pipes in cells are replaced, never break a row)."""
    out = [
        "| " + " | ".join(md_escape(h) for h in header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    for r in rows:
        out.append("| " + " | ".join(md_escape(c) for c in r) + " |")
    return out


@dataclass
class Section:
    """A passport section: protected head lines, a table (rows can be cut down to
    ``min_rows`` with an explicit «показано k из n» line) and optional prose (dropped first)."""

    key: str
    title: str
    head: list = field(default_factory=list)
    header: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    row_ids: list = field(default_factory=list)
    min_rows: int = 0
    total: int | None = None  # size of the candidate set (denominator)
    prose: list = field(default_factory=list)
    tail: list = field(default_factory=list)  # protected lines after the table
    priority: int = 5  # lower = cut first
    shown: int | None = None

    def lines(self, n_rows: int | None = None, prose: bool = True) -> list:
        n = len(self.rows) if n_rows is None else n_rows
        out = [f"## {self.title}", ""] + list(self.head)
        if self.head:
            out.append("")
        if self.header and n > 0:
            out += md_table(self.header, self.rows[:n])
            total = self.total if self.total is not None else len(self.rows)
            if n < total:
                rest = [i for i in self.row_ids[n:] if i]
                tail = f"; не показаны: {', '.join(rest[:12])}" if rest else ""
                more = "…" if len(rest) > 12 else ""
                out.append("")
                out.append(f"Показано {n} из {total}{tail}{more}.")
            out.append("")
        elif self.header:
            out += [f"Нет объектов в охвате (из {self.total or 0}).", ""]
        out += list(self.tail)
        if self.tail:
            out.append("")
        if prose and self.prose:
            out += list(self.prose) + [""]
        return out


class BudgetOverflow(RuntimeError):
    """The protected part of the passport does not fit the hard cap of the profile."""


def fit_budget(preamble: list, sections: list, target: int, cap: int, postamble=()) -> tuple:
    """Fit the passport into ``target`` characters if possible, never above ``cap``.

    Order of cuts (§3): optional prose of low-priority sections first, then table rows
    of the lowest priority sections down to their minimum, with an explicit count line.
    Never cuts inside a line; counts the final text. Returns (text, report)."""
    state = {s.key: [len(s.rows), True] for s in sections}

    def build():
        lines = list(preamble)
        for s in sections:
            n, pr = state[s.key]
            lines += s.lines(n, pr)
        lines += list(postamble)
        return "\n".join(lines).rstrip() + "\n"

    text = build()
    cuts = []
    # 1) optional prose of the least important sections, down to the target
    for s in sorted(sections, key=lambda s: (s.priority, s.key)):
        if len(text) <= target:
            break
        if s.prose and state[s.key][1]:
            state[s.key][1] = False
            cuts.append(f"{s.key}: prose")
            text = build()
    # 2) table rows, evenly across sections, only while the text is above the middle between
    # the target and the hard cap (the target is a goal, the cap is the limit)
    soft = (target + cap) // 2
    while len(text) > soft:
        cand = [s for s in sections if state[s.key][0] > s.min_rows]
        if not cand:
            break
        # cut one row where the most rows remain per unit of priority, so every table
        # shrinks evenly and important sections keep more (never below the minimum)
        s = max(cand, key=lambda s: ((state[s.key][0] - s.min_rows) / s.priority, s.key))
        state[s.key][0] -= 1
        text = build()
    for s in sections:
        s.shown = state[s.key][0]
        if s.shown < len(s.rows):
            cuts.append(f"{s.key}: {s.shown}/{len(s.rows)}")
    if len(text) > cap:
        raise BudgetOverflow(
            f"обязательная часть паспорта ({len(text)} знаков) больше предела профиля ({cap}); "
            "выберите более широкий профиль или сузьте область"
        )
    return text, {
        "chars": len(text),
        "bytes": len(text.encode("utf-8")),
        "cuts": cuts,
        "target": target,
        "cap": cap,
    }

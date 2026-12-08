"""Fragmentation metrics of display labels on a supplied complete parent graph (§4.6).

The ``audit`` logic is the reference ``spatial_audit.py`` of the Polar Systems &
Cryolandscape 2.1 package (``tools/polar/spatial_audit.py``, kept verbatim there), reformatted
for the package so the GUI and the exports compute the same numbers as the standalone
script. Areas are the parent areas associated with a display label, not exact sub-type
areas; fragmentation is not a physical error by itself.
"""

import math
from collections import defaultdict

UNKNOWN = {"", "mixed", "unknown", "unresolved", "null", "none", "nan", "na", "n/a"}


def quantile(values, q):
    s = sorted(values)
    if not s:
        return None
    t = (len(s) - 1) * q
    lo = int(t)
    return s[lo] + (t - lo) * (s[min(lo + 1, len(s) - 1)] - s[lo])


def audit(nodes, edges, complete_graph=False):
    if not complete_graph:
        raise ValueError("Adapter must attest complete graph including wrap edges")
    data = {}
    root = {}
    size = {}
    groups = defaultdict(
        lambda: {
            "nodes": 0,
            "known_nodes": 0,
            "parent_area_km2": 0.0,
            "known_area_km2": 0.0,
            "mixed_area_km2": 0.0,
            "unknown_area_km2": 0.0,
            "edges": 0,
            "edge_km": 0.0,
            "known_edges": 0,
            "known_edge_km": 0.0,
            "different_edges": 0,
            "different_edge_km": 0.0,
        }
    )

    def get(row, key):
        if key not in row or row[key] is None:
            raise ValueError("missing " + key)
        return str(row[key]).strip()

    def positive(row, key):
        x = float(get(row, key))
        if not math.isfinite(x) or x <= 0:
            raise ValueError("nonpositive/nonfinite " + key)
        return x

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a

    def union(a, b):
        a, b = find(a), find(b)
        if a == b:
            return
        if size[a] < size[b] or (size[a] == size[b] and a > b):
            a, b = b, a
        root[b] = a
        size[a] += size[b]

    for r in nodes:
        i = get(r, "hex_id")
        p = get(r, "parent_id")
        scope = get(r, "scope_id")
        if not i or i in data or not p or not scope:
            raise ValueError("duplicate/empty node ID, parent or scope")
        a = positive(r, "area_km2")
        label = get(r, "subbiome")
        known = label.lower() not in UNKNOWN
        g = (scope, p)
        data[i] = (g, a, label, known)
        v = groups[g]
        v["nodes"] += 1
        v["parent_area_km2"] += a
        if known:
            root[i] = i
            size[i] = 1
            v["known_nodes"] += 1
            v["known_area_km2"] += a
        else:
            v["mixed_area_km2" if label.lower() == "mixed" else "unknown_area_km2"] += a
    if not data:
        raise ValueError("empty graph")
    seen = set()
    for r in edges:
        a, b = get(r, "a"), get(r, "b")
        length = positive(r, "edge_km")
        k = tuple(sorted((a, b)))
        if a == b or k in seen or a not in data or b not in data:
            raise ValueError("self, duplicate or unknown endpoint edge")
        seen.add(k)
        ga, _, la, ka = data[a]
        gb, _, lb, kb = data[b]
        if ga != gb:
            raise ValueError("cross-parent/scope edge in internal graph")
        v = groups[ga]
        v["edges"] += 1
        v["edge_km"] += length
        if ka and kb:
            v["known_edges"] += 1
            v["known_edge_km"] += length
            if la == lb:
                union(a, b)
            else:
                v["different_edges"] += 1
                v["different_edge_km"] += length
    comps = {}
    for i, (g, a, label, known) in data.items():
        if not known:
            continue
        k = find(i)
        if k not in comps:
            comps[k] = [g, label, 0.0, 0, i]
        c = comps[k]
        c[2] += a
        c[3] += 1
        c[4] = min(c[4], i)
    by_group = defaultdict(list)
    by_type = defaultdict(list)
    for g, label, a, n, i in comps.values():
        by_group[g].append((a, n, i))
        by_type[(g, label)].append((a, n, i))

    def stats(c):
        aa = [a for a, n, i in c]
        total = sum(aa)
        return {
            "component_count": len(c),
            "associated_area_km2": total,
            "components_per_100000_km2": len(c) * 100000 / total if total else None,
            "component_area_p10_km2": quantile(aa, 0.1),
            "component_area_p50_km2": quantile(aa, 0.5),
            "component_area_p90_km2": quantile(aa, 0.9),
            "max_component_km2": max(aa, default=None),
            "single_hex_component_area_share": sum(a for a, n, i in c if n == 1) / total
            if total
            else None,
            "largest_component_area_share": max(aa) / total if total else None,
            "largest_components": [
                {"canonical_hex_id": i, "associated_area_km2": a, "nodes": n}
                for a, n, i in sorted(c, key=lambda x: (-x[0], x[2]))[:10]
            ],
        }

    out = []
    type_stats = defaultdict(dict)
    for (g, label), c in sorted(by_type.items()):
        type_stats[g][label] = stats(c)
    for g, v in sorted(groups.items()):
        v.update(stats(by_group[g]))
        v.update(
            scope_id=g[0],
            parent_id=g[1],
            known_area_share=v["known_area_km2"] / v["parent_area_km2"],
            known_edge_share=v["known_edges"] / v["edges"] if v["edges"] else None,
            known_edge_length_share=v["known_edge_km"] / v["edge_km"] if v["edge_km"] else None,
            different_edge_share=v["different_edges"] / v["known_edges"]
            if v["known_edges"]
            else None,
            different_edge_length_share=v["different_edge_km"] / v["known_edge_km"]
            if v["known_edge_km"]
            else None,
            different_boundary_km_per_1000_parent_km2=1000
            * v["different_edge_km"]
            / v["parent_area_km2"],
            by_type=type_stats[g],
        )
        out.append(v)
    return {
        "status": "METRICS_ONLY",
        "nodes": len(data),
        "edges": len(seen),
        "groups": out,
        "limitations": (
            "Completeness attested by adapter, not verified here. Components describe display "
            "labels on supplied graph; associated area is not exact subtype area. Unknown/mixed "
            "excluded. Fragmentation is not a physical error by itself."
        ),
    }

"""Split–rejoin networks: discharge and stream orders on a DAG (TZ 6.1.2 §6, T70).

The owner's D6 graph is a tree, so ordinary reaches never split. Where a network does
split (an anabranch around an island, delta distributaries) the edges form a DAG with
explicit split fractions. Rules:

* **discharge**: at a split ``Q_k = alpha_k * Q_in`` with ``alpha_k >= 0`` and
  ``sum alpha = 1``; at a rejoin the inflows add, so the water around an island is the
  same water, never counted twice (a split then rejoin returns exactly ``Q_in``);
* **Shreve magnitude** counts each *source* once: a node's magnitude is the number of
  distinct upstream sources (a set union), so a split–rejoin does not double a head;
* **Strahler** is taken on the backbone (the branch with the largest fraction at every
  split); minor branches carry the order of the reach they leave and are flagged.
"""

from __future__ import annotations

from collections import defaultdict


def dag_flow(edges, local, splits=None):
    """``edges``: ``[(u, v), ...]`` directed downstream; ``local``: inflow of every node
    (m³/s); ``splits``: ``{u: {v: alpha}}`` for nodes with several outflows.

    Returns ``(q_node, q_edge, shreve, strahler, minor_edges)``."""
    out = defaultdict(list)
    indeg = defaultdict(int)
    nodes = set(local)
    for u, v in edges:
        out[u].append(v)
        indeg[v] += 1
        nodes.update((u, v))
    splits = splits or {}
    for u, vs in out.items():
        if len(vs) > 1:
            a = splits.get(u)
            if a is None or set(a) != set(vs):
                raise ValueError(f"node {u!r} splits without fractions for every branch")
            if any(x < 0 for x in a.values()) or abs(sum(a.values()) - 1.0) > 1e-9:
                raise ValueError(f"split fractions of {u!r} must be >= 0 and sum to 1")
    # topological order (Kahn), deterministic by node sort
    deg = {n: indeg.get(n, 0) for n in nodes}
    ready = sorted(n for n in nodes if deg[n] == 0)
    order = []
    while ready:
        n = ready.pop(0)
        order.append(n)
        for v in sorted(out.get(n, [])):
            deg[v] -= 1
            if deg[v] == 0:
                ready.append(v)
                ready.sort()
    if len(order) != len(nodes):
        raise ValueError("the network has a cycle")
    q_in = defaultdict(float)
    sources = defaultdict(set)
    q_node, q_edge = {}, {}
    upstream_edges = defaultdict(list)
    for u, v in edges:
        upstream_edges[v].append(u)
    for n in order:
        if not upstream_edges.get(n):
            sources[n].add(n)
        q = q_in[n] + float(local.get(n, 0.0))
        q_node[n] = q
        vs = out.get(n, [])
        for v in vs:
            a = 1.0 if len(vs) == 1 else splits[n][v]
            q_edge[(n, v)] = q * a
            q_in[v] += q * a
            sources[v] |= sources[n]
    shreve = {n: len(sources[n]) for n in order}
    # Strahler on the backbone: minor branches (smaller fraction) do not raise orders; an
    # edge stays minor downstream of a minor branch until it rejoins the backbone
    split_minor = set()
    for u, vs in out.items():
        if len(vs) > 1:
            main = max(vs, key=lambda v: (splits[u][v], str(v)))
            split_minor.update((u, v) for v in vs if v != main)
    minor = set()
    minor_node = {}
    for n in order:
        ins = upstream_edges.get(n, [])
        minor_node[n] = bool(ins) and all((u, n) in minor for u in ins)
        for v in out.get(n, []):
            if (n, v) in split_minor or minor_node[n]:
                minor.add((n, v))
    strahler = {}
    for n in order:
        ins = [strahler[u] for u in upstream_edges.get(n, []) if (u, n) not in minor]
        if not ins:
            # a node reached only by minor branches keeps their order
            ins_m = [strahler[u] for u in upstream_edges.get(n, [])]
            strahler[n] = max(ins_m) if ins_m else 1
            continue
        ins.sort(reverse=True)
        strahler[n] = ins[0] + 1 if len(ins) > 1 and ins[1] == ins[0] else ins[0]
    return q_node, q_edge, shreve, strahler, sorted(minor)

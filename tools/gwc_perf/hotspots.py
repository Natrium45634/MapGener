"""GWC-PERF: readable hotspot tables from a cProfile dump.

Usage: python tools/gwc_perf/hotspots.py FILE.pstats [--top N] [--callers PATTERN ...]
Prints the top functions by own time and by cumulative time (paths shortened to the
package) and, for every PATTERN, the callers of the matching functions with their share.
"""

from __future__ import annotations

import pstats
import re
import sys


def short(key):
    f, line, fn = key
    f = re.sub(r".*/site-packages/", "", f)
    f = re.sub(r".*/src/hexworld/", "", f)
    return f"{f}:{line}({fn})"


def table(st, idx, n):
    rows = sorted(st.stats.items(), key=lambda kv: -kv[1][idx])[:n]
    out = []
    for k, (_cc, nc, tt, ct, _cl) in rows:
        out.append(f"{tt:9.2f} {ct:9.2f} {nc:9d}  {short(k)}")
    return out


def callers(st, pat, n=15):
    out = []
    for k, (_cc, nc, tt, ct, cl) in st.stats.items():
        if re.search(pat, short(k)):
            out.append(f"-- {short(k)}  own {tt:.2f}s cum {ct:.2f}s calls {nc}")
            for ck, v in sorted(cl.items(), key=lambda kv: -kv[1][3])[:n]:
                out.append(f"     {v[3]:9.2f}s cum {v[1]:8d} calls  <- {short(ck)}")
    return out


def main(argv):
    st = pstats.Stats(argv[0])
    n = int(argv[argv.index("--top") + 1]) if "--top" in argv else 40
    print(f"total {st.total_tt:.1f} s\n== own time (own, cum, calls) ==")
    print("\n".join(table(st, 2, n)))
    print("== cumulative ==")
    print("\n".join(table(st, 3, n)))
    if "--callers" in argv:
        for pat in argv[argv.index("--callers") + 1 :]:
            print("\n".join(callers(st, pat)))


if __name__ == "__main__":
    main(sys.argv[1:])

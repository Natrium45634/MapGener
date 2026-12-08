"""GWC-PERF: line-level hotspots from a py-spy ``raw`` (collapsed stack) recording.

Usage: python tools/gwc_perf/spy_lines.py FILE.raw [--top N]
Each sample is charged to the innermost frame inside ``hexworld`` (library frames below it
are folded into that source line), giving the share of wall time per source line and per
function of the generator.
"""

from __future__ import annotations

import re
import sys
from collections import Counter

FRAME = re.compile(r"^(?P<fn>.*) \((?P<file>[^()]*):(?P<line>\d+)\)$")


def parse(path):
    lines, funcs, total = Counter(), Counter(), 0
    for raw in open(path, encoding="utf-8", errors="replace"):
        raw = raw.rstrip("\n")
        if not raw:
            continue
        stack, _, n = raw.rpartition(" ")
        try:
            n = int(n)
        except ValueError:
            continue
        total += n
        hit = None
        for fr in stack.split(";"):
            m = FRAME.match(fr)
            if m and re.search(r"(^|/)hexworld/", m["file"]):
                hit = m
        if hit is None:
            lines["<outside hexworld>"] += n
            continue
        f = re.sub(r"^(.*/)?hexworld/", "", hit["file"])
        lines[f"{f}:{hit['line']} {hit['fn']}"] += n
        funcs[f"{f} {hit['fn']}"] += n
    return lines, funcs, total


def main(argv):
    top = int(argv[argv.index("--top") + 1]) if "--top" in argv else 40
    lines, funcs, total = parse(argv[0])
    print(f"samples {total}")
    print("== source lines (share of samples) ==")
    for k, v in lines.most_common(top):
        print(f"{100 * v / total:6.2f}%  {k}")
    print("== functions ==")
    for k, v in funcs.most_common(top):
        print(f"{100 * v / total:6.2f}%  {k}")


if __name__ == "__main__":
    main(sys.argv[1:])

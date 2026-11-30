"""Multiple-flow-direction (MFD) shares of hillslope water (TZ 6.1.2 §3 item 3, T24).

The drainage topology of the network stays the owner's D6 single-flow graph. This is a
*separate semantic representation* for hillslopes: the water of a cell spread over its
lower neighbours with weights ``tan(beta_k)^p * L_k`` (Freeman / Quinn style, contour
length ``L`` equal for the six sides of a regular hex), non-negative and summing to one.
It carries no channel: the map never draws it as six rivers, and the network's discharge is
not taken from it (the owner's D6 discharge is the channel value). A cell with no lower
neighbour (pit, flat, sink) gives all its share to its D6 receiver, so water is conserved.
"""

from __future__ import annotations

import numpy as np

MFD_EXPONENT = 1.1  # Freeman (1991) [К]


def mfd_fractions(z, nbr, receiver, x_km, y_km, p: float = MFD_EXPONENT):
    """``(n, 6)`` weights of every cell towards its six neighbours (``nbr`` (n, 6), -1 none).

    Rows sum to one; weight goes only downhill; a cell without a lower neighbour sends
    everything to ``receiver`` (its terminal keeps it: weight 0 everywhere)."""
    z = np.asarray(z, dtype=np.float64).ravel()
    x = np.asarray(x_km, dtype=np.float64).ravel()
    y = np.asarray(y_km, dtype=np.float64).ravel()
    nbr = np.asarray(nbr, dtype=np.int64)
    rc = np.asarray(receiver, dtype=np.int64).ravel()
    n = z.size
    ok = nbr >= 0
    j = np.where(ok, nbr, 0)
    dist_m = np.hypot(x[j] - x[:, None], y[j] - y[:, None]) * 1000.0
    drop = z[:, None] - z[j]
    down = ok & (drop > 0) & (dist_m > 0)
    tanb = np.where(down, drop / np.maximum(dist_m, 1e-9), 0.0)
    w = np.where(down, tanb**p, 0.0)
    w[rc == np.arange(n)] = 0.0  # a terminal (sea, sink) keeps its water
    s = w.sum(axis=1)
    has = s > 0
    w[has] /= s[has, None]
    # no lower neighbour: everything to the D6 receiver (if it is a neighbour)
    cells = np.nonzero(~has & (rc != np.arange(n)))[0]
    for c in cells.tolist():
        k = np.nonzero(nbr[c] == rc[c])[0]
        if k.size:
            w[c, int(k[0])] = 1.0
    return w


def mfd_for_project(project):
    """MFD hillslope shares of a project (read-only; computed on request, not stored)."""
    from .geometry import _nbr_table

    lay = project.layout
    L = project.hydro.layers
    hx, hy = lay.centers()
    return mfd_fractions(L["elevation_m"], _nbr_table(lay), L["flow_receiver"], hx, hy)

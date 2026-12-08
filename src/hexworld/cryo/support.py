"""The one read model of the canonical land ice for physical consumers (CRYO-FIX-02 N03/N06).

Every physical consumer (isostasy, erosion, lakes, hydrology, volcanism, minerals,
subglacial objects, hazards, atlas) reads the published revision through
:class:`IceSupport`: the body fraction ``f`` of the cell, the local thickness **on the body**
and the masses of every reservoir. A binary mask (``display_mask``) is for maps only; no
physics follows from ``f >= 0.5``.

Mass and geometry contract (per cell ``i``)::

    A_i            cell area (m2), A_b = A_i f   body support
    M_dense        dense glacier ice (kg)            cryo_ice_mass_kg
    M_firn_on      firn inside the body footprint    cryo_firn_on_body_kg
    M_firn_free    firn / perennial snow outside it  cryo_standalone_firn_kg
    M_snow         seasonal snow: not a stock of the annual kernel (0, named explicitly)
    H_dense_on   = M_dense / (rho_i A_b)
    H_geom_on    = H_dense_on + M_firn_on / (rho_firn A_b)       geometric body thickness
    H_ie_on      = (M_dense + M_firn_on) / (rho_i A_b)           ice equivalent on the body
    q            = g (M_dense + M_firn_on + M_firn_free + M_snow) / A_i    all-reservoir load

``f = 0`` with mass > 0 has no support: the thickness on the body is undefined
(``valid_on`` False, value 0) and the mass is reported as ``unsupported_mass_kg`` - never
spread over the cell silently.

Vertical datum (N06): the kernel bed ``z`` is the hydro elevation minus the sea level of the
world (m above sea level); the published ice surface is ``bed_under_body + H_geom_on`` on an
undeformed bed. The kernel climate (SMB) lifts an ice facet by ``(1 - rho_i/rho_m) H_dense``:
the surface of an Airy-compensated column (the bed sinking ``rho_i/rho_m H``) - that
compensation lives only in the SMB altitude, it is never applied to the bed or relief, and
the delayed isostasy of the Earth stage (``bedrock_deflection_m``) is a separate diagnostic
that is not added to the kernel. The cell-mean surface of a hex is
``z + f H_geom_on (+ w where a deflection is shown)``, since ``f zb_body + (1-f) zb_bare = z``.

Point objects (a vent, a deposit) on a partly covered hex: without a sub-hex position the
cover is a probability ``f`` (``state = "unknown"``), never an automatic block or an
automatic "ice free". Area aggregates are weighted by ``f A`` (or by mass).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

RHO_ICE = 917.0
RHO_FRESH = 1000.0
G = 9.81
#: a hex is "fully" covered (no ice-free share left for a point object) above this fraction
FULL_COVER = 1.0 - 1e-6


def overlap_bounds(f_a, f_b):
    """Fréchet bounds of the shared area of two sub-hex footprints with unknown positions
    (shares of the cell): ``max(0, a + b - 1) <= a & b <= min(a, b)``."""
    a = np.clip(np.asarray(f_a, np.float64), 0.0, 1.0)
    b = np.clip(np.asarray(f_b, np.float64), 0.0, 1.0)
    return np.maximum(a + b - 1.0, 0.0), np.minimum(a, b)


@dataclass
class IceSupport:
    """Canonical land ice of one revision as seen by the physical consumers (flat arrays)."""

    f: np.ndarray
    area_m2: np.ndarray
    m_dense_kg: np.ndarray
    m_firn_on_kg: np.ndarray
    m_firn_free_kg: np.ndarray
    rho_firn: np.ndarray
    bed_under_body_m: np.ndarray | None = None
    revision: str | None = None
    source: str = "cryo_unified"
    m_snow_kg: np.ndarray | None = None
    meta: dict = field(default_factory=dict)
    #: surface shares of the cell outside the body: standalone / relic firn and perennial
    #: snow (exclusive with ``f``; ``None`` for a legacy world)
    firn_free_f: np.ndarray | None = None
    snow_f: np.ndarray | None = None

    # -- construction --------------------------------------------------------------------
    @classmethod
    def from_layers(cls, layers, summary=None):
        """From published layers: the canonical ``cryo_*`` set, else a legacy world (its
        cell-mean thickness, ``source = "legacy_cell_mean"``: f is 1 where ice > 0)."""
        flat = lambda k: np.nan_to_num(np.asarray(layers[k], np.float64)).ravel()  # noqa: E731
        if "cryo_body_fraction_cell" in layers:
            f = np.clip(flat("cryo_body_fraction_cell"), 0.0, 1.0)
            A = flat("cryo_cell_area_m2")
            rho = np.asarray(layers["cryo_firn_density_kg_m3"], np.float64).ravel()
            return cls(
                f=f,
                area_m2=A,
                m_dense_kg=flat("cryo_ice_mass_kg"),
                m_firn_on_kg=flat("cryo_firn_on_body_kg"),
                m_firn_free_kg=flat("cryo_standalone_firn_kg"),
                rho_firn=np.where(np.isfinite(rho) & (rho > 0), rho, RHO_ICE),
                bed_under_body_m=flat("cryo_bed_under_body_m"),
                revision=(summary or {}).get("revision"),
                source="cryo_unified",
                firn_free_f=flat("cryo_standalone_firn_fraction_cell")
                if "cryo_standalone_firn_fraction_cell" in layers
                else None,
                snow_f=flat("cryo_perennial_snow_fraction_cell")
                if "cryo_perennial_snow_fraction_cell" in layers
                else None,
            )
        key = "land_ice_thickness_m" if "land_ice_thickness_m" in layers else "ice_thickness_m"
        if key not in layers:
            return None
        h = np.maximum(flat(key), 0.0)
        n = h.size
        A = np.ones(n)  # legacy: per m2 of the cell (no area published)
        return cls(
            f=(h > 0).astype(np.float64),
            area_m2=A,
            m_dense_kg=h * RHO_ICE * A,
            m_firn_on_kg=np.zeros(n),
            m_firn_free_kg=np.zeros(n),
            rho_firn=np.full(n, RHO_ICE),
            source="legacy_cell_mean",
        )

    @classmethod
    def from_project(cls, project):
        """The canonical revision of a project (``None`` without any land ice layer)."""
        from .stage import canonical

        C, s = canonical(project)
        if C is not None:
            return cls.from_layers(C, s)
        e = getattr(project, "earth", None)
        if e is not None and "land_ice_thickness_m" in e.layers:
            return cls.from_layers(e.layers)
        return None

    # -- the contract ----------------------------------------------------------------------
    @property
    def n(self):
        return self.f.size

    @property
    def body_area_m2(self):
        return self.f * self.area_m2

    @property
    def valid_on(self):
        """A body support exists (thickness on the body defined)."""
        return self.body_area_m2 > 0

    def _on(self, num):
        Ab = self.body_area_m2
        return np.where(Ab > 0, num / np.maximum(Ab, 1e-30), 0.0)

    @property
    def frozen_surface_share(self):
        """Share of the cell surface that is perennially frozen: the body, standalone / relic
        firn and perennial snow (no open water can lie there)."""
        z = np.zeros(self.n)
        a = self.f + (z if self.firn_free_f is None else self.firn_free_f)
        return np.clip(a + (z if self.snow_f is None else self.snow_f), 0.0, 1.0)

    @property
    def h_dense_on(self):
        return self._on(self.m_dense_kg / RHO_ICE)

    @property
    def h_geom_on(self):
        return self._on(self.m_dense_kg / RHO_ICE + self.m_firn_on_kg / self.rho_firn)

    @property
    def h_ie_on(self):
        return self._on((self.m_dense_kg + self.m_firn_on_kg) / RHO_ICE)

    @property
    def snow_kg(self):
        return np.zeros(self.n) if self.m_snow_kg is None else self.m_snow_kg

    @property
    def total_mass_kg(self):
        return self.m_dense_kg + self.m_firn_on_kg + self.m_firn_free_kg + self.snow_kg

    @property
    def load_kg_m2(self):
        """All-reservoir surface load per m2 of the cell (kg/m2; times g = Pa)."""
        return self.total_mass_kg / np.maximum(self.area_m2, 1e-30)

    @property
    def load_pa(self):
        return G * self.load_kg_m2

    @property
    def load_ie_cell_m(self):
        """All-reservoir load as an ice-equivalent thickness over the full cell (m)."""
        return self.load_kg_m2 / RHO_ICE

    @property
    def unsupported_mass_kg(self):
        """Body mass (dense + firn on body) of cells without a body support."""
        return np.where(self.valid_on, 0.0, self.m_dense_kg + self.m_firn_on_kg)

    def thick_fraction(self, min_thickness_m):
        """Share of the cell under a body whose local geometric thickness exceeds a process
        threshold (the body is taken as uniform on its support: P0)."""
        return np.where(self.h_geom_on > float(min_thickness_m), self.f, 0.0)

    def display_mask(self, threshold=0.5, min_thickness_m=0.0):
        """Binary map mask - visualisation only (no physical consumer reads it)."""
        return (self.f >= threshold) & (self.h_geom_on > min_thickness_m)

    def point_cover(self, idx, min_thickness_m=0.0):
        """Cover of a point object in hex ``idx`` whose sub-hex position is unknown:
        ``(probability, state)`` with state ``ice_free`` / ``ice_covered`` / ``unknown``."""
        i = int(idx)
        p = float(self.thick_fraction(min_thickness_m)[i])
        if p <= 0.0:
            return 0.0, "ice_free"
        if p >= FULL_COVER:
            return 1.0, "ice_covered"
        return p, "unknown"

    def contract_record(self, i):
        """The thickness contract of one cell (CSV row of the N06 table)."""
        i = int(i)
        return {
            "cell": i,
            "source": self.source,
            "area_m2": float(self.area_m2[i]),
            "f_body": float(self.f[i]),
            "A_body_m2": float(self.body_area_m2[i]),
            "M_dense_kg": float(self.m_dense_kg[i]),
            "M_firn_on_kg": float(self.m_firn_on_kg[i]),
            "M_firn_free_kg": float(self.m_firn_free_kg[i]),
            "M_snow_kg": float(self.snow_kg[i]),
            "rho_firn": float(self.rho_firn[i]),
            "H_dense_on_m": float(self.h_dense_on[i]),
            "H_geom_on_m": float(self.h_geom_on[i]),
            "H_ie_on_m": float(self.h_ie_on[i]),
            "valid_on": bool(self.valid_on[i]),
            "load_kg_m2": float(self.load_kg_m2[i]),
            "load_ie_cell_m": float(self.load_ie_cell_m[i]),
        }

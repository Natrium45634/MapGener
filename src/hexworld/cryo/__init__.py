"""Unified land cryosphere (CRYO-FIX-01, Cryosphere Unification 3.0).

One owner of the physical state of the land cryosphere (seasonal snow is a diagnostic,
firn and dense glacier ice are stocks) for every consumer of a world. The kernel is split in

* :mod:`.geometry` - the hex graph with physical cell areas, centre distances, face lengths
  and the planet seam (D7);
* :mod:`.smb` - one surface mass balance for every support: 3 x 3 elevation / aspect facets
  of a hex, degree days, sublimation, the surface-elevation feedback (D9) and the input
  validation (D8);
* :mod:`.firn` - the firn reservoir (piston age span) and its exact conversion to ice;
* :mod:`.transport` - the conservative finite-volume shallow-ice flow with an edge ledger,
  calving into the sea and into lakes (D2);
* :mod:`.model` - the state, the initialisation modes, the time step, the spin-up with
  convergence windows and the global mass ledger. There is no end-of-run retreat (D1):
  ice disappears only when it is melted, sublimated or calved;
* :mod:`.views` - actual cover, body thickness, forms and the legacy field adapters (D4-D6).
"""

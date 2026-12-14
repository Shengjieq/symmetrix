"""In-process i-PI 3.3.1 force provider for neutral periodic LSC + optional delta."""
from collections import Counter
from time import perf_counter
import numpy as np
from ase.io import read
from ipi.utils.units import unit_to_internal

__DRIVER_NAME__ = "symmetrix_beads"
__DRIVER_CLASS__ = "SymmetrixBeads"
HA = unit_to_internal("energy", "electronvolt", 1.)
ANG = unit_to_internal("length", "angstrom", 1.)


class SymmetrixBeads:
    def __init__(self, baseline, template, delta=None, method="port", skin=0.,
                 mesh_spacing=0.7, mesh_order=8, verbosity=0):
        from symmetrix.batched_lsc import BatchedMACELSC
        from symmetrix.batched_mace import BatchedMACE
        a = read(template)
        if not a.pbc.all() or np.any(a.info.get("external_field", 0.)):
            raise ValueError("Require full periodicity and zero external field")
        self.z = a.numbers.copy()
        self.method = method
        self.sizes = Counter()
        self.durations = []
        if method != "port":
            raise ValueError(method)
        self.delta = BatchedMACE(delta, dtype="float32") if delta else None
        self.base = BatchedMACELSC(baseline, "float32", float(mesh_spacing), int(mesh_order))

    def physical(self, x, h):
        z = [self.z] * len(x)
        y = self.base.compute(x, z, h)
        if self.delta:
            corrections = self.delta.compute(x, z, h)
            for v, correction in zip(y, corrections, strict=True):
                for key in ("energy", "forces", "virial"):
                    v[key] += correction[key]
        return y

    def __call__(self, cell, pos):
        t0 = perf_counter()
        one = np.ndim(cell) == 2
        h = np.asarray(cell, float).reshape(-1, 3, 3).transpose(0, 2, 1) / ANG
        x = np.asarray(pos, float).reshape(len(h), len(self.z), 3) / ANG
        y = self.physical(x, h)
        reply = [(r["energy"] * HA, r["forces"] * (HA/ANG),
                  r["virial"] * HA, "{}") for r in y]
        self.sizes[len(x)] += 1
        self.durations.append(perf_counter() - t0)
        return reply[0] if one else reply


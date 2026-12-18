"""In-process i-PI 3.3.1 force provider for periodic short-range MACE or LSC + optional delta."""

from collections import Counter
from time import perf_counter
import numpy as np
from ase.io import read
from ipi.utils.units import unit_to_internal

__DRIVER_NAME__ = "symmetrix_beads"
__DRIVER_CLASS__ = "SymmetrixBeads"
HA = unit_to_internal("energy", "electronvolt", 1.0)
ANG = unit_to_internal("length", "angstrom", 1.0)


class SymmetrixBeads:
    def __init__(
        self,
        baseline=None,
        template=None,
        delta=None,
        method="port",
        skin=0.0,
        mesh_spacing=0.7,
        mesh_order=8,
        verbosity=0,
        mace=None,
    ):
        from symmetrix.batched_mace import BatchedMACE

        if (mace is None) == (baseline is None):
            raise ValueError("Pass exactly one standalone mace or LSC baseline export")
        if mace is not None and (
            delta is not None
            or method not in ("port", "foundation")
            or float(skin) != 0.0
        ):
            raise ValueError(
                "Standalone MACE requires port or foundation, zero skin and no delta"
            )
        if template is None:
            raise ValueError("A template is required for species and atom order")
        a = read(template)
        if not a.pbc.all() or np.any(a.info.get("external_field", 0.0)):
            raise ValueError("Require full periodicity and zero external field")
        self.z = a.numbers.copy()
        self.method = method
        self.sizes = Counter()
        self.durations = []
        self.skin = float(skin)
        self.fallbacks = 0
        self.ws = None
        if mace is not None:
            # BatchedMACE offsets the atom indices of every periodic graph.
            # The existing host path below then returns one E, F and W per bead.
            self.delta = None
            if method == "foundation":
                from symmetrix._mace_foundation import MACEFoundation

                self.base = MACEFoundation(
                    str(mace), device="cuda", dtype="float32", skin=0.0
                )
            else:
                self.base = BatchedMACE(mace, dtype="float32")
            return

        from symmetrix.batched_lsc import BatchedMACELSC

        if method not in (
            "port",
            "graph",
            "shared",
            "mesh",
            "full",
            "compact",
            "capture",
        ):
            raise ValueError(method)
        self.delta = BatchedMACE(delta, dtype="float32") if delta else None
        self.base = BatchedMACELSC(
            baseline, "float32", float(mesh_spacing), int(mesh_order)
        )

        if method != "port":
            from symmetrix import symmetrix as native

            if not native._kokkos_is_initialized():
                native._init_kokkos()
            self.ws = native.LSCBeadWorkspace()
            if method in ("compact", "capture") and delta:
                self.ws.use_foundation_delta(str(delta), method == "capture")

    def physical(self, x, h):
        if self.method == "foundation":
            # CUDA returns [energy, xx, yy, zz, xy, xz, yz] in eV.
            values, forces = self.base.compute_beads(x, self.z, h)
            virials = values[:, [[1, 4, 5], [4, 2, 6], [5, 6, 3]]]
            return [
                dict(energy=float(values[i, 0]), forces=forces[i], virial=virials[i])
                for i in range(len(x))
            ]
        if self.ws is not None:
            n, b = len(self.z), len(x)
            shared = (
                self.delta
                if self.method in ("shared", "full", "compact", "capture")
                else None
            )
            cut = max(self.base.model.r_cut, shared.model.r_cut if shared else 0)
            h = np.asarray(h)
            if (
                1 < n <= 1024
                and 0 < b <= 256
                and np.all(h[:, ~np.eye(3, dtype=bool)] == 0)
                and np.min(h.diagonal(axis1=1, axis2=2)) > 2 * (cut + self.skin)
            ):
                result = self.ws.compute(
                    self.base.model,
                    shared.model if shared else None,
                    np.ascontiguousarray(x, dtype=np.float64),
                    np.ascontiguousarray(h, dtype=np.float64),
                    np.tile(self.base.types[self.z], b),
                    np.tile(shared.types[self.z], b)
                    if shared
                    else np.empty(0, np.int32),
                    self.skin,
                    shared.r_min if shared else 0.0,
                    self.base.mesh_spacing,
                    self.base.mesh_order,
                    self.method in ("mesh", "full", "compact", "capture"),
                )
                y = [
                    dict(
                        energy=float(result["energies"][i]),
                        forces=result["forces"][n * i : n * (i + 1)],
                        virial=result["virials"][i],
                    )
                    for i in range(b)
                ]
                if self.delta and not shared:
                    self._correct(y, x, h)
                return y
            # Continue using the full periodic neighbor finder for unsupported cells.
            self.fallbacks += 1
        z = [self.z] * len(x)
        y = self.base.compute(x, z, h)
        if self.delta:
            self._correct(y, x, h)
        return y

    def _correct(self, y, x, h):
        corrections = self.delta.compute(x, [self.z] * len(x), h)
        for v, correction in zip(y, corrections, strict=True):
            for key in ("energy", "forces", "virial"):
                v[key] += correction[key]

    def __call__(self, cell, pos):
        t0 = perf_counter()
        one = np.ndim(cell) == 2
        h = np.asarray(cell, float).reshape(-1, 3, 3).transpose(0, 2, 1) / ANG
        x = np.asarray(pos, float).reshape(len(h), len(self.z), 3) / ANG
        y = self.physical(x, h)
        reply = [
            (r["energy"] * HA, r["forces"] * (HA / ANG), r["virial"] * HA, "{}")
            for r in y
        ]
        self.sizes[len(x)] += 1
        self.durations.append(perf_counter() - t0)
        return reply[0] if one else reply

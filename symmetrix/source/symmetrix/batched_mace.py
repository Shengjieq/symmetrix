"""Disconnected-graph batches for the existing generic native MACE backend.

Unlike the optimized foundation evaluator, this backend accepts the validated
64-channel scalar correction. No architecture guard or model weight is changed.
"""

import json
from pathlib import Path
import numpy as np
from . import symmetrix as native
from ._mace_foundation import neighbor_list


class BatchedMACE:
    def __init__(self, model_file, device="cuda", dtype=None):
        dtype = dtype or ("float32" if device == "cuda" else "float64")
        if device == "cuda":
            if dtype != "float32":
                raise ValueError("GPU delta requires plain float32")
            if not native._kokkos_is_initialized():
                native._init_kokkos()
            self.model = native.MACEKokkosFloat(str(model_file), scalar_residual=True)
        elif device == "cpu":
            if dtype != "float64":
                raise ValueError("CPU delta uses float64")
            self.model = native.MACE(str(model_file))
        else:
            raise ValueError("device must be cuda or cpu")
        self.r_min = float(
            json.loads(Path(model_file).read_text())["radial_spline_r_min"]
        )
        self.types = np.full(119, -1, dtype=np.int32)
        self.types[self.model.atomic_numbers] = np.arange(
            len(self.model.atomic_numbers)
        )

    def compute(self, positions, numbers, cells):
        B = len(positions)
        if B == 0 or len(numbers) != B or len(cells) != B:
            raise ValueError("Inconsistent nonempty batch required")
        no, eo = [0], [0]
        types, senders, receivers, vectors = [], [], [], []
        for x, z, cell in zip(positions, numbers, cells):
            x = np.ascontiguousarray(x, dtype=np.float64)
            z = np.asarray(z)
            cell = np.ascontiguousarray(cell, dtype=np.float64)
            if (
                z.dtype.kind not in "iu"
                or z.ndim != 1
                or x.shape != (len(z), 3)
                or cell.shape != (3, 3)
                or len(z) == 0
            ):
                raise ValueError(
                    "Expected positions[N,3], integral numbers[N], cell[3,3]"
                )
            if np.any(z < 1) or np.any(z > 118) or np.any(self.types[z] < 0):
                raise ValueError("Unsupported species")
            if (
                not np.isfinite(x).all()
                or not np.isfinite(cell).all()
                or abs(np.linalg.det(cell)) < 1e-12
            ):
                raise ValueError(
                    "Finite coordinates and nonsingular periodic cells required"
                )
            i, j, shift = neighbor_list(
                x, cell, np.ones(3, dtype=bool), self.model.r_cut
            )
            v = x[j] - x[i] + shift @ cell
            if np.any(np.linalg.norm(v, axis=1) < self.r_min):
                raise ValueError("Delta pair distance below exported spline r_min")
            senders.append(i + no[-1])
            receivers.append(j + no[-1])
            vectors.append(v)
            types.append(self.types[z])
            no.append(no[-1] + len(z))
            eo.append(eo[-1] + len(i))
        t = np.ascontiguousarray(np.concatenate(types), dtype=np.int32)
        i = np.ascontiguousarray(np.concatenate(senders), dtype=np.int32)
        j = np.ascontiguousarray(np.concatenate(receivers), dtype=np.int32)
        v = np.ascontiguousarray(np.concatenate(vectors), dtype=np.float64)
        r = np.ascontiguousarray(np.linalg.norm(v, axis=1))
        counts = np.asarray(np.bincount(i, minlength=len(t)), dtype=np.int32)
        # Exactly one native neural evaluation for the entire disconnected graph.
        self.model.compute_node_energies_forces(
            len(t), t, counts, j, np.ascontiguousarray(t[j]), v.reshape(-1), r
        )
        e = np.asarray(self.model.node_energies, dtype=np.float64)[: len(t)]
        pf = np.asarray(self.model.node_forces, dtype=np.float64).reshape(-1, 3)[
            : len(i)
        ]
        f = np.column_stack(
            [
                np.bincount(j, weights=pf[:, d], minlength=len(t))
                - np.bincount(i, weights=pf[:, d], minlength=len(t))
                for d in range(3)
            ]
        )
        result = []
        for b in range(B):
            virial = pf[eo[b] : eo[b + 1]].T @ v[eo[b] : eo[b + 1]]
            result.append(
                dict(
                    energy=float(e[no[b] : no[b + 1]].sum()),
                    forces=f[no[b] : no[b + 1]].copy(),
                    virial=0.5 * (virial + virial.T),
                )
            )
        return result

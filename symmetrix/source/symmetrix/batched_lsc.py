"""True disconnected-graph CUDA LSC batches, with independent periodic cells."""

import time
from collections import deque
import numpy as np
from ._mace_foundation import neighbor_list
from .symmetrix import MACELSCCuda


class BatchedMACELSC:
    def __init__(self, model_file, dtype="float32", mesh_spacing=0.7, mesh_order=8):
        if dtype != "float32":
            raise ValueError(
                "This validated batch interface requires plain float32 neural arithmetic"
            )
        self.model = MACELSCCuda(str(model_file), dtype)
        self.model.use_batched_reverse = True
        self.model.use_batched_source_reverse = True
        self.model.use_batched_source_forward = True
        self.model.use_compact_first_layer = True
        self.mesh_spacing = float(mesh_spacing)
        self.mesh_order = int(mesh_order)
        self.types = np.full(119, -1, dtype=np.int32)
        self.types[self.model.atomic_numbers] = np.arange(
            len(self.model.atomic_numbers)
        )
        self.timings = deque(maxlen=4096)

    def compute(self, positions, numbers, cells):
        """Return one {energy[eV], forces[eV/A], virial[eV,3,3]} per cell.

        Only fully 3D-periodic systems with zero external field are supported.
        Variable atom counts are allowed; species/model weights are shared.
        """
        B = len(positions)
        if B == 0 or len(numbers) != B or len(cells) != B:
            raise ValueError(
                "Expected equally sized, nonempty lists of positions, numbers and cells"
            )
        start = time.perf_counter()
        xs, ts, es, vs, boxes = [], [], [], [], []
        no, eo = [0], [0]
        for x, z, cell in zip(positions, numbers, cells):
            x = np.ascontiguousarray(x, dtype=np.float64)
            z = np.asarray(z)
            cell = np.ascontiguousarray(cell, dtype=np.float64)
            if (
                z.ndim != 1
                or x.shape != (len(z), 3)
                or len(z) == 0
                or cell.shape != (3, 3)
            ):
                raise ValueError("Expected positions[N,3], numbers[N], cell[3,3]")
            if (
                z.dtype.kind not in "iu"
                or np.any(z < 1)
                or np.any(z > 118)
                or np.any(self.types[z] < 0)
            ):
                raise ValueError(
                    "Atomic numbers must be integral species supported by the model"
                )
            if (
                not np.isfinite(x).all()
                or not np.isfinite(cell).all()
                or abs(np.linalg.det(cell)) < 1e-12
            ):
                raise ValueError(
                    "Finite coordinates and nonsingular periodic cells required"
                )
            i, j, shifts = neighbor_list(
                x, cell, np.ones(3, dtype=bool), self.model.r_cut
            )
            es.append(np.asarray([i + no[-1], j + no[-1]], dtype=np.int32))
            vs.append(x[j] - x[i] + shifts @ cell)
            xs.append(x)
            ts.append(self.types[z])
            boxes.append(cell)
            no.append(no[-1] + len(z))
            eo.append(eo[-1] + len(i))
        graph_done = time.perf_counter()
        result = self.model.compute_batched_mesh(
            np.ascontiguousarray(np.concatenate(ts)),
            np.ascontiguousarray(np.concatenate(es, axis=1)),
            np.ascontiguousarray(np.concatenate(vs)),
            np.ascontiguousarray(np.concatenate(xs)),
            np.asarray(no, dtype=np.int32),
            np.asarray(eo, dtype=np.int32),
            np.asarray(boxes),
            self.mesh_spacing,
            self.mesh_order,
        )
        stop = time.perf_counter()
        self.timings.append(
            {
                "batch_size": B,
                "graph_s": graph_done - start,
                "native_and_transfer_s": stop - graph_done,
                "total_s": stop - start,
            }
        )
        return [
            dict(
                energy=float(result["energies"][b]),
                forces=result["forces"][no[b] : no[b + 1]].copy(),
                virial=result["virials"][b].copy(),
            )
            for b in range(B)
        ]

"""Opt-in CUDA comparisons for standalone short-range MACE in i-PI."""

import os
from pathlib import Path

import numpy as np
import pytest
from ase.io import read

from driver import ANG, HA, SymmetrixBeads
from test_beads import check, report, single


@pytest.fixture(scope="module")
def provider():
    if not {"GEN5", "SHORT_MODEL"} <= os.environ.keys():
        pytest.skip(
            "Set GEN5 to the water fixture tree and SHORT_MODEL to the MACE export"
        )
    template = Path(os.environ["GEN5"]) / "validation/associated.xyz"
    p = SymmetrixBeads(
        mace=os.environ["SHORT_MODEL"],
        template=template,
        method=os.getenv("SHORT_METHOD", "port"),
    )
    assert p.ws is None and p.delta is None
    return p


def test_exclusive():
    for params in [
        dict(baseline="ls.json"),
        dict(delta="delta.json"),
        dict(method="compact"),
        dict(skin=0.2),
    ]:
        with pytest.raises(ValueError, match="Standalone|exactly one"):
            SymmetrixBeads(mace="short.json", template="unused.xyz", **params)


def test_pytorch(provider):
    if "SHORT_REF" not in os.environ:
        pytest.skip("Set SHORT_REF to independent PyTorch reference predictions")
    refs = []
    for label in ("associated", "dissociated", "cell_scaled", "stretched"):
        with np.load(Path(os.environ["SHORT_REF"]) / (label + ".npz")) as f:
            refs.append(dict(f))
        np.testing.assert_array_equal(refs[-1]["z"], provider.z)
    x = np.stack([r["x"] for r in refs])
    h = np.stack([r["cell"] for r in refs])
    batch = provider.physical(x, h)
    report(
        "stock-fp64",
        [check(v, ref, ref["cell"]) for v, ref in zip(batch, refs, strict=True)],
    )


def test_separate_graphs(provider):
    atoms = read(Path(os.environ["GEN5"]) / "validation/associated.xyz")
    x = atoms.positions + np.random.default_rng(27).normal(
        0.0, 0.012, (32, len(atoms), 3)
    )
    cells = np.tile(atoms.cell.array, (32, 1, 1))
    if provider.method == "port":
        cells[1, 1, 0] += 0.23
    else:
        cells[1, 1, 1] += 0.23
    refs = [single(provider, a, c) for a, c in zip(x, cells)]
    # Both the cell transpose and the force/virial units cross the i-PI boundary.
    x[3, 5] += cells[3, 0]
    out = provider(cells[::-1].transpose(0, 2, 1) * ANG, x[::-1] * ANG)
    got = [
        dict(energy=e / HA, forces=f * ANG / HA, virial=w / HA)
        for e, f, w, _ in out[::-1]
    ]
    report(
        "scalar-32", [check(v, r, h) for v, r, h in zip(got, refs, cells, strict=True)]
    )
    x[7, 0, 0] += 0.03
    changed = provider.physical(x[:8], cells[:8])
    for i in range(7):
        check(changed[i], refs[i], cells[i])
    check(changed[7], single(provider, x[7], cells[7]), cells[7])
    assert np.max(abs(changed[7]["forces"] - refs[7]["forces"])) > 1e-4


def test_evolved_short(provider):
    snapshots = sorted(Path.cwd().glob("*/evolved.npz"))
    if not snapshots:
        pytest.skip("Run from the folder containing the short-range i-PI cases")
    for file in snapshots:
        with np.load(file) as final:
            report(
                file.parent.name,
                [
                    check(
                        {key: final[key][i] for key in ("energy", "forces", "virial")},
                        single(provider, pos, final["cell"]),
                        final["cell"],
                        partial=True,
                    )
                    for i, pos in enumerate(final["x"])
                ],
            )


def test_foundation_single(provider):
    if provider.method != "foundation":
        pytest.skip("The direct CUDA extension is tested in foundation mode")
    atoms = read(Path(os.environ["GEN5"]) / "validation/associated.xyz")
    x, h, z = atoms.positions, atoms.cell.array, atoms.numbers
    baseline = single(provider, x, h)
    # The scalar ASE implementation builds a separate periodic neighbor list.
    e, f, w, _ = provider.base.compute(x, z, h, atoms.pbc)
    v = w[[[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
    check(dict(energy=e, forces=f, virial=v), baseline, h)
    check(single(provider, x, h), baseline, h)
    invalid = h.copy()
    invalid[2, 1] += 0.1
    for bad in (invalid, h / 2):
        with pytest.raises(ValueError, match="orthorhombic"):
            single(provider, x, bad)
    with pytest.raises(ValueError):
        provider.base.compute_beads(x[None], z[:-1], h[None])
    with pytest.raises(ValueError):
        provider.base.compute_beads(x[None] * np.nan, z, h[None])

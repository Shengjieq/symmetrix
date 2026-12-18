"""Numerical tests against exported Gen-5 reference files and scalar i-PI calls."""

import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np
from ase.io import read
from ase.stress import voigt_6_to_full_3x3_stress
import pytest
from driver import ANG, HA, SymmetrixBeads

pytestmark = pytest.mark.skipif(
    "GEN5" not in os.environ, reason="Set GEN5 to benchmark root"
)
root = Path(os.environ.get("GEN5", "."))
v = root / "validation"


def make(method="port", delta=True):
    return SymmetrixBeads(
        root / "models/baseline.json",
        v / "associated.xyz",
        delta=root / "models/delta.json" if delta else None,
        method=method,
        skin=float(os.getenv("SKIN", "0")),
    )


def check(r, ref, h, partial=False):
    vol = abs(np.linalg.det(h))
    n = len(r["forces"])
    de = abs(r["energy"] - ref["energy"]) / n
    assert de < 1.0e-6, de
    np.testing.assert_allclose(
        r["forces"], ref["forces"], atol=8e-5, rtol=1e-4, equal_nan=False
    )
    a, b = -r["virial"] / vol, -ref["virial"] / vol
    if partial:  # i-PI drops the strictly lower triangular virial.
        a, b = np.triu(a), np.triu(b)
    np.testing.assert_allclose(a, b, atol=5e-7, rtol=1e-4, equal_nan=False)
    return np.array(
        [de, np.max(np.abs(r["forces"] - ref["forces"])), np.max(np.abs(a - b))]
    )


def report(name, errors):
    print("MAX", name, *np.max(errors, axis=0))


@pytest.fixture(scope="module")
def provider():
    return make(os.getenv("METHOD", "port"))


@pytest.fixture(scope="module")
def scalar():
    return make()


def reference(label):
    parts = []
    for k in ("baseline", "delta"):
        with np.load(v / f"{label}_{k}.npz") as ref:
            parts.append({key: ref[key] for key in ref.files})
    y = {key: parts[0][key] + parts[1][key] for key in parts[0]}
    a = read(v / f"{label}.xyz")
    y["virial"] = -a.get_volume() * voigt_6_to_full_3x3_stress(y["stress"])
    return a, y


def test_original(provider):
    states = list(
        map(reference, ("associated", "dissociated", "cell_scaled", "stretched"))
    )
    x, h = (
        np.stack([a.positions for a, _ in states]),
        np.stack([a.cell.array for a, _ in states]),
    )
    observed = provider.physical(x, h)
    report(
        "native-FP64",
        [
            check(r, ref, a.cell.array)
            for r, (a, ref) in zip(observed, states, strict=True)
        ],
    )


def single(d, x, h):
    energy, forces, virial, _ = d(h.T * ANG, x * ANG)
    return dict(energy=energy / HA, forces=forces * ANG / HA, virial=virial / HA)


def test_independent(provider, scalar):
    rng = np.random.default_rng(32)
    a = read(v / "associated.xyz")
    h = np.tile(a.cell.array, (32, 1, 1))
    x = a.positions + rng.normal(0, 0.012, (32, 384, 3))
    refs = [single(s, r, h[0]) for s, r in [(scalar, xx) for xx in x]]
    err = []
    for size in (1, 3, 8, 16, 32, 32):
        idx = rng.permutation(32)[:size]
        r = provider(h[idx].transpose(0, 2, 1) * ANG, x[idx] * ANG)
        for j, (e, f, w, _) in zip(idx, r, strict=True):
            err.append(
                check(
                    dict(energy=e / HA, forces=f * ANG / HA, virial=w / HA),
                    refs[j],
                    h[j],
                )
            )
    report("i-PI-scalar", err)


def test_wrap_and_cell(provider, scalar):
    a = read(v / "dissociated.xyz")
    h = np.tile(a.cell.array, (3, 1, 1))
    x = np.tile(a.positions, (3, 1, 1))
    err = []
    for scale in (1.0, 0.999, 0.98, 1.02):
        y = x * scale
        y[0, 1] += h[0, 0] * scale
        y[2, 3, 0] += 0.025
        rs = provider.physical(y, h * scale)
        for i, r in enumerate(rs):
            err.append(check(r, single(scalar, y[i], h[i] * scale), h[i] * scale))
    report("wrap-cell", err)


def test_evolved(scalar):
    snapshots = sorted(Path.cwd().glob("*/evolved.npz"))
    if not snapshots:
        pytest.skip("No i-PI trajectories in this run directory")
    for snap in snapshots:
        a = np.load(snap)
        assert len(a["x"]) == 32
        report(
            snap.parent.name,
            [
                check(
                    {k: a[k][j] for k in ["energy", "forces", "virial"]},
                    single(scalar, x, a["cell"]),
                    a["cell"],
                    True,
                )
                for j, x in enumerate(a["x"])
            ],
        )


def test_wall(provider):
    a = read(v / "associated.xyz")
    h = np.tile(a.cell.array, (32, 1, 1))
    rng = np.random.default_rng(32)
    x = a.positions + rng.normal(0, 0.012, (32, 384, 3))
    times = []
    for i in range(10):
        x += rng.normal(0, 0.001, x.shape)
        t = perf_counter()
        provider.physical(x, h)
        times.append((perf_counter() - t) * 1e3)
    print("force_ms", np.median(times[3:]))
    Path("force.json").write_text(json.dumps(times))


def test_lists(provider, scalar):
    if provider.ws is None:
        return
    a = read(v / "associated.xyz")
    x = np.tile(a.positions, (2, 1, 1))
    h = np.tile(a.cell.array, (2, 1, 1))
    provider.physical(x, h)
    n = provider.ws.rebuild_count
    x[0, 4] += h[0, 1]
    provider.physical(x, h)
    assert provider.ws.rebuild_count == n + int(provider.skin == 0.0)
    if 0.0 < provider.skin <= 0.6:
        # Translate one entire bead. A large nonaffine shift must rebuild.
        x[1, :, 2] += 0.35
        provider.physical(x, h)
        assert provider.ws.rebuild_count == n + 1
    assert provider.fallbacks == 0
    h[:, 1, 0] = 0.21
    out = provider.physical(x, h)
    assert provider.fallbacks == 1
    check(out[0], single(scalar, x[0], h[0]), h[0])


def test_charge_conservation(provider, scalar):
    # Compare every atom, and the physical polarization from the conservative
    # transfers. A raw sum of wrapped position * partial charge can jump by a cell.
    a = read(v / "associated.xyz")
    x = a.positions + np.random.default_rng(83).normal(0, 0.014, (4, 384, 3))
    h = np.tile(a.cell.array, (4, 1, 1))

    def sources(p):
        r = p.base.model.download_charges(False)
        return tuple(
            np.array(r[k], copy=True)
            for k in ("partial_charges", "partial_dipoles", "dipole")
        )

    q, mu, polar = [], [], []
    for i in range(4):
        single(scalar, x[i], h[i])
        c, d, w = sources(scalar)
        q.append(c)
        mu.append(d)
        polar.append(w)
    provider.physical(x, h)
    c, d, w = sources(provider)
    c = c.reshape(4, -1)
    np.testing.assert_allclose(c, q, atol=2e-6, rtol=1e-5, equal_nan=False)
    np.testing.assert_allclose(c.sum(1), 0.0, atol=2e-6, rtol=0)
    np.testing.assert_allclose(
        d.reshape(4, -1, 3), mu, atol=3e-5, rtol=0, equal_nan=False
    )
    np.testing.assert_allclose(
        w, np.sum(polar, axis=0), atol=3e-5, rtol=0, equal_nan=False
    )
    print(
        "CHARGE",
        np.max(abs(c - q)),
        np.max(abs(c.sum(1))),
        np.max(abs(w - np.sum(polar, axis=0))),
    )

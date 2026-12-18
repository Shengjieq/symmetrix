"""Default-configured LSC checkpoints: exact promotion and native CPU evaluation.

mace-scf / mace-tools train LSC models by default with scalar hidden features
(128x0e), charge-only densities (atomic_multipoles_max_l=0), the NoField
transfer block, polarizability readouts and a non-linear final readout.
These tests build such a model with random weights (no checkpoint needed),
check that ``promote_lsc_variant`` reproduces it exactly, and that the native
CPU evaluator, including the non-linear readout, matches the PyTorch model.
"""

import json

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import molecule

# mace before e3nn: importing mace lets older e3nn releases load their constants with torch>=2.6
from mace.modules.blocks import RealAgnosticResidualInteractionBlock
from e3nn import o3

from symmetrix.extract_mace_lsc import extract_mace_data_lsc
from symmetrix.lsc_promote import needs_promotion, promote_lsc_variant

pytest.importorskip("graph_longrange")

try:  # mace-scf (LocalSplitCharges) or its predecessor mace-tools (LocalSymmetricCharges)
    from mace_scf.calculators.localsources import MACELocalSplitCharges as _Calculator
    from mace_scf.electrostatics import LocalSplitCharges as _Model

    _CALC_KWARGS = {"pbc_handling": "mixed_periodic", "use_compile": False}
except ImportError:
    try:
        from macetools.calculators.localsources import (
            MACELocalSymmetricCharges as _Calculator,
        )
        from macetools.electrostatics.localsources import (
            LocalSymmetricCharges as _Model,
        )

        _CALC_KWARGS = {}
    except ImportError:
        pytest.skip("requires mace-scf or mace-tools", allow_module_level=True)


def default_model(seed=7, **overrides):
    """An H/O LSC model with the mace-scf/mace-tools default options."""
    torch.manual_seed(seed)
    options = dict(
        r_max=5.0,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=3,
        interaction_cls=RealAgnosticResidualInteractionBlock,
        interaction_cls_first=RealAgnosticResidualInteractionBlock,
        num_interactions=2,
        num_elements=2,
        hidden_irreps=o3.Irreps("128x0e"),
        MLP_irreps=o3.Irreps("16x0e"),
        atomic_energies=np.array([-13.6, -2041.8]),
        avg_num_neighbors=12.0,
        atomic_numbers=[1, 8],
        correlation=3,
        formal_charges_from_data=False,
        gate=torch.nn.functional.silu,
        radial_MLP=[64, 64, 64],
        atomic_formal_charges=np.array([1.0, -2.0]),
        atomic_multipoles_max_l=0,
        atomic_multipoles_smearing_width=1.5,
        include_electrostatic_self_interaction=True,
        static_bond_transfer_block="NoFieldSymmetricPredictionSourceBlock",
        oxidation_state_mixer="SumOxidationStateMixer",
        compute_polarizability=True,
        use_linear_final_readout=False,
    )
    options.update(overrides)
    model = _Model(**options)
    with torch.no_grad():  # move away from the initialisation so every block matters
        for parameter in model.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    return model.double().eval()


def water(periodic, seed=3):
    """Six water molecules, in a 7 Å periodic cell or as an open cluster."""
    rng = np.random.default_rng(seed)
    atoms = Atoms()
    grid = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)][:6]
    for corner in grid:
        w = molecule("H2O")
        w.rotate(rng.uniform(0, 360), rng.normal(size=3))
        w.translate(np.array(corner) * 3.2 + 1.6 + rng.normal(scale=0.1, size=3))
        atoms += w
    if periodic:
        atoms.cell = np.eye(3) * 7.0
        atoms.pbc = True
    return atoms


def native(model, tmp_path, name):
    path = tmp_path / f"{name}.model"
    torch.save(model, path)
    return _Calculator(
        model_path=str(path), device="cpu", default_dtype="float64", **_CALC_KWARGS
    )


def evaluate(atoms, calculator, periodic):
    a = atoms.copy()
    a.calc = calculator
    out = {"energy": a.get_potential_energy(), "forces": a.get_forces()}
    if periodic:
        out["stress"] = a.get_stress()
    out["charges"] = np.asarray(calculator.results["partial_charges"], dtype=float)
    return out


@pytest.fixture(scope="module")
def original():
    return default_model()


def test_default_model_needs_promotion(original):
    assert needs_promotion(original)
    assert not needs_promotion(promote_lsc_variant(original))


@pytest.mark.parametrize("periodic", [True, False], ids=["periodic", "cluster"])
def test_promotion_is_exact(original, tmp_path, periodic):
    atoms = water(periodic)
    reference = evaluate(atoms, native(original, tmp_path, "original"), periodic)
    promoted = evaluate(
        atoms, native(promote_lsc_variant(original), tmp_path, "promoted"), periodic
    )
    for key, value in reference.items():
        np.testing.assert_allclose(
            promoted[key], value, rtol=0, atol=1e-10, err_msg=key
        )


@pytest.mark.parametrize("periodic", [True, False], ids=["periodic", "cluster"])
def test_native_cpu_matches_default_model(original, tmp_path, periodic):
    from symmetrix.experimental import MACELSC

    atoms = water(periodic)
    reference = evaluate(atoms, native(original, tmp_path, "original"), periodic)
    document = extract_mace_data_lsc(
        original, [1, 8], num_spline_points=4096, r_min=0.5
    )
    assert document["promoted_from_default_lsc"] is True
    assert document["readout_mlp_1"]["activation"] == "silu"
    path = tmp_path / "default.json"
    path.write_text(json.dumps(document, allow_nan=False))
    calc = MACELSC(
        str(path),
        device="cpu",
        dtype="float64",
        electrostatics="auto",
        mesh_spacing=0.4,
        mesh_order=8,
    )
    a = atoms.copy()
    a.calc = calc
    energy, forces = a.get_potential_energy(), a.get_forces()
    charges = np.asarray(calc.get_property("charges", a))
    # Cubic splines of the radial networks are the only approximation.
    assert abs(energy - reference["energy"]) / len(a) < 1e-8
    np.testing.assert_allclose(forces, reference["forces"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(charges, reference["charges"], rtol=0, atol=1e-10)
    if periodic:
        # Diagonal only: the mace-tools virial drops the cell-derivative term of the
        # shear components (element-wise instead of matrix product in
        # compute_forces_virials_cellstress), so its shear stress is not a reference.
        np.testing.assert_allclose(
            a.get_stress()[:3], reference["stress"][:3], rtol=0, atol=1e-8
        )


def upstream_model(seed=11):
    """The architecture the LSC exporter supported before this change."""
    return default_model(
        seed,
        hidden_irreps=o3.Irreps("128x0e+128x1o"),
        atomic_multipoles_max_l=1,
        static_bond_transfer_block="OxidationDependentSymmetricPredictionSourceBlock",
        compute_polarizability=False,
        use_linear_final_readout=True,
    )


def test_upstream_configuration_is_not_promoted(tmp_path):
    """Models that already have the exported architecture convert unchanged."""
    from symmetrix.experimental import MACELSC

    model = upstream_model()
    assert not needs_promotion(model)
    document = extract_mace_data_lsc(model, [1, 8], num_spline_points=4096, r_min=0.5)
    assert document["promoted_from_default_lsc"] is False
    assert "readout_mlp_1" not in document
    atoms = water(True)
    reference = evaluate(atoms, native(model, tmp_path, "upstream"), True)
    path = tmp_path / "upstream.json"
    path.write_text(json.dumps(document, allow_nan=False))
    calc = MACELSC(
        str(path),
        device="cpu",
        dtype="float64",
        electrostatics="auto",
        mesh_spacing=0.4,
        mesh_order=8,
    )
    a = atoms.copy()
    a.calc = calc
    assert abs(a.get_potential_energy() - reference["energy"]) / len(a) < 1e-8
    np.testing.assert_allclose(a.get_forces(), reference["forces"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(calc.get_property("charges", a)),
        reference["charges"],
        rtol=0,
        atol=1e-10,
    )

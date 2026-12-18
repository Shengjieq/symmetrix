"""CPU checks for the bounded i-PI runner. No dynamics or package writes."""

import ast
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from ase import Atoms
from ase.io import write
import run


@pytest.fixture
def prepare(tmp_path, monkeypatch):
    if "INPUTS" not in os.environ:
        pytest.skip("Set INPUTS to the water i-PI templates")
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "standalone.json"
    path.touch()

    def prepare_input(*args):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run.py",
                "--prepare",
                "--inputs",
                os.environ["INPUTS"],
                "--state",
                "associated",
                "--mode",
                "nvt",
                *args,
            ],
        )
        run.main()
        return ET.parse("input.xml").getroot()

    return path, prepare_input


@pytest.mark.parametrize("beads,batch", [(1, 1), (8, 8), (32, 1), (32, 32), (64, 64)])
def test_xml(prepare, beads, batch):
    path, make = prepare
    root = make(
        "--mace",
        str(path),
        "--beads",
        str(beads),
        "--batch",
        str(batch),
        "--method",
        "foundation",
    )
    assert root.find("system/initialize").get("nbeads") == str(beads)
    assert root.find("system/forces/force").get("nbeads") == str(beads)
    assert root.findtext("ffdirect/batch_size") == str(batch)
    params = root.findtext("ffdirect/parameters")
    assert (
        f"mace: {path}" in params
        and "baseline:" not in params
        and "delta:" not in params
    )
    assert root.find("system/ensemble/bias") is None and root.find("ffplumed") is None
    assert root.find("ffsocket") is None


def test_structure(prepare):
    path, make = prepare
    atoms = Atoms("HHO", cell=[15, 15, 15], pbc=True)
    write("other.xyz", atoms, format="extxyz")
    root = make("--mace", str(path), "--structure", "other.xyz")
    np.testing.assert_allclose(
        ast.literal_eval(root.findtext("system/initialize/masses")), atoms.get_masses()
    )
    assert "method: foundation" in root.findtext("ffdirect/parameters")
    assert "other.xyz" in root.findtext("ffdirect/parameters")
    assert root.findtext("system/initialize/file").endswith("other.xyz")


@pytest.mark.parametrize(
    "opts",
    [
        ("--lsc-only",),
        ("--models", "."),
        ("--method", "compact"),
        ("--engine", "cuda"),
        ("--beads", "4", "--batch", "8"),
    ],
)
def test_invalid(prepare, opts):
    path, make = prepare
    with pytest.raises(SystemExit) as exc:
        make("--mace", str(path), *opts)
    assert exc.value.code == 2
    assert not Path("input.xml").exists()


def test_existing_lsc(prepare):
    _, make = prepare
    root = make("--models", "models", "--method", "compact")
    params = root.findtext("ffdirect/parameters")
    assert (
        "mace:" not in params and "baseline.json" in params and "delta.json" in params
    )
    assert root.findtext("ffdirect/batch_size") == "32"

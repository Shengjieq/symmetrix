import os
from importlib.util import find_spec

import pytest

from .reference import REPO, model_path


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "lsc_organic: opt-in frozen benzene/EMC native-reference pilot"
    )
    config.addinivalue_line(
        "markers", "lsc_lammps: requires the LSC LAMMPS development build"
    )
    config.addinivalue_line(
        "markers", "lsc_cuda: requires the CUDA build and an allocated GPU"
    )
    config.addinivalue_line(
        "markers", "lsc_reference: requires the frozen stage-2 LSC reference checkpoint"
    )


def pytest_runtest_setup(item):
    # A clean checkout contains snapshots, but no model or generated export.
    # An explicit regression request must fail loudly if its inputs are missing.
    if item.get_closest_marker("lsc_reference") is None:
        return
    if "LSC_REFERENCE_MODEL" in os.environ or any(
        os.environ.get(flag) == "1"
        for flag in (
            "LSC_REQUIRE_CUDA",
            "LSC_REQUIRE_LAMMPS",
            "LSC_REQUIRE_CPU_MESH",
            "LSC_RUN_NVE",
        )
    ):
        return
    export = REPO / ".lsc-reference-logs" / "water-stage2-energy.json"
    if not model_path().is_file() and not export.is_file():
        pytest.skip(
            "external stage-2 data unavailable; see symmetrix/test/lsc/README.md"
        )


@pytest.fixture(scope="module", autouse=True)
def reference_precision():
    if find_spec("torch") is None:
        yield
        return

    import torch

    previous_dtype = torch.get_default_dtype()
    previous_threads = torch.get_num_threads()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    yield
    torch.set_default_dtype(previous_dtype)
    torch.set_num_threads(previous_threads)


@pytest.fixture(scope="module")
def lsc_checkpoint():
    from .reference import MODEL_SHA256, sha256

    path = model_path()
    assert path.is_file(), f"Missing frozen LSC checkpoint: {path}"
    assert sha256(path) == MODEL_SHA256, "The frozen checkpoint has changed"
    return path


@pytest.fixture(scope="module")
def lsc_model(lsc_checkpoint):
    from .reference import make_calculator

    # This is the original ASE calculator; no geometry evaluation is needed.
    return make_calculator(lsc_checkpoint, "realspace").model

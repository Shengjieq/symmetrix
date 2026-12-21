# MACE-POLAR-1 with Symmetrix and ASE

Use this [public source revision](https://github.com/niamhon/symmetrix/tree/6b0f8e0481bdc18406f356363ad9c9f1377d4f92). The experimental ASE calculator uses native CUDA and direct reciprocal-space electrostatics. It requires a cell periodic in all three directions. No LAMMPS installation is required.

## Build on an H100

Start in an isolated Python 3.12 environment with CUDA Toolkit 12.8, GCC/G++ 13 and a working installation of MACE that can load your MACE-POLAR-1 checkpoint. The reference used mace-torch 0.3.17. Check that `nvcc` is on your path. The settings below target SM90 and build the standalone CUDA module with Kokkos disabled.

```bash
git clone --branch symmetrix/lsc-clean --recurse-submodules https://github.com/niamhon/symmetrix.git
cd symmetrix
git switch --detach 6b0f8e0481bdc18406f356363ad9c9f1377d4f92
git submodule update --init --recursive
export CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=90 -DSYMMETRIX_KOKKOS=OFF -DKokkos_ENABLE_CUDA=OFF -DSYMMETRIX_NATIVE_ARCH=OFF"
CMAKE_BUILD_PARALLEL_LEVEL=4 python -m pip install ./symmetrix
python -c 'from symmetrix._mace_polar import MACEPolarCuda'
```

## Convert a trusted model once

Use your own MACE-POLAR-1-M checkpoint. For water, extract H and O. Include all elements needed for other systems. If you already have the corresponding exported JSON, skip conversion.

```bash
symmetrix_extract_mace --model MACE-POLAR-1-M.model \
  --chemical-symbols H O --num-spline-points 4096 --r-min 0.5 \
  --output polar-H-O.json
```

## Run an ASE calculation

Use a periodic extended XYZ with a valid cell. This example assumes neutral, singlet water.

```python
from ase.io import read
from symmetrix.experimental import MACEPolar

atoms = read("water.xyz")
assert atoms.pbc.all() and atoms.get_volume() > 0
atoms.info.update(charge=0, spin=1)
atoms.calc = MACEPolar("polar-H-O.json", device="cuda", dtype="float32")
print(atoms.get_potential_energy())  # eV
print(atoms.get_forces())           # eV/Å
print(atoms.get_stress())           # eV/Å³
```

Check a representative snapshot against your native calculator before running MD. The [Polar reference tests](https://github.com/niamhon/symmetrix/blob/6b0f8e0481bdc18406f356363ad9c9f1377d4f92/symmetrix/test/test_mace_polar.py) use the original checkpoint via `SYMMETRIX_POLAR_MODEL`. GPU tests also require CUDA-enabled PyTorch.

## Reference speed

On one H100 PCIe 80 GB, classical NPT water at 300 K, 1 bar and 0.5 fs with 1,536 atoms ran at 34.92 ms/step (1.237 ns/day) with FP32 Symmetrix ASE and 521.86 ms/step (0.0828 ns/day) with uncompiled FP64 PyTorch ASE. This 14.9× end-to-end difference includes the precision change. The benchmark used release `81de681`. The Polar ASE wrapper and CUDA evaluator are unchanged at the source revision above. This is a single-configuration ASE calculator without batched Polar PIMD support.

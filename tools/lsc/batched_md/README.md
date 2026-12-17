# Batched, unbiased i-PI dynamics with LSC and short-range MACE

For regular MACE, see [Standalone short-range MACE](#standalone-short-range-mace).

The original setup is a one-GPU example for Gen-5 water using the custom FFDirect interface in i-PI 3.3.1. i-PI evolves the ring polymer. One Symmetrix call returns the physical energies, forces and potential virials for up to 32 independent bead geometries. There are 384 atoms per bead and 12,288 atom instances per full call. Do not concatenate these into one periodic box. The neural graph is disconnected and each bead has its own electrostatic field. i-PI alone applies the springs and thermostat.

## Implementation sequence

1. Start with clean LSC at 81de681. Bring over the native and Python batching changes from a61f553 and bd71275. The source tree and native libraries used to run ongoing simulations stay separate.
2. Use i-PI's direct, in-process Python driver. Retain the physical masses, 0.25 fs step, temperature and original initial structures. Remove PLUMED, the socket driver and the restraint. The two endpoint names indicate initial geometry only. Neither protonation state is held in place.
3. Run the scalar and batched force calls against the same references. The original generic Kokkos evaluator rejected the Gen-5 correction because its first interaction has a residual connection. The exported H1 and H2 constants depend on the species. Include both in the forward pass so that nonlinear downstream force derivatives see the correct states. Their direct coordinate derivatives are zero. The generic reader still rejects unsupported residual architectures.
4. For small orthorhombic cells build the minimum-image neighbors on the GPU. Limit each row to its bead. For other cells the driver uses the original host neighbor finder.
5. Optionally reuse a larger candidate list. Recompute distances at each step and filter at each model's exact cutoff. Rebuild when compression and nonaffine displacement can move an excluded pair inside the cutoff. A zero skin always rebuilds.
6. For equal cells and bead sizes use a single double-precision cuFFT plan with a separate grid per bead. Recalculate the cell-dependent kernel when the barostat moves. Different cells or sizes retain independent solves.
7. Share candidate neighbors and coordinates with the short-range correction. Reduce its forces, energy and virial on device, then return the sum to i-PI. No change to the exported model or its cutoffs is needed.

8. For this Gen-5 export, use the 64-channel scalar foundation kernels for delta. Sort the nodes and neighbors by species within their mapped rows. Invert both permutations before summing the energy, forces and virial by bead. The shape selection is explicit and leaves the LAMMPS presets alone. The capture option records only the foundation neural kernels and invalidates the graph when the species layout or required capacity changes.
9. The optional fixed-volume CuPy stepper reads i-PI's physical masses, free-ring propagator, normal-mode transform and PILE-L noise coefficients. Before each timing it takes five i-PI steps and replays their exact force inputs and thermostat random draws one step at a time. The measured trajectory starts from the original state with an independent random stream. The force call still crosses a host array boundary.
10. Check real i-PI trajectories at the final bead coordinates with independent scalar force calls. Save the raw blocks and separate short timing checks from equilibrium sampling.

## Running a short check

Use a CUDA build with Kokkos and the Python extension from this branch. Use a fresh directory on node-local disk for each invocation. Set DEV to the absolute path of this directory. GEN5 points to the benchmark tree containing models and validation. INPUTS points to the directory with associated/y_1.0 and dissociated/y_1.0, each containing input.xml and initial.xyz.

```bash
export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export METHOD=compact SKIN=0
python -m pytest -qs "$DEV/test_beads.py" -k 'not evolved'
python "$DEV/run.py" --inputs "$INPUTS" --models "$GEN5/models" \
  --state associated --mode npt --batch 32 --method "$METHOD" --skin "$SKIN" \
  --steps 60 --warmup 10 --record
```

The reference route is `--method port --batch 1`. With batch 32, port uses both original neighbor builders, graph moves the LSC neighbors to the GPU, mesh adds batched electrostatics, shared uses device neighbors for both models with individual mesh solves, and full combines both optimizations. For the two-species unscaled C64 Gen-5 correction, compact uses the specialized foundation implementation and capture additionally records a CUDA graph for delta. Use the same models and step count when measuring ratios.

Select npt or nvt for thermostatted PIMD. Choose trpmd for fixed-volume dynamics with physical ring-polymer frequencies. The PILE-L centroid has exactly zero noise and unit damping factor in double precision, checked at startup. Each internal mode has friction equal to its free frequency. For physical correlation functions first equilibrate with PIMD, then initialize separate TRPMD segments from equilibrium checkpoints. Short runs from replicated positions measure performance only.

Neural evaluation is FP32, with double-precision coordinates, electrostatic mesh, accumulations and i-PI dynamics. Mesh spacing is 0.7 Å and order is 8. A benchmark step includes i-PI integration and output. At 0.25 fs, throughput in ps/day is 21,600 divided by mean ms/step. This already accounts for all beads.


## From a PIMD checkpoint to TRPMD

In the first directory use `--mode nvt --record`. In another empty directory use the same arguments with `--mode trpmd --restart /absolute/path/to/RESTART`. This copies the bead coordinates, momenta, masses and cell and initializes a new thermostat. It starts a new dynamics segment, with its own simulation clock and RNG initialization. To resume a complete i-PI simulation with exactly the same stochastic state, use the native i-PI checkpoint facilities.

The default engine is i-PI. Use `--engine cuda --batch 32` without `--record` only for the experimental fixed-cell benchmark. It writes a final snapshot and timing blocks. Use i-PI for NPT, full trajectories, checkpointing and physical estimators. For production correlation functions configure the i-PI trajectory outputs and independent seeds explicitly. The sample output stride is intended for timing tests.

## Verification

The pytest suite runs against the saved model outputs for the associated, dissociated, cell-scaled and stretched structures. For evolving configurations, compare at identical geometries. Run the following from a directory whose immediate subdirectories contain the individual runs and their evolved.npz snapshots.

```bash
python -m pytest -qs "$DEV/test_beads.py" -k evolved
```

The checks use 1e-6 eV per atom for energy, an absolute tolerance of 8e-5 eV/Å with relative tolerance 1e-4 for force, and 5e-7 eV/Å³ with relative tolerance 1e-4 for stress. The upper triangle of the potential virial is used for i-PI snapshots. Atomic charge tolerances are 2e-6 e absolute and 1e-5 relative. The diagnostic dipole check compares the whole disconnected batch with the sum of scalar physical polarizations to 3e-5 eÅ. The native scalar path can have tiny floating-point variation on repeat evaluation.

## Standalone short-range MACE

Use an exported short-range MACE JSON as the entire potential. A difference model
trained as a correction needs its baseline and should stay on the LSC plus delta
path. The short-range driver evaluates neither Coulomb nor a dispersion add-back.
The word `foundation` selects the optimized CUDA evaluator. It does not change
the input weights or require a pretrained foundation model.

Use the standard CUDA Python build from this branch. Set `DEV` to the directory
containing this file and `INPUTS` to the original i-PI templates. Convert a
trusted H/O training checkpoint once in the MACE environment.

```bash
python -m symmetrix.cli.extract_mace --model /path/to/water.model \
  --chemical-symbols H O --num-spline-points 4096 --r-min 0.5 \
  --output "$PWD/water.json"
export SHORT_MODEL="$PWD/water.json"
mkdir nvt trpmd
(cd nvt && python "$DEV/run.py" --mace "$SHORT_MODEL" --method foundation \
  --inputs "$INPUTS" --state associated --mode nvt --beads 32 --batch 32 \
  --warmup 8 --steps 60 --record)
(cd trpmd && python "$DEV/run.py" --mace "$SHORT_MODEL" --method foundation \
  --inputs "$INPUTS" --state associated --mode trpmd --beads 32 --batch 32 \
  --warmup 8 --steps 60 --record --restart ../nvt/RESTART)
```

For an NPT check choose `--mode npt`. These short checks do not establish
equilibrium. TRPMD samples used for correlation functions need equilibrated starts.
The optional GPU integrator in ring.py remains specific to LSC.

i-PI 3.3.1 uses an in-process FFDirect force field. It loads the custom driver
from driver.py. On each request the driver converts the cells and coordinates
from bohr to Å and transposes the cells into row-vector convention. Symmetrix
evaluates all graphs in that request and returns separate energies, forces and
symmetric virials for i-PI in atomic units. The PILE thermostat, integrator,
barostat and random stream belong to i-PI. There is no socket or LAMMPS process.

* `--beads` changes the simulated polymer. `--batch` controls the number of
  structures sent per call. Leave it out to batch the entire polymer. Set
  `--batch 1` for a scalar comparison with the same potential and kernel.
* `--structure` overrides the template positions, species, masses and periodic
  cell for size tests. The template still supplies the dynamics settings.
  Reuse a restart only with its matching structure, bead count and atom order.
* `--method foundation` accepts FP32 CUDA foundation presets. The dense GPU
  search is for small cells with at most 1024 atoms, at most 256 beads per
  call, a shared species order, and diagonal cells longer than twice the cutoff.
  Neighbors never cross between beads. The virial uses the minimum-image edge
  vectors and is accumulated per bead after mapping sorted rows to atoms.
* `--method port` uses the generic Kokkos MACE evaluator with a CPU-built
  graph for each periodic cell. This is a separate backend with its own
  architecture checks. Neither path turns an unsupported LSC into local MACE.

Run `test_inputs.py` with INPUTS set. For `test_short_mace.py`, set GEN5 to the
water fixture directory, SHORT_METHOD to foundation, SHORT_MODEL to the JSON
and SHORT_REF to a directory containing independent FP64 PyTorch predictions.
Each named NPZ contains x, cell, z, energy, forces and virial in Å and eV.
Run the evolved test in a directory containing only short-range runs using
the same template and species order. The test compares at each bead's actual
coordinates. Never use agreement between independent thermostat trajectories
as a substitute for comparing force predictions at identical coordinates.

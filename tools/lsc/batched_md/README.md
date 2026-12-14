# Batched, unbiased i-PI dynamics with LSC-MACE

This is a one-GPU example for Gen-5 water using the custom FFDirect interface in i-PI 3.3.1. i-PI evolves the ring polymer. One Symmetrix call returns the physical energies, forces and potential virials for up to 32 independent bead geometries. There are 384 atoms per bead and 12,288 atom instances per full call. Do not concatenate these into one periodic box. The neural graph is disconnected and each bead has its own electrostatic field. i-PI alone applies the springs and thermostat.

## Implementation sequence

1. Start with clean LSC at 81de681. Bring over the native and Python batching changes from a61f553 and bd71275. The source tree and native libraries used to run ongoing simulations stay separate.
2. Use i-PI's direct, in-process Python driver. Retain the physical masses, 0.25 fs step, temperature and original initial structures. Remove PLUMED, the socket driver and the restraint. The two endpoint names indicate initial geometry only. Neither protonation state is held in place.
3. Run the scalar and batched force calls against the same references. The original generic Kokkos evaluator rejected the Gen-5 correction because its first interaction has a residual connection. The exported H1 and H2 constants depend on the species. Include both in the forward pass so that nonlinear downstream force derivatives see the correct states. Their direct coordinate derivatives are zero. The generic reader still rejects unsupported residual architectures.
4. For small orthorhombic cells build the minimum-image neighbors on the GPU. Limit each row to its bead. For other cells the driver uses the original host neighbor finder.
5. Optionally reuse a larger candidate list. Recompute distances at each step and filter at each model's exact cutoff. Rebuild when compression and nonaffine displacement can move an excluded pair inside the cutoff. A zero skin always rebuilds.
6. For equal cells and bead sizes use a single double-precision cuFFT plan with a separate grid per bead. Recalculate the cell-dependent kernel when the barostat moves. Different cells or sizes retain independent solves.
7. Share candidate neighbors and coordinates with the short-range correction. Reduce its forces, energy and virial on device, then return the sum to i-PI. No change to the exported model or its cutoffs is needed.

## Running a short check

Use a CUDA build with Kokkos and the Python extension from this branch. Use a fresh directory on node-local disk for each invocation. Set DEV to the absolute path of this directory. GEN5 points to the benchmark tree containing models and validation. INPUTS points to the directory with associated/y_1.0 and dissociated/y_1.0, each containing input.xml and initial.xyz.

```bash
export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export METHOD=full SKIN=0
python -m pytest -qs "$DEV/test_beads.py" -k 'not evolved'
python "$DEV/run.py" --inputs "$INPUTS" --models "$GEN5/models" \
  --state associated --mode npt --batch 32 --method "$METHOD" --skin "$SKIN" \
  --steps 60 --warmup 10
```

The reference route is `--method port --batch 1`. With batch 32, port uses both original neighbor builders, graph moves the LSC neighbors to the GPU, mesh adds batched electrostatics, shared uses device neighbors for both models with individual mesh solves, and full combines both optimizations. Use the same models and step count when measuring ratios.

Select npt or nvt for thermostatted PIMD. Choose trpmd for fixed-volume dynamics with physical ring-polymer frequencies. The PILE-L centroid has exactly zero noise and unit damping factor in double precision, checked at startup. Each internal mode has friction equal to its free frequency. For physical correlation functions first equilibrate with PIMD, then initialize separate TRPMD segments from equilibrium checkpoints. Short runs from replicated positions measure performance only.

Neural evaluation is FP32, with double-precision coordinates, electrostatic mesh, accumulations and i-PI dynamics. Mesh spacing is 0.7 Å and order is 8. A benchmark step includes i-PI integration and output. At 0.25 fs, throughput in ps/day is 21,600 divided by mean ms/step. This already accounts for all beads.


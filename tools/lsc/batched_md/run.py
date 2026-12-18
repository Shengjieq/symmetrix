"""Bounded unbiased i-PI benchmark. Run inside an empty working directory."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
import xml.etree.ElementTree as ET
import numpy as np
from ipi.engine.simulation import Simulation
from driver import HA, ANG

HERE = Path(__file__).resolve().parent


def xml(args):
    # Retain the bead counts, mass vector, integration and PRNG settings only.
    src = args.inputs / args.state / "y_1.0"
    tree = ET.parse(src / "input.xml")
    root = tree.getroot()
    if root.find("system/initialize").get("nbeads") != "32":
        raise ValueError("Expected the physical-mass 32-bead input")
    init = root.find("system/initialize")
    init.set("nbeads", str(args.beads))
    root.find("system/forces/force").set("nbeads", str(args.beads))
    template = args.structure or src / "initial.xyz"
    if args.structure:
        from ase.io import read

        atoms = read(template)
        if not atoms.pbc.all() or not len(atoms) or np.any(atoms.get_masses() <= 0):
            raise ValueError(
                "A nonempty fully periodic structure with physical masses is required"
            )
        init.find("masses").text = str(atoms.get_masses().tolist())
    for path in ("ffsocket", "ffplumed", "smotion", "system/ensemble/bias"):
        node = root.find(path)
        if node is not None:
            root.find(path.rpartition("/")[0] or ".").remove(node)
    root.find("total_steps").text = str(args.steps + args.warmup + 1)
    root.find("total_time").text = "3600"
    ff = ET.Element("ffdirect", name="pes", threaded="True", pbc="False")
    root.insert(list(root).index(root.find("system")), ff)
    ET.SubElement(ff, "pes").text = "custom"
    ET.SubElement(ff, "pes_path").text = str(HERE / "driver.py")
    pars = dict(template=template, method=args.method, skin=args.skin)
    if args.mace is not None:
        pars["mace"] = args.mace
    else:
        pars["baseline"] = args.models / "baseline.json"
        if not args.lsc_only:
            pars["delta"] = args.models / "delta.json"
    ET.SubElement(ff, "parameters").text = (
        "{" + ", ".join(f"{k}: {v}" for k, v in pars.items()) + "}"
    )
    ET.SubElement(ff, "batch_size").text = str(args.batch)
    ET.SubElement(ff, "latency").text = "0.0001"
    root.find("system/initialize/file").text = str(template)
    out = root.find("output")
    for traj in out.findall("trajectory"):
        if traj.get("filename") == "S":
            out.remove(traj)
    out.find(
        "properties"
    ).text = "[step,time{picosecond},temperature{kelvin},kinetic_cv{electronvolt},potential{electronvolt},volume{angstrom3},pressure_cv{bar}]"
    dyn = root.find("system/motion/dynamics")
    t = dyn.find("thermostat")
    if args.mode != "npt":
        dyn.set("mode", "nvt")
        dyn.remove(dyn.find("barostat"))
        ens = root.find("system/ensemble")
        ens.remove(ens.find("pressure"))
    if args.mode == "trpmd":
        # i-PI 3.3.1 PILE-L. exp(-dt/tau) rounds to exactly 1.0 for k=0.
        t.find("tau").text = "1e30"
        ET.SubElement(t, "pile_lambda").text = "0.5"
    if args.restart:
        init = root.find("system/initialize")
        init.clear()
        init.set("nbeads", str(args.beads))
        ET.SubElement(init, "file", mode="chk").text = str(args.restart.resolve())
    assert float(dyn.find("timestep").text) == 0.25
    assert root.find("system/ensemble/bias") is None and root.find("ffplumed") is None
    return ET.tostring(root, encoding="unicode")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    models = p.add_mutually_exclusive_group(required=True)
    models.add_argument(
        "--models",
        type=Path,
        help="Directory containing the LSC baseline and optional delta",
    )
    models.add_argument(
        "--mace", type=Path, help="Standalone short-range Symmetrix MACE JSON"
    )
    p.add_argument("--state", choices=["associated", "dissociated"], required=True)
    p.add_argument("--mode", choices=["npt", "nvt", "trpmd"], required=True)
    p.add_argument("--method", help="Default foundation for --mace, port for --models")
    p.add_argument("--engine", choices=["ipi", "cuda"], default="ipi")
    p.add_argument(
        "--seed", type=int, default=83931, help="Independent CUDA thermostat seed"
    )
    p.add_argument("--skin", type=float, default=0.0)
    p.add_argument(
        "--structure",
        type=Path,
        help="Alternate periodic ASE structure with physical masses",
    )
    p.add_argument(
        "--beads", type=int, default=32, help="Physical beads in the ring polymer"
    )
    p.add_argument(
        "--batch",
        type=int,
        help="Maximum beads per call (default all, use 1 for scalar)",
    )
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--lsc-only", action="store_true")
    p.add_argument(
        "--restart", type=Path, help="Start from a previous ring-polymer checkpoint"
    )
    p.add_argument(
        "--record",
        action="store_true",
        help="Save phase space and a checkpoint after timing",
    )
    p.add_argument("--prepare", action="store_true")
    a = p.parse_args()
    if a.method is None:
        a.method = "foundation" if a.mace is not None else "port"
    if a.batch is None:
        a.batch = a.beads
    if not (1 <= a.batch <= a.beads <= 256):
        p.error("Require 1 <= batch <= beads <= 256")
    if a.steps < 3 or a.warmup < 0:
        p.error("Use at least three timed steps and nonnegative warmup")
    if a.engine == "cuda" and (a.beads != 32 or a.structure):
        p.error(
            "The optional CUDA integrator requires the original 32-bead water input"
        )
    if a.structure:
        a.structure = a.structure.resolve(strict=True)
    if Path("input.xml").exists():
        raise FileExistsError("Use an empty working directory")
    a.inputs = a.inputs.resolve()
    if a.mace is not None:
        if (
            a.lsc_only
            or a.method not in ("port", "foundation")
            or a.skin != 0
            or a.engine != "ipi"
        ):
            p.error(
                "--mace requires i-PI, port or foundation, zero skin and no --lsc-only"
            )
        a.mace = a.mace.resolve(strict=True)
    else:
        a.models = a.models.resolve()
    inp = xml(a)
    Path("input.xml").write_text(inp)
    if a.prepare:
        return
    sim = Simulation.load_from_xml(inp)
    s, driver = sim.syslist[0], sim.fflist["pes"].driver
    assert s.beads.nbeads == a.beads and s.beads.natoms == len(driver.z)
    if not a.structure:
        assert s.beads.natoms == 384
    thermostat = s.motion.thermostat
    centroid = thermostat._thermos[0]
    assert (centroid.T == 1 and centroid.S == 0) == (a.mode == "trpmd")
    assert thermostat.pilescale == (0.5 if a.mode == "trpmd" else 1.0)
    assert np.allclose(
        thermostat.tauk * s.nm.dynomegak[1:], 1 / (2 * thermostat.pilescale)
    )
    assert np.allclose(s.nm.dynomegak, s.nm.omegak)
    if a.engine == "cuda":
        from ring import benchmark

        benchmark(sim, a)
        return
    if a.restart or a.record:
        np.savez(
            "initial.npz",
            x=np.array(s.beads.q).reshape(a.beads, -1, 3) / ANG,
            cell=np.asarray(s.cell.h).T / ANG,
            p=np.array(s.beads.p),
            m=np.array(s.beads.m),
        )
    starts, service = [], []
    original = sim.run_step

    def step(i):
        starts.append(perf_counter())
        original(i)
        service.append(sum(driver.durations))
        driver.durations.clear()

    sim.run_step = step
    sim.run()
    durations = np.diff(starts)[a.warmup :] * 1000
    assert len(durations) == a.steps
    assert sum(k * v for k, v in driver.sizes.items()) == a.beads * (
        len(starts) + 1
    ), driver.sizes
    if a.record:
        sim.chk.store()
        sim.chk.status.step.store(int(sim.step) + 1)
        sim.chk.write(store=False)
    arrays = dict(
        p=np.array(s.beads.p),
        m=np.array(s.beads.m),
        x=np.array(s.beads.q).reshape(a.beads, -1, 3) / ANG,
        cell=np.asarray(s.cell.h).T / ANG,
        energy=np.array(s.forces.pots) / HA,
        forces=np.array(s.forces.f).reshape(a.beads, -1, 3) * ANG / HA,
        virial=np.array(s.forces.virs) / HA,
    )
    for k, v in arrays.items():
        assert np.isfinite(v).all(), k
    np.savez("evolved.npz", **arrays)
    ms = float(durations.mean())
    r = dict(
        beads=a.beads,
        atoms=s.beads.natoms,
        state=a.state,
        mode=a.mode,
        method=a.method,
        batch=a.batch,
        potential="mace" if a.mace else ("lsc" if a.lsc_only else "lsc+delta"),
        lsc_only=a.lsc_only,
        steps=len(durations),
        warmup=a.warmup,
        sizes=driver.sizes,
        captures=getattr(driver.ws, "captures", 0),
        fallbacks=driver.fallbacks,
        rebuilds=driver.ws.rebuild_count if driver.ws else None,
        ms_step=ms,
        ps_day=21600 / ms,
        median_ms=float(np.median(durations)),
        provider_ms=float(np.mean(service[a.warmup : -1]) * 1000),
        centroid_T=float(centroid.T),
        centroid_S=float(centroid.S),
        pile_lambda=float(thermostat.pilescale),
        job=os.environ.get("SLURM_JOB_ID"),
    )
    print(json.dumps(r), flush=True)
    r.update(
        times_ms=durations.tolist(),
        block_ms=[float(np.mean(b)) for b in np.array_split(durations, 3)],
    )
    Path("timing.json").write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()

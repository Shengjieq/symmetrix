"""Optional fixed-volume GPU stepper. i-PI provides initial conditions,
the orthogonal transform, free-ring propagator and thermostat coefficients.
Compare each splitting operation with actual i-PI before timing a trajectory.
"""

import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np
from driver import ANG, HA


class Ring:
    def __init__(self, s, xp):
        self.xp = xp
        motion = s.motion
        self.dt = float(motion.dt)
        self.fixcom = bool(motion.fixcom)
        self.splitting = motion.splitting
        if (
            self.splitting not in ("obabo", "baoab")
            or len(motion.fixatoms_dof)
            or not np.array_equal(motion.nmts, [1])
            or s.ensemble.has_bias
            or not np.isclose(s.nm.dt, self.dt / 2)
            or not np.allclose(s.nm.nm_factor, 1)
        ):
            raise ValueError(
                "Expected one unbiased closed ring with physical masses and no fixed atoms"
            )
        self.B = s.beads.nbeads
        self.D = s.beads.natoms * 3
        self.h = np.tile(np.array(s.cell.h).T / ANG, (self.B, 1, 1))
        identity = np.zeros((self.B, self.D))
        identity[:, : self.B] = np.eye(self.B)
        mat = np.array(s.nm.transform.b2nm(identity))[:, : self.B].copy()
        np.testing.assert_allclose(mat @ mat.T, np.eye(self.B), atol=1e-12)
        self.mat = xp.asarray(mat)
        self.U = xp.asarray(np.array(s.nm.prop_pq_ms))
        self.m = xp.asarray(np.array(s.beads.m))
        self.total = self.m.sum()
        t = motion.thermostat._thermos
        self.damp = xp.asarray([float(k.T) for k in t])[:, None]
        self.sigma = xp.asarray([np.array(k.sm) * float(k.S) for k in t])
        self.state(s)

    def state(self, s):
        self.p = self.xp.asarray(np.asarray(s.nm.pnm).copy())
        self.q = self.xp.asarray(np.asarray(s.nm.qnm).copy())

    def constrain(self):
        if self.fixcom:
            pc = self.p[0].reshape(-1, 3)
            pc -= self.m[:, None] * (pc.sum(axis=0) / self.total)

    def thermostat(self, xi):
        self.p = self.p * self.damp + xi * self.sigma
        self.constrain()

    def free(self):
        u = self.U
        self.p, self.q = (
            u[0, 0] * self.p + u[0, 1] * self.q,
            u[1, 0] * self.p + u[1, 1] * self.q,
        )

    def advance(self, f, normal, force):
        if self.splitting == "obabo":
            self.thermostat(normal())
        self.p += self.dt * 0.5 * (self.mat @ f)
        self.constrain()
        self.free()
        if self.splitting == "baoab":
            self.thermostat(normal())
        self.free()
        f = force(self.mat.T @ self.q)
        self.p += self.dt * 0.5 * (self.mat @ f)
        self.constrain()
        if self.splitting == "obabo":
            self.thermostat(normal())
        return f


def validate(sim, xp):
    # Replay exactly the noise and physical forces that i-PI used. This isolates
    # propagation errors from the GPU force differences tested independently.
    s = sim.syslist[0]
    ring = Ring(s, xp)
    errors = []

    class Record:
        def __init__(self, gen):
            self.gen = gen

        def gvec(self, n):
            a = self.gen.gvec(n)
            draws.append(a.copy())
            return a

    ts = s.motion.thermostat._thermos
    originals = [t.prng for t in ts]
    for t, gen in zip(ts, originals):
        t.prng = Record(gen)
    host = np.asarray if xp is np else xp.asnumpy
    try:
        for i in range(5):
            draws = []
            ring.state(s)
            f0 = xp.asarray(np.asarray(s.forces.f).copy())
            s.motion.step(step=i)
            f1 = xp.asarray(np.asarray(s.forces.f).copy())
            noise = iter(xp.asarray(np.stack(draws)).reshape(-1, ring.B, ring.D))
            coords = []

            def force(q):
                coords.append(host(q))
                return f1

            ring.advance(f0, lambda: next(noise), force)
            assert next(noise, None) is None
            qref, pref = np.array(s.beads.q), np.array(s.beads.p)
            p = host(ring.mat.T @ ring.p)
            errors.append(
                [float(abs(coords[0] - qref).max() / ANG), float(abs(p - pref).max())]
            )
            np.testing.assert_allclose(coords[0], qref, atol=1e-10, rtol=1e-11)
            np.testing.assert_allclose(p, pref, atol=1e-10, rtol=1e-11)
    finally:
        for t, gen in zip(ts, originals):
            t.prng = gen
    print("IPI_SHADOW", ring.splitting, ring.fixcom, np.max(errors, axis=0), flush=True)
    return errors


def benchmark(sim, a):
    import cupy as cp

    if a.mode not in ("nvt", "trpmd") or a.batch != 32 or a.record:
        raise ValueError(
            "Use fixed-volume NVT/TRPMD and 32-bead batches. Use i-PI to write checkpoints"
        )
    s = sim.syslist[0]
    driver = sim.fflist["pes"].driver
    ring = Ring(s, cp)
    checks = validate(sim, cp)
    # The independent trajectory begins at the original initial state.
    rng = cp.random.RandomState(a.seed)

    def normal():
        return rng.standard_normal((ring.B, ring.D), dtype=cp.float64)

    service = []
    last = {}

    def force(q):
        t = perf_counter()
        x = cp.asnumpy(q).reshape(ring.B, -1, 3) / ANG
        y = driver.physical(x, ring.h)
        f = np.stack([r["forces"] for r in y])
        last.update(x=x, forces=f, parts=y)
        service.append(1000 * (perf_counter() - t))
        return cp.asarray(f.reshape(ring.B, -1) * (HA / ANG))

    f = force(ring.mat.T @ ring.q)
    times = []
    samples = []

    def sample(i):
        return [
            i,
            float(np.mean([r["energy"] for r in last["parts"]])),
            float(cp.sum(ring.p**2 / cp.repeat(ring.m, 3)) / (2 * HA * ring.B)),
        ]

    # First use of the CuPy reduction can invoke NVRTC. Include the diagnostic
    # in warmup even when the requested warmup is shorter than its stride.
    sample(0)
    cp.cuda.get_current_stream().synchronize()
    for i in range(a.steps + a.warmup):
        t = perf_counter()
        f = ring.advance(f, normal, force)
        if (i + 1) % 20 == 0:
            samples.append(sample(i + 1))
        cp.cuda.get_current_stream().synchronize()
        times.append(1000 * (perf_counter() - t))
    d = np.array(times[a.warmup :])
    y = last["parts"]
    arrays = dict(
        x=last["x"],
        forces=last["forces"],
        cell=ring.h[0],
        energy=np.array([r["energy"] for r in y]),
        virial=np.stack([r["virial"] for r in y]),
        p=cp.asnumpy(ring.mat.T @ ring.p),
        m=cp.asnumpy(ring.m),
    )
    assert all(np.isfinite(v).all() for v in arrays.values())
    np.savez("evolved.npz", **arrays)
    out = dict(
        state=a.state,
        mode=a.mode,
        engine="cuda",
        method=a.method,
        batch=32,
        steps=len(d),
        warmup=a.warmup,
        seed=a.seed,
        ms_step=float(d.mean()),
        ps_day=float(21600 / d.mean()),
        provider_ms=float(np.mean(service[-a.steps :])),
        median_ms=float(np.median(d)),
        job=os.getenv("SLURM_JOB_ID"),
        fallbacks=driver.fallbacks,
        shadow_max=np.max(checks, axis=0).tolist(),
    )
    print(json.dumps(out), flush=True)
    out.update(
        samples=samples,
        block_ms=[float(v.mean()) for v in np.array_split(d, 3)],
        times_ms=d.tolist(),
        shadow=checks,
    )
    Path("timing.json").write_text(json.dumps(out, indent=2))

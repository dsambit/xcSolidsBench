"""Fe-like Gaussian wells, -depth exp(-r^2) Ha (6 by default) with 16 electrons each, at fixed total moment: E(M) of one well and of a pair in a jellium sphere
(r_s 2; the impurity of the DMC reference data, and two of them), of a bcc lattice of wells in a uniform background, and of a real crystal of the bench.

    python wells.py CASE FUNCTIONAL ECUT_RY MOMENT[,MOMENT...] [name=value ...]
    CASE  sphere (box=, d=: no d is one well)   lattice (a=, k=)   Fe, Co, Ni (k=, pseudo=)
    MOMENT  2 S of the cell, or "afm" (pair), or "free" (the Fermi level common to both spins)

One line per moment: the energy (Ha) of the crystals E - TS/2, of the spheres E: a degenerate open shell has fractions of electrons at every temperature, so that its
entropy is no measure of the smearing's error; the moments; the difference mu_up - mu_down = 2 dE/dM (Ha)."""
import json
import sys
import time

import numpy as np
import xchole.planewave  # noqa: F401  the hole model's functionals
from nonlocalxcpw import device
from nonlocalxcpw.crystal import Crystal, Pseudo
from nonlocalxcpw.functionals import functional
from nonlocalxcpw.solver import System, scf
from scipy.optimize import brentq
from scipy.special import erfc

DEPTH, NEL, RS = 6.0, 16, 2.0


class Well:
    """What System needs of a pseudopotential: a local potential's transform, here of the well; its electrons; a Gaussian starting density."""
    l, core, D = [], [], np.zeros((0, 0))

    def __init__(self, depth):
        self.z, self.depth = NEL, depth

    def local(self, q):
        return -self.depth * np.pi ** 1.5 * np.exp(-q * q / 4)

    def density(self, q):
        return self.z * np.exp(-q * q / 3)


class Ball(Well):
    """The uniform positive sphere of n charges; as the background of a sphere it brings no electrons (1e-9: the starting
    moment is a share of them), as an ion of radius R it brings its n."""

    def __init__(self, n, R=None, z=1e-9):
        self.z, self.n, self.R = z, n, R or RS * n ** (1 / 3)

    def local(self, q):
        x = np.where(q > 0, q * self.R, 1.0)
        f = 3 * (np.sin(x) - x * np.cos(x)) / x ** 3
        return 4 * np.pi * self.n * np.where(q > 0, -f / np.where(q > 0, q * q, 1.0), self.R ** 2 / 10)


class Fixed(System):
    """System with the numbers of up and down electrons fixed: two Fermi levels. moment None: one level."""
    moment, dmu = None, 0.0

    def occupations(self, eps):
        if self.moment is None:
            return super().occupations(eps)
        w, f, ts, mu = self.cell.kweights[:, None], np.zeros_like(eps), 0.0, []
        for s, n in enumerate((0.5 * (self.nel + self.moment), 0.5 * (self.nel - self.moment))):
            e = eps[:, s]
            mu.append(brentq(lambda m: (w * 0.5 * erfc((e - m) / self.sigma)).sum() - n, e.min() - 1, e.max() + 1, xtol=1e-14))
            x = (e - mu[s]) / self.sigma
            f[:, s] = w * 0.5 * erfc(x)
            ts -= self.sigma * float((w * 0.5 * np.exp(-x * x)).sum()) / np.sqrt(np.pi)
        self.dmu = mu[0] - mu[1]
        return f, 0.5 * sum(mu), ts


def system(case, name, ecut, xp, start, sigma=0.005, box=22.0, d=None, a=5.42, k=8, depth=DEPTH, ion=None,
           pseudo="r2SCAN-reg_sr"):
    """start: the wells' starting moments. ion: instead of the well a positive sphere of this radius with NEL
    charges (no background)."""
    make = lambda c: functional(name, c)                                                                        # noqa: E731
    k = tuple(int(x) for x in str(k).split("x")) if "x" in str(k) else (int(k),) * 3
    if case == "sphere":
        x = [[0.5, 0.5, 0.5]] if d is None else [[0.5, 0.5, 0.5 - 0.5 * d / box], [0.5, 0.5, 0.5 + 0.5 * d / box]]
        kinds, n = [f"w{i if len(set(start)) > 1 else 0}" for i in range(len(x))] + ["b"], len(x)
        c = Crystal(box * np.eye(3), x + [[0.5, 0.5, 0.5]], ["w"] * n + ["b"], ecut / 2, (1, 1, 1), xp, kinds=kinds)
        s = Fixed(c, dict(w=Well(depth), b=Ball(NEL * n)), make, sigma, 2, nbnd=13 * n, moments=list(start) + [0.0])
    elif case == "lattice":
        c = Crystal(0.5 * a * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]]), [[0, 0, 0]], ["w"], ecut / 2, k, xp)
        s = Fixed(c, dict(w=Ball(NEL, ion, NEL) if ion else Well(depth)), make, sigma, 2, nbnd=14, moments=list(start))
    else:
        from xcsb.bench.cases import SYSTEMS
        from xcsb.pseudo import check_element
        y = SYSTEMS[case]
        x = y.build(**y.geometry)
        c = Crystal(x.lattice, x.frac, [case] * x.nat, ecut / 2, k, xp)
        return Fixed(c, {case: Pseudo(check_element(case, pseudo)["path"])}, make, sigma, 2, nbnd=None, moments=list(start) * x.nat)
    s.e_ion = 0.0                                                                                               # no point charges
    return s


def run(case, name, ecut, moment, xp, log=lambda *a: None, tol=1e-6, **geometry):
    n = 2 if geometry.get("d") else 1
    m = 4.0 if moment == "free" else 0.0 if moment == "afm" else float(moment) / n
    start = [4.0, -4.0] if moment == "afm" else [m] * n
    t = time.time()
    s = system(case, name, ecut, xp, start, **geometry)
    s.moment = None if moment == "free" else 0.0 if moment == "afm" else float(moment)
    r = scf(s, tol=tol, log=log, maxiter=80)
    f, e = r["fields"], r["energies"]
    z = f[0]["rho"] - f[-1]["rho"]
    energy = e["total"] - (0.5 if case != "sphere" else 1.0) * e["smearing"]
    return dict(case=case, functional=name, ecut=ecut, moment=moment, **geometry, status=r["status"], iterations=r["iterations"], energy=energy,
                m=s.cell.w * float(z.sum()), abs_m=s.cell.w * float(abs(z).sum()), dmu=s.dmu, grid=list(s.cell.shape), seconds=round(time.time() - t, 1)), s, r


if __name__ == "__main__":
    case, name, ecut, moments = sys.argv[1:5]
    opt = dict(x.split("=") for x in sys.argv[5:])
    xp = device.array_module(opt.pop("gpu", "0") == "1")
    opt = {k: v if k in ("pseudo", "k") else float(v) for k, v in opt.items()}
    for m in moments.split(","):
        print(json.dumps(run(case, name, float(ecut), m, xp, **opt)[0]), flush=True)

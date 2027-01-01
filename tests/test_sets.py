"""The sets with reference values: the transcribed tables against the means that the papers print, the cases of a set, and the tables made of records."""
import dataclasses
import json

import numpy as np
import pytest

from xcsb import pseudo
from xcsb.__main__ import main
from xcsb.bench import properties as P
from xcsb.bench import sets
from xcsb.bench.eos import RY_BOHR3_TO_GPA
from xcsb.data import read


def means(x, ref):
    d, r = np.array(x) - np.array(ref), np.array(ref)
    return d.mean(), abs(d).mean(), np.sqrt((d * d).mean()), 100 * (abs(d) / r).mean()


def test_the_tables_reproduce_the_means_of_their_papers():
    """PBE of Lebeda et al., Supplementary Tables VII and VIII; r2SCAN of Mejia-Rodriguez and Trickey against our static reference, over the cubic solids only."""
    x = sets.numbers("LC20")
    m = means([r["pbe"] for r in x.values()], [r["other_reference"] for r in x.values()])
    assert len(x) == 20 and np.allclose(m[:3], [0.047, 0.055, 0.069], atol=5e-4)
    x = sets.numbers("SCBG15")
    m = means([r["pbe"] for r in x.values()], [r["reference"] for r in x.values()])
    assert len(x) == 15 and np.allclose(m, [-0.91, 0.91, 0.96, 47], atol=[5e-3, 5e-3, 5e-3, 0.5])
    a, e = sets.numbers("Sol62"), sets.numbers("Sol62-cohesive")
    assert len(a) == 62 and list(a) == list(e) and not {"Pb", "Th"} & set(a) and set(read("LC20")) <= set(a)
    assert all(r["pbe_zpe"] > r["pbe"] for r in a.values()) and all(0 <= r[x] - r[f"{x}_zpe"] < 0.19 for r in e.values() for x in sets.SCHEMES)      # a zero-point energy of C: 0.18 eV
    assert max(abs(sets.references("LC20")[s] - sets.references("Sol62")[s]) for s in read("LC20")) < 0.015


def test_the_cases_of_a_set():
    for name in (n for n, s in sets.SETS.items() if s.reference):
        found = sets.cases(name, "PBE")
        assert list(found) == list(sets.references(name))
        for solid, (curve, free) in found.items():
            c = curve[0]
            assert len(curve) == (1 if name == "SCBG15" else 7) and len({(x.ecut, x.k, x.pseudo) for x in curve}) == 1 and bool(free) == (name == "Sol62-cohesive")
            assert all(x.ecut == c.ecut and x.pseudo == c.pseudo and x.smearing == 0 and x.fixed == (x.moments or {None: None}).popitem()[1] for (x,) in free)
            assert bool(c.moments) == (solid in ("Fe", "Ni")) and c.ecut >= 2 * max(pseudo.entry(e)["e_cut_recommended_Ha"] for e in c.structure.elements.values())
    names = [line[0].name for line in sets.lines("Sol62-cohesive", "PBE")]
    assert len(names) == len(set(names))                                                       # an atom once, for all solids that share its cutoff
    assert len({tuple(c.name for c in sets.lines(x, "PBE", only=["Cu"])[0]) for x in ("LC20", "Sol62", "Sol62-cohesive")}) == 1                                    # the same energy curve
    k = lambda solid, **o: sets.cases("Sol62", "PBE", sets.Settings(**o), [solid])[solid][0][0].k[0]                                                            # noqa: E731
    assert k("Cu") > k("Si") and k("Cu", k=1.5) >= 1.4 * k("Cu") and k("Cu") % 2 == 0
    with pytest.raises(ValueError, match="no Pb"):
        sets.cases("Sol62", "PBE", only=["Pb"])


def test_one_file_per_element():
    """A set that has no file of an element takes the standard one; LADDER gives every element its own set."""
    hard = pseudo.SETS[2]
    assert pseudo.entry("Al", hard) == pseudo.entry("Al") and pseudo.entry("Ti", hard)["file"] == "Ti-2s2p.upf" != pseudo.entry("Ti")["file"]
    assert all(pseudo.entry(e, pseudo.LADDER) == pseudo.entry(e, pseudo.choice(e)) and pseudo.choice(e) in pseudo.SETS for e in read("atoms"))
    f = sets.family(["Ti", "C"], sets.Settings())
    assert all(pseudo.entry(e, f) == pseudo.entry(e, pseudo.LADDER) for e in ("Ti", "C"))


def records(name, functional, only, a0, e0, atoms):
    """Records with exact energy curves: {solid: a0}, energy per cell e0 (Ry) at the minimum; atoms {element: energies of its cases}."""
    out, count = {}, {}
    for curve, free in sets.cases(name, functional, only=only).values():
        for c in curve:
            V = lambda a: a ** 3 * c.structure.volume / c.geometry["a"] ** 3                                                                                   # noqa: E731
            V0, y = V(a0), (a0 / c.geometry["a"]) ** 2 - 1
            out[c.name] = dict(energy_ry=e0 + 0.01 + 9 * V0 * 80 / RY_BOHR3_TO_GPA / 16 * (y ** 3 * 4.5 + y ** 2 * (6 - 4 * (y + 1))), energies=dict(smearing=0.01), c=c)
        for (c,) in free:
            el = c.system.split("-")[0]
            count[el] = count.get(el, -1) + 1
            out[c.name] = dict(energy_ry=atoms[el][count[el]], energies=dict(smearing=0.0), c=c)
    for r in out.values():
        c = r.pop("c")
        r.update(case=json.loads(json.dumps(dataclasses.asdict(c))), status="converged", atoms=c.structure.nat, structure=dict(lattice_bohr=c.structure.lattice.tolist()))
    return out


def test_the_table_of_a_set(tmp_path, capsys):
    """Lattice constant and cohesive energy of exact curves: the energies at zero width, the lowest converged atom; what is missing is named."""
    made = records("Sol62-cohesive", "PBE", ["MgO"], 4.25, -60.0, dict(Mg=[-20.0], O=[-38.9, -39.0, -38.95, -50.0]))
    made[[n for n in made if n.startswith("O-atom") and "seed3" in n][0]]["status"] = "not converged"
    for n, r in made.items():
        (tmp_path / f"{n}.json").write_text(json.dumps(r))
    assert main(["set", "Sol62", "--table", str(tmp_path)]) == 0
    text = capsys.readouterr().out
    row = next(x for x in text.splitlines() if x.startswith("MgO")).split()
    assert np.allclose([float(x) for x in row[1:6]], [4.189, 4.25, 0.061, 100 * 0.061 / 4.189, -0.004], atol=6e-3) and "points missing" in text
    main(["set", "Sol62-cohesive", "--table", str(tmp_path), "--functional", "PBE"])
    text = capsys.readouterr().out
    row = next(x for x in text.splitlines() if x.startswith("MgO")).split()
    assert np.isclose(float(row[2]), 0.5 * (60 - 59) * sets.EV, atol=1e-3) and "M=2: not converged" in text and "M=2: 1.3606" in text and "no converged atom" not in row
    assert abs(P.static(made[sets.cases("Sol62", "PBE", only=["MgO"])["MgO"][0][3].name]) + 60) < 1e-3


def test_the_magnetic_solids():
    """Every start of a solid has the same cell; the antiferromagnets have as many atoms of either sign; CuO: bonds of 1.95 and 1.96 A, antiparallel along [1 0 -1], parallel along [1 0 1] and b."""
    found = sets.cases("magnetic", "PBE")
    assert list(found) == list(read("magnetic")) and [len(x) for _, x in found.values()] == [2, 2, 2, 3, 3, 2, 2, 2, 2, 3]
    for solid, (_, starts) in found.items():
        (a,), *_ = starts
        m = [a.moments.get(x, 0) for x in a.structure.labels]
        assert len({(c.ecut, c.k, tuple(c.geometry.items())) for (c,) in starts}) == 1 and bool(sum(m)) == (solid in ("Fe", "Co", "Ni", "V", "Pd"))
    s = sets.cases("magnetic", "PBE", only=["CuO"])["CuO"][1][0][0].structure
    x, up, n = s.cartesian(), np.array([lab == "Cu1" for lab in s.labels]), s.labels.count("O")
    shifts = np.stack(np.meshgrid(*[range(-2, 3)] * 3, indexing="ij")).reshape(3, -1).T @ s.lattice
    d = np.sort(np.linalg.norm(x[:8, None, None] - x[None, 8:, None] - shifts, axis=-1).reshape(8, -1), axis=1)[:, :4] / 1.8897259886
    assert n == 8 and up.sum() == 4 and np.allclose(d, [1.951, 1.951, 1.961, 1.961], atol=3e-3)
    a1, b, c1 = s.lattice                                                                    # a + c, b, c - a: the next Cu is at half of a diagonal
    at = lambda y: next(i for i in range(8) if np.linalg.norm((z := (x[i] - y) @ np.linalg.inv(s.lattice)) - np.round(z)) < 1e-6)                                 # noqa: E731
    assert all(up[at(x[i] + a1 / 2)] == up[i] and up[at(x[i] + c1 / 2)] != up[i] for i in range(8))


def test_the_moment_in_a_sphere():
    """A Gaussian of spin density against the integral in closed form, on a skew cell and off the grid points."""
    from types import SimpleNamespace as N
    from scipy.special import erf
    from nonlocalxcpw.crystal import Crystal
    from xcsb.bench import structures
    from xcsb.bench.run import local_moments
    s = structures._s("x", np.array([[9.0, 0, 0], [1, 8, 0], [0, 2, 10]]), ["Fe"], [[0.13, 0.27, 0.41]])
    c = Crystal(s.lattice, s.frac, ["Fe"], 12.0, symmetry=False)
    wave = np.exp(-c.q2 / (4 * 0.8)) * np.exp(-1j * (s.frac[0] @ s.lattice @ c.q)) / c.volume * 3.0                                          # 3 (0.8/pi)^1.5 exp(-0.8 r^2)
    (x,) = local_moments(N(cell=c), dict(fields=[dict(rho=c.to_r(wave)), dict(rho=np.zeros(c.n))]), s)
    for a, m in x["spheres"].items():
        z = np.sqrt(0.8) * float(a)
        assert abs(m - 3 * (erf(z) - 2 * z * np.exp(-z * z) / np.sqrt(np.pi))) < 1e-4 and a in ("2.2", "2.4")


def test_a_band_path_is_checked():
    from xcsb.bench import cases
    c, = cases.parse("Si PBE 40 bands=GX,GL")
    assert c.lines == [((0, 0, 0), (1, 0, 0)), ((0, 0, 0), (0.5, 0.5, 0.5))] and "bands-GX-GL" in c.name
    for bad in ("Si PBE 40 bands=GQ", "Si PBE 40 bands=GXL", "O-atom PBE 40 bands=GX"):
        with pytest.raises(ValueError):
            cases.parse(bad)

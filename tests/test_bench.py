"""The benchmark layer: cases as text, the fit of an energy curve, the pseudopotential checks, and a run of a list from the command line to the table."""
import dataclasses
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from nonlocalxcpw.crystal import Crystal, Pseudo
from nonlocalxcpw.functionals import functional
from nonlocalxcpw.solver import System, scf

from xcsb.__main__ import main
from xcsb.bench import cases, tables
from xcsb.bench import properties as P
from xcsb.bench.eos import RY_BOHR3_TO_GPA, EOSError, bm3_fit
from xcsb.bench.structures import BOHR_PER_ANGSTROM, neighbours
from xcsb.pseudo import STANDARD, PseudoError, check_element

UPF = os.path.join(os.environ.get("XCSB_PSEUDO_DIR") or os.path.join(os.path.dirname(__file__), "..", "pseudo"), STANDARD, "Al.upf")
needs_upf = pytest.mark.skipif(not os.path.exists(UPF), reason="the pseudopotential is not in the repository")


def test_a_case_is_one_line(tmp_path):
    c, = cases.parse("Al SCH-SI 100")
    assert (c.name, c.geometry, c.k, c.moments) == ("Al_SCH-SI_100", dict(a=4.05), (10, 10, 10), {})
    d, = cases.parse("Al SCH-SI 100 a=4.1 k=12x12x12 tol=1e-7")
    assert (d.geometry["a"], d.k, d.tol) == (4.1, (12, 12, 12), 1e-7) and d.name != c.name
    assert cases.parse("Al SCH-SI 100 a=4.05 k=10x10x10") == [c]                             # the defaults written out are the same case
    assert np.isclose(d.structure.volume / c.structure.volume, (4.1 / 4.05) ** 3)
    (tmp_path / "list").write_text("# a comment\nAl PBE 40\n\nLi r2SCAN 60 a=3.4,3.5  # another\n")
    assert [[x.name for x in line] for line in cases.read_list(tmp_path / "list")] == [["Al_PBE_40"], ["Li_r2SCAN_60_a3.4", "Li_r2SCAN_60_a3.5"]]


def test_a_list_or_a_range_is_a_curve():
    points = cases.parse("Xe-Cu111 PBE 60 h=3:4:5 a=3.6")
    assert [c.geometry["h"] for c in points] == [3.0, 3.25, 3.5, 3.75, 4.0] and len({c.name for c in points}) == 5
    assert len({c.structure.volume for c in points}) == 1                                    # one cell for all heights


def test_energies_of_different_pseudopotentials_are_not_combined():
    standard, other = (cases.parse(f"Al PBE 40 a=4,4.1{p}") for p in ("", " pseudo=pbe-core"))
    assert other[0].name == "Al_PBE_40_a4_pbe-core"
    records = [dict(status="converged", case=dataclasses.asdict(c)) for c in (standard[0], other[1])]
    assert P.curves(records, "a") == [] and len(P.curves(records + [dict(status="converged", case=dataclasses.asdict(other[0]))], "a")) == 1


def test_starting_moments():
    assert cases.parse("Ni PBE 80")[0].moments == {"Ni": 0.8} and cases.parse("Ni PBE 80 moments=none")[0].moments == {}
    c, = cases.parse("Ni PBE 80 moments=Ni:1.5")
    assert c.moments == {"Ni": 1.5} and len({c.name, cases.parse("Ni PBE 80")[0].name, cases.parse("Ni PBE 80 moments=none")[0].name}) == 3


@pytest.mark.parametrize("line", ["Al PBE", "Xx PBE 40", "Al PBE 40 k=4x4", "Al PBE 40 mesh=4", "Al PBE high", "Al PBE 40 h=3", "Al111x5 PBE 40 a=4,4.1 vacuum=10,12", "Ni PBE 40 moments=Fe:1"])
def test_a_wrong_case_is_refused(line):
    with pytest.raises(ValueError):
        cases.parse(line)


def curve(V, V0=100.0, B=60.0, Bp=4.5):
    """The third-order Birch-Murnaghan energy (Ry)."""
    y = (V0 / V) ** (2 / 3) - 1
    return -100 + 9 * V0 * B / RY_BOHR3_TO_GPA / 16 * (y ** 3 * Bp + y ** 2 * (6 - 4 * (y + 1)))


def record(line, energy):
    """What the properties read of a record."""
    c, = cases.parse(line)
    x = c.structure
    return dict(case=json.loads(json.dumps(dataclasses.asdict(c))), status="converged", energy_ry=energy, energies=dict(smearing=0.0), atoms=x.nat, structure=dict(lattice_bohr=x.lattice.tolist()))


def test_lattice_constant_from_records():
    V = lambda a: cases.parse(f"Si PBE 40 a={a}")[0].structure.volume                          # noqa: E731
    rs = [record(f"Si PBE 40 a={a}", curve(V(a), V0=V(5.43), B=90.0)) for a in (5.2, 5.3, 5.4, 5.5, 5.6, 5.7)]
    rs += [record("Si PBE 50 a=5.4", 0.0), record("Si PBE 40 a=5.4 k=4x4x4", 0.0), dict(status="failed")]       # other settings: not on the curve
    points, = P.curves(rs, "a")
    fit = P.lattice(points)
    assert len(points) == 6 and np.allclose([fit["a0"], fit["B0_GPa"]], [5.43, 90.0], rtol=1e-5)


def test_surface_energy_from_records():
    """E(n) = n E_bulk + 2 A gamma, through the bulk record and through the thicknesses."""
    A, gamma = 4.05 ** 2 * np.sqrt(3) / 4 * BOHR_PER_ANGSTROM ** 2, 0.9
    rs = [record("Al PBE 40", -137.0), record("Al PBE 40 k=6x6x6", 0.0), record("Al PBE 50", 0.0)]
    rs += [record(f"Al111x{n} PBE 40", -137.0 * n + 2 * A * gamma / P.J_PER_M2) for n in (3, 5, 7)]
    assert np.allclose([e for _, e, _ in P.surface_energies(rs)], gamma, atol=1e-9) and len(P.surface_energies(rs)) == 3
    (_, e, bulk), = P.thickness_fits(rs)
    assert np.isclose(e, gamma, atol=1e-8) and np.isclose(bulk, -137.0)


def test_adsorption_energy_from_records():
    h, well = [3.0, 3.4, 3.8, 4.5, 8.0], lambda h: 1e-3 * ((3.5 / h) ** 12 - 2 * (3.5 / h) ** 6)
    curve_h = [record(f"Xe-Cu111 PBE 40 h={x}", -100.0 + 2 * well(x)) for x in h]
    x, = P.adsorption(curve_h)                                                                 # no parts: against the largest height
    assert x["parts"] is None and x["energy"][-1] == 0 and 3.3 < x["minimum"][0] < 3.7
    x, = P.adsorption(curve_h + [record("Cu111r3x7 PBE 40", -80.0), record("Xe PBE 40", -10.0)])
    assert set(x["parts"]) == {"Cu111r3x7", "Xe"} and np.allclose(x["energy"], [well(y) * P.MEV for y in h])


def test_properties_are_printed():
    """Each section names what the energy is taken against."""
    ads = [record(f"Xe-Cu111 PBE 40 h={h}", e) for h, e in ((3.2, -1.0), (3.6, -1.002), (8.0, -1.0))]
    assert "h = 8 (no records of the parts)" in tables.adsorptions(ads)
    assert "Cu111r3x7 PBE 40" in tables.adsorptions(ads + [record("Cu111r3x7 PBE 40", -0.8), record("Xe PBE 40", -0.1)])
    assert "Al PBE 40 k=10x10x10" in tables.surfaces([record("Al PBE 40", -1.0), record("Al111x3 PBE 40", -2.9)])
    assert "\n" not in tables.surfaces(ads) and "\n" not in tables.lattices(ads)            # a heading alone: table() leaves the section out


def test_the_adsorption_cells():
    """Distances of the sites, inversion symmetry, and the threefold axis through the adsorbed atoms."""
    x = cases.parse("Xe-Cu111 PBE 40 h=3.6")[0].structure
    xe = x.labels.index("Xe")
    d = [(r / BOHR_PER_ANGSTROM, lab) for r, lab in neighbours(x, xe, 4.5 * BOHR_PER_ANGSTROM)]
    assert np.isclose(d[0][0], 3.6) and d[0][1] == "Cu" and [lab for r, lab in d if np.isclose(r, 3.596 * np.sqrt(1.5))] == ["Xe"] * 6
    x = cases.parse("Gr-Ni111 PBE 40 h=2.1")[0].structure
    near = [neighbours(x, i, 2.6 * BOHR_PER_ANGSTROM) for i, lab in enumerate(x.labels) if lab == "C"]
    ni = sorted(sum(lab == "Ni" and np.isclose(r / BOHR_PER_ANGSTROM, 2.1) for r, lab in n) for n in near)
    assert ni == [0, 0, 1, 1] and all([lab for r, lab in n if np.isclose(r, 3.507 / np.sqrt(6) * BOHR_PER_ANGSTROM)] == ["C"] * 3 for n in near)
    for line in ("Xe-Cu111 PBE 40", "Gr-Ni111 PBE 40"):
        x = cases.parse(line)[0].structure
        ops = Crystal(x.lattice, x.frac, x.labels, 5.0).ops
        assert len(ops) == 12 and any(np.array_equal(W, -np.eye(3)) for W, _ in ops)


def test_unequal_kinds_lower_the_symmetry():
    lat, frac = 6.0 * np.eye(3), [[0, 0, 0], [0.5, 0.5, 0.5]]
    assert len(Crystal(lat, frac, ["Fe", "Fe"], 5.0).ops) == 96 and len(Crystal(lat, frac, ["Fe", "Fe"], 5.0, kinds=["Fe1", "Fe2"]).ops) == 48


def test_the_fit_returns_the_parameters_of_its_curve():
    V = np.linspace(90, 112, 7)
    fit = bm3_fit(V, curve(V))
    assert np.allclose([fit["V0_bohr3"], fit["B0_GPa"], fit["B0_prime"], fit["E0_ry"]], [100, 60, 4.5, -100], rtol=1e-5)
    with pytest.raises(EOSError):
        bm3_fit(V, curve(V, V0=92.0))                                                          # minimum near the end of the scan
    assert not bm3_fit(V, curve(V, V0=92.0), guard=False)["v0_inner_two_thirds"]
    with pytest.raises(EOSError):
        bm3_fit(V, curve(V) + 1e-3 * np.random.default_rng(0).normal(size=len(V)))


def run(lines, out):
    assert main(["run", *lines, "--out", str(out)]) == 0


@needs_upf
def test_a_changed_pseudopotential_is_refused(tmp_path):
    (tmp_path / STANDARD).mkdir()
    (tmp_path / STANDARD / os.path.basename(UPF)).write_text(open(UPF).read() + "\n")
    with pytest.raises(PseudoError, match="sha256"):
        check_element("Al", root=str(tmp_path))
    with pytest.raises(PseudoError, match="no set"):
        check_element("Al", "none")


@needs_upf
def test_a_curve_uses_one_kernel(tmp_path):
    """The points of a curve take the kernel fitted in the first one; the energies are those of kernels fitted at each point."""
    run(["Al SCH-SI 24 a=4,4.1 k=2x2x2"], tmp_path / "curve")
    run(["Al SCH-SI 24 a=4.1 k=2x2x2"], tmp_path / "point")
    a, b = (json.load(open(tmp_path / d / "Al_SCH-SI_24_a4.1_k2x2x2.json")) for d in ("curve", "point"))
    assert a["kernel_from"] == "Al_SCH-SI_24_a4_k2x2x2" and b["kernel_from"] == "Al_SCH-SI_24_a4.1_k2x2x2"
    assert abs(a["energy_ry"] - b["energy_ry"]) < 2e-6


@needs_upf
def test_a_list_runs_to_a_table(tmp_path, capsys):
    out = tmp_path / "records"
    (tmp_path / "list").write_text("Al PBE 12 k=2x2x2 tol=1e-4\nAl no-such-functional 12\n")
    assert main(["run", "--list", str(tmp_path / "list"), "--out", str(out)]) == 1               # one of the two stops with an error, the other runs
    r = json.load(open(out / "Al_PBE_12_k2x2x2_tol0.0001.json"))
    assert r["status"] == "converged" and r["case"]["k"] == [2, 2, 2] and r["history"][-1]["residual"] < 1e-4
    assert r["pseudopotentials"]["Al"]["sha256"] and set(r["commits"]) == {"xcsb", "nonlocalxcpw", "xchole"} and np.isclose(r["energy_ry"], 2 * r["energies"]["total"])
    before = sorted((p.name, p.stat().st_mtime_ns) for p in out.iterdir())
    assert main(["run", "--list", str(tmp_path / "list"), "--out", str(out)]) == 0               # finished cases are not repeated
    assert before == sorted((p.name, p.stat().st_mtime_ns) for p in out.iterdir())
    capsys.readouterr()
    main(["table", str(out)])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and f"{r['energy_ry']:.8f}" in lines[1] and "KeyError" in lines[2]


FE = os.path.join(os.path.dirname(UPF), "Fe_ONCV_PBE-1.2.upf")


@pytest.mark.skipif(not os.path.exists(FE), reason="the pseudopotential is not in the repository")
def test_magnetic_moments(tmp_path):
    """bcc Fe: the ferromagnet lies below the unpolarized state; two sublattices with opposite starting moments keep them opposite; the start holds the moments given."""
    run(["Fe PBE 24 k=2x2x2 tol=1e-4", "Fe PBE 24 k=2x2x2 tol=1e-4 moments=none"], tmp_path)
    up, none = (json.load(open(tmp_path / f"Fe_PBE_24_k2x2x2_{n}tol0.0001.json")) for n in ("", "nospin_"))
    assert up["nspin"] == 2 and up["moment"] > 1.5 and up["absolute_moment"] >= up["moment"] and up["energy_ry"] < none["energy_ry"] - 0.01
    assert none["nspin"] == 1 and none["moment"] == 0
    a = 2.858 * BOHR_PER_ANGSTROM
    cell = Crystal(a * np.eye(3), [[0, 0, 0], [0.5] * 3], ["Fe", "Fe"], 12.0, (2, 2, 2), kinds=["Fe1", "Fe2"])
    s = System(cell, {"Fe": Pseudo(FE)}, lambda c: functional("PBE", c), nspin=2, moments=[2.0, -3.0])
    share = cell.w * s.rho_atoms.sum() / s.nel                                                # the file's atomic density holds 99.7 % of the electrons
    assert abs(share - 1) < 5e-3 and np.isclose(cell.w * s.m_atoms.sum(), -share, atol=1e-8)
    s = System(cell, {"Fe": Pseudo(FE)}, lambda c: functional("PBE", c), nspin=2, moments=[3.0, -3.0])
    m = np.subtract(*[f["rho"] for f in scf(s, tol=1e-4, log=lambda x: None)["fields"]])
    assert abs(cell.w * m.sum()) < 1e-2 and cell.w * np.abs(m).sum() > 1.0
    with pytest.raises(ValueError):
        System(cell, {"Fe": Pseudo(FE)}, lambda c: functional("PBE", c), moments=[3.0, -3.0])


MPIEXEC = shutil.which("mpiexec", path=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))


@pytest.mark.skipif(MPIEXEC is None or "SLURM_JOB_ID" in os.environ, reason="no mpiexec, or a Slurm job")
def test_an_error_on_one_rank_ends_all(tmp_path):
    """The failing rank writes the record of the error; the launch ends instead of waiting for it; the same command then has nothing left to do."""
    script = tmp_path / "fail.py"

    def launch():
        return subprocess.run([MPIEXEC, "-n", "2", sys.executable, str(script)], capture_output=True, text=True, timeout=300,
                              env=dict(os.environ, OMP_NUM_THREADS="1", PYTHONPATH=os.pathsep.join(sys.path)))
    script.write_text("import sys\nfrom xcsb.bench import run\nfrom nonlocalxcpw import parallel\nsolve = run.solve\n"
                      "def broken(case, xp, log, kernel, comm, grid):\n    if comm.rank == 1:\n        raise ValueError('rank 1 stops')\n    comm.total(__import__('numpy').ones(3))\n"
                      "run.solve = broken\nfrom xcsb.bench import cases\n"
                      f"print(run.run([cases.parse('Al PBE 12')], {str(tmp_path / 'out')!r}, mpi=True))\n")
    assert launch().returncode != 0
    assert "rank 1 stops" in json.load(open(tmp_path / "out" / "Al_PBE_12.json"))["error"]
    again = launch()
    assert again.returncode == 0 and "has a record" in again.stdout


@needs_upf
def test_a_fixed_moment_and_its_table(tmp_path):
    """The slope dE/dM of the record is the difference quotient of the energies; the table finds the moment of zero slope."""
    run([f"Al PBE 12 a=4 k=2x2x2 moments=Al:0.5 smearing=0.05 tol=1e-7 fixed={m}" for m in (0.2, 0.3, 0.4)], tmp_path)
    r = [json.load(open(tmp_path / f)) for f in sorted(os.listdir(tmp_path)) if f.endswith(".json")]
    assert [round(x["moment"], 6) for x in r] == [0.2, 0.3, 0.4]
    assert r[1]["slope_mha"] == pytest.approx(500 * (r[2]["energy_ry"] - r[0]["energy_ry"]) / 0.2, rel=0.02)
    (_, m, s, zero), = P.magnetizations([x | dict(slope_mha=v) for x, v in zip(r, (-2.0, -1.0, 1.0))])
    assert zero == pytest.approx(0.35) and "dE/dM" in tables.table([tmp_path])

"""The benchmark layer: cases as text, the fit of an energy curve, the pseudopotential checks, and a run of a list from the command line to the table."""
import json
import os

import numpy as np
import pytest

from xcsb.__main__ import main
from xcsb.bench import cases
from xcsb.bench.eos import RY_BOHR3_TO_GPA, EOSError, bm3_fit
from xcsb.pseudo import PseudoError, check_element

UPF = os.path.join(os.path.dirname(__file__), "..", "pseudo", "sg15-1.2", "Al_ONCV_PBE-1.2.upf")
needs_upf = pytest.mark.skipif(not os.path.exists(UPF), reason="the pseudopotential is not in the repository")


def test_a_case_is_one_line(tmp_path):
    c = cases.parse("Al SCH-SI 100")
    assert (c.name, c.a, c.k) == ("Al_SCH-SI_100", 4.05, (10, 10, 10))
    d = cases.parse("Al SCH-SI 100 a=4.1 k=12x12x12 tol=1e-7")
    assert (d.a, d.k, d.tol) == (4.1, (12, 12, 12), 1e-7) and d.name != c.name
    assert cases.parse("Al SCH-SI 100 a=4.05 k=10x10x10") == c                               # the defaults written out are the same case
    assert np.isclose(d.structure.volume / c.structure.volume, (4.1 / 4.05) ** 3)
    (tmp_path / "list").write_text("# a comment\nAl PBE 40\n\nLi r2SCAN 60  # another\n")
    assert [x.name for x in cases.read_list(tmp_path / "list")] == ["Al_PBE_40", "Li_r2SCAN_60"]


@pytest.mark.parametrize("line", ["Al PBE", "Xx PBE 40", "Al PBE 40 k=4x4", "Al PBE 40 mesh=4", "Al PBE high"])
def test_a_wrong_case_is_refused(line):
    with pytest.raises(ValueError):
        cases.parse(line)


def curve(V, V0=100.0, B=60.0, Bp=4.5):
    """The third-order Birch-Murnaghan energy (Ry)."""
    y = (V0 / V) ** (2 / 3) - 1
    return -100 + 9 * V0 * B / RY_BOHR3_TO_GPA / 16 * (y ** 3 * Bp + y ** 2 * (6 - 4 * (y + 1)))


def test_the_fit_returns_the_parameters_of_its_curve():
    V = np.linspace(90, 112, 7)
    fit = bm3_fit(V, curve(V))
    assert np.allclose([fit["V0_bohr3"], fit["B0_GPa"], fit["B0_prime"], fit["E0_ry"]], [100, 60, 4.5, -100], rtol=1e-5)
    with pytest.raises(EOSError):
        bm3_fit(V, curve(V, V0=92.0))                                                          # minimum near the end of the scan
    assert not bm3_fit(V, curve(V, V0=92.0), guard=False)["v0_inner_two_thirds"]
    with pytest.raises(EOSError):
        bm3_fit(V, curve(V) + 1e-3 * np.random.default_rng(0).normal(size=len(V)))


@needs_upf
def test_a_changed_pseudopotential_is_refused(tmp_path):
    (tmp_path / os.path.basename(UPF)).write_text(open(UPF).read() + "\n")
    with pytest.raises(PseudoError):
        check_element("Al", str(tmp_path))


@needs_upf
def test_a_list_runs_to_a_table(tmp_path, capsys):
    out = tmp_path / "records"
    (tmp_path / "list").write_text("Al PBE 12 k=2x2x2 tol=1e-4\nAl no-such-functional 12\n")
    assert main(["run", "--list", str(tmp_path / "list"), "--out", str(out)]) == 1               # one of the two stops with an error, the other runs
    r = json.load(open(out / "Al_PBE_12_k2x2x2_tol0.0001.json"))
    assert r["status"] == "converged" and r["case"]["k"] == [2, 2, 2] and r["history"][-1]["residual"] < 1e-4
    assert r["pseudopotentials"]["Al"]["sha256"] and set(r["commits"]) == {"xcsb", "xchole"} and np.isclose(r["energy_ry"], 2 * r["energies"]["total"])
    before = sorted((p.name, p.stat().st_mtime_ns) for p in out.iterdir())
    assert main(["run", "--list", str(tmp_path / "list"), "--out", str(out)]) == 0               # finished cases are not repeated
    assert before == sorted((p.name, p.stat().st_mtime_ns) for p in out.iterdir())
    capsys.readouterr()
    main(["table", str(out)])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and f"{r['energy_ry']:.8f}" in lines[1] and "KeyError" in lines[2]

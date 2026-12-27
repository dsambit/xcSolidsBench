"""Several processes on one calculation (planewave/parallel.py): the rules that share the work, and runs under MPI against one process."""
import json
import os
import shutil
import subprocess
import sys

import pytest

from xcsb.planewave.parallel import process_grid, share

HERE = os.path.dirname(os.path.abspath(__file__))
MPIEXEC = shutil.which("mpiexec", path=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
needs_mpi = pytest.mark.skipif(MPIEXEC is None or "SLURM_JOB_ID" in os.environ, reason="no mpiexec (in a Slurm job: job_planewave.sh runs the cases)")


def launch(n, *command):
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONPATH=os.pathsep.join([os.path.join(HERE, "..", "src")] + sys.path))
    return subprocess.run([MPIEXEC, "-n", str(n), sys.executable, *command], capture_output=True, text=True, timeout=300, env=env)


def test_the_process_grid():
    """States first; the ranks of a group share bands where the states run out or divide badly."""
    assert [process_grid(n, 14) for n in (1, 2, 4)] == [(1, 1), (2, 1), (4, 1)]
    assert process_grid(4, 1) == (1, 4) and process_grid(4, 2) == (2, 2) and process_grid(3, 2) == (1, 3)
    assert process_grid(8, 5) == (4, 2)


def test_the_states_are_shared_by_their_cost():
    parts = share([5, 1, 1, 1, 1, 1], 2)
    assert sorted(sum(parts, [])) == list(range(6)) and [0] in parts
    assert sorted(len(x) for x in share([10.0] * 14, 4)) == [3, 3, 4, 4]


@needs_mpi
def test_several_processes_give_the_result_of_one():
    r = launch(4, os.path.join(HERE, "parallel_cases.py"))
    assert r.returncode == 0 and r.stdout.count("all passed") == 4, r.stdout[-3000:] + r.stderr[-3000:]


@needs_mpi
def test_an_error_on_one_rank_ends_all(tmp_path):
    """The failing rank writes the record of the error; the launch ends instead of waiting for it; the same command then has nothing left to do."""
    script = tmp_path / "fail.py"
    script.write_text("import sys\nfrom xcsb.bench import run\nfrom xcsb.planewave import parallel\nsolve = run.solve\n"
                      "def broken(case, xp, log, kernel, comm, grid):\n    if comm.rank == 1:\n        raise ValueError('rank 1 stops')\n    comm.total(__import__('numpy').ones(3))\n"
                      "run.solve = broken\nfrom xcsb.bench import cases\n"
                      f"print(run.run([cases.parse('Al PBE 12')], {str(tmp_path / 'out')!r}, mpi=True))\n")
    assert launch(2, str(script)).returncode != 0
    assert "rank 1 stops" in json.load(open(tmp_path / "out" / "Al_PBE_12.json"))["error"]
    again = launch(2, str(script))
    assert again.returncode == 0 and "has a record" in again.stdout

"""xcSolidsBench on the command line.

    python -m xcsb run "Al SCH-SI 100" ["Al111x5 r2SCAN 80 k=12x12x1" ...] --out DIR [--gpu]
    python -m xcsb run --list FILE --out DIR [--gpu]          FILE: one case per line
    srun -n 4 python -m xcsb run --list FILE --out DIR --gpu --mpi [--grid 2x2]
                                                              every case shared by 4 processes, one GPU each: 2 groups of k-points and spins, 2 ranks per group
    python -m xcsb run "Al SCH-SI 100 a=3.9:4.2:7" --out DIR  a curve: lattice constant and bulk modulus
    python -m xcsb table DIR [DIR ...]                        the records in the folders and the properties made of them"""
import argparse
import sys

from .bench import cases


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m xcsb", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, epilog=cases.__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", description=cases.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, epilog="systems: " + ", ".join(cases.SYSTEMS))
    r.add_argument("cases", nargs="*", metavar="CASE")
    r.add_argument("--list", metavar="FILE")
    r.add_argument("--out", required=True)
    r.add_argument("--gpu", action="store_true")
    r.add_argument("--mpi", action="store_true")
    r.add_argument("--grid", metavar="GROUPSxRANKS", type=lambda t: tuple(int(n) for n in t.split("x")))
    t = sub.add_parser("table")
    t.add_argument("folders", nargs="+", metavar="DIR")
    a = p.parse_args(argv)
    if a.command == "table":
        from .bench.tables import table
        print(table(a.folders))
        return 0
    todo = [cases.parse(c) for c in a.cases] + (cases.read_list(a.list) if a.list else [])
    if not todo:
        p.error("no cases")
    from .bench.run import run
    failed = run(todo, a.out, a.gpu, a.mpi, a.grid)
    if failed:
        print("failed: " + ", ".join(failed), file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

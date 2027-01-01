"""xcSolidsBench on the command line.

    python -m xcsb run "Al SCH-SI 100" ["Al111x5 r2SCAN 80 k=12x12x1" ...] --out DIR [--gpu]
    python -m xcsb run --list FILE --out DIR [--gpu]          FILE: one case per line
    srun -n 4 python -m xcsb run --list FILE --out DIR --gpu --mpi [--grid 2x2]
                                                              every case shared by 4 processes, one GPU each: 2 groups of k-points and spins, 2 ranks per group
    python -m xcsb run "Al SCH-SI 100 a=3.9:4.2:7" --out DIR  a curve: lattice constant and bulk modulus
    python -m xcsb table DIR [DIR ...]                        the records in the folders and the properties made of them
    python -m xcsb set LC20 --functional PBE --out DIR [--gpu]              all cases of a set that have no record yet (sets: bench/sets.py); several processes can share
                                                              the work, each line is taken by one; --only Li Cu: some solids; --print: the lines instead of the runs
    python -m xcsb set LC20 --table DIR [DIR ...] [--functional PBE]        every solid against its reference, and the mean errors"""
import argparse
import dataclasses
import sys

from .bench import cases, sets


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
    u = sub.add_parser("set", description=sets.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, epilog=sets.Settings.__doc__)
    u.add_argument("name", choices=sets.SETS)
    u.add_argument("--functional", nargs="+", default=[])
    u.add_argument("--only", nargs="+", default=[], metavar="SOLID")
    u.add_argument("--out", metavar="DIR")
    u.add_argument("--table", nargs="+", metavar="DIR")
    u.add_argument("--print", action="store_true")
    u.add_argument("--gpu", action="store_true")
    u.add_argument("--mpi", action="store_true")
    u.add_argument("--grid", metavar="GROUPSxRANKS", type=lambda t: tuple(int(n) for n in t.split("x")))
    for x in dataclasses.fields(sets.Settings):
        u.add_argument(f"--{x.name}", type=int if x.name == "points" else str if x.name == "pseudo" else float)
    a = p.parse_args(argv)
    if a.command == "set":
        settings = sets.settings_of(a)
        if a.table:
            print(sets.table(a.name, a.table, a.functional, settings))
            return 0
        if not a.functional or not (a.out or a.print):
            p.error("set: give --functional and --out, or --table")
        todo = [line for f in a.functional for line in sets.lines(a.name, f, settings, a.only)]
        if a.print:
            print("\n".join(" ".join(c.name for c in line) for line in todo))
            return 0
        return _run(todo, a)
    if a.command == "table":
        from .bench.tables import table
        print(table(a.folders))
        return 0
    todo = [cases.parse(c) for c in a.cases] + (cases.read_list(a.list) if a.list else [])
    if not todo:
        p.error("no cases")
    return _run(todo, a)


def _run(todo, a):
    from .bench.run import run
    failed = run(todo, a.out, a.gpu, a.mpi, a.grid)
    if failed:
        print("failed: " + ", ".join(failed), file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

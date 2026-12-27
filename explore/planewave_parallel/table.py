"""Scaling tables in markdown from the records of runs with GRIDS=...: python explore/planewave_parallel/table.py RUN [RUN ...] (records in RUN/records_<grid>).
Times are means per SCF step without the first one, which also compiles; efficiency = time on one GPU / (GPUs x time)."""
import collections
import glob
import json
import sys

COLUMNS = ("GPUs = groups x ranks", "step s", "efficiency", "eigen", "fields", "xc", "mixing", "bands' exchange s, GB", "others' s, GB", "first step s", "run s", "GB per GPU", "steps", "E Ry",
           "full residual")


def row(r, one):
    later, p = r["history"][1:], r["processes"]
    mean = lambda k: sum(h.get(k, 0) for h in later) / len(later)                                                                    # noqa: E731
    n, step = p["groups"] * p["ranks_per_group"], mean("seconds")
    return (f"{n} = {p['groups']}x{p['ranks_per_group']}", f"{step:.3f}", f"{one / (n * step):.2f}" if one else "", *(f"{mean('seconds_' + k):.3f}" for k in ("eigen", "fields", "xc", "mixing")),
            f"{mean('seconds_bands'):.3f}, {mean('bytes_bands') / 1e9:.3f}", f"{mean('seconds_world'):.3f}, {mean('bytes_world') / 1e9:.3f}", f"{r['history'][0]['seconds']:.1f}",
            f"{r['seconds']:.1f}", f"{r['memory_gb']:.1f}", f"{r['iterations']}{'' if r['status'] == 'converged' else ' (not converged)'}", f"{r['energy_ry']:.9f}", f"{r['full_residual']:.1e}"), step


for run in sys.argv[1:]:
    cases = collections.defaultdict(list)
    for path in sorted(glob.glob(f"{run}/records_*/*.json")):
        r = json.load(open(path))
        name = path.split("/")[-1][:-5]
        if r["status"] == "failed":
            print(f"failed: {path}: {r['error'].strip().splitlines()[-1][:200]}")
        else:
            cases[name].append(r)
    for name, records in cases.items():
        size = lambda r: (r["processes"]["groups"] * r["processes"]["ranks_per_group"], r["processes"]["ranks_per_group"])                 # noqa: E731
        print(f"\n{run.rstrip('/').split('/')[-1]}, {name}\n\n| " + " | ".join(COLUMNS) + " |\n|" + "---|" * len(COLUMNS))
        one = None
        for r in sorted(records, key=size):
            cells, step = row(r, one)
            if size(r) == (1, 1):
                one = step
                cells = cells[:2] + ("1.00",) + cells[3:]
            print("| " + " | ".join(cells) + " |")

"""The training term on iron at production settings, solved as a fit solves it (xchole.trainval evaluate.nonmolecular): its error, the part of metaVV10, times.

    python fe_term.py POINT OUT_DIR"""
import json
import sys
import time

from xchole.metavv10 import curve
from xchole.trainval import datasets
from xchole.trainval.evaluate import nonmolecular
from xchole.trainval.functional import get_adapter

name, out = sys.argv[1:]
ad = get_adapter("SCH-SI")
table = datasets.table("refit", "refit")
term = next(t for t in table.terms if t.name == "fe_slope")
t0 = time.time()
s = nonmolecular.run_set(ad, ad.point(name), [table.system_map[k] for k, _ in term.stoichiometry], out).systems()
v = {what: 1e3 * sum(c * f(s[k]) for k, c in term.stoichiometry) for what, f in (("slope", lambda x: x.energy), ("metaVV10", lambda x: float(curve.at(x.metavv10, 11.35)[0])))}
print(json.dumps(dict(point=name, seconds=round(time.time() - t0, 1), target=1e3 * term.reference.resolve().value, **v, exc={k: x.exc for k, x in s.items()})), flush=True)

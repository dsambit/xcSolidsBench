"""The first exchange-correlation call of a run, by parts: python explore/planewave_profile/startup.py [--gpu] [--functional SCH-SI]. JAX's own events
(tracing, lowering, loading from the shared cache, compiling) are listed below the wall times."""
import argparse
import time

import numpy as np

t = [time.perf_counter()]


def lap(name):
    t.append(time.perf_counter())
    print(f"{name:44s} {t[-1] - t[-2]:7.2f} s", flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--gpu", action="store_true"); ap.add_argument("--functional", default="SCH-SI")
a = ap.parse_args()
from jax import monitoring  # noqa: E402
events = {}
monitoring.register_event_duration_secs_listener(lambda k, d, **kw: events.setdefault((k, kw.get("fun_name", "")), []).append(d))
from xcsb.planewave import device  # noqa: E402
from xcsb.planewave.crystal import Crystal  # noqa: E402
import xchole.planewave  # noqa: E402, F401
from xcsb.planewave.functionals import functional  # noqa: E402
from xcsb.planewave.solver import System  # noqa: E402
lap("imports")
xp = device.array_module(a.gpu)
cell = Crystal(20 * np.eye(3), np.zeros((0, 3)), [], 20.0, symmetry=False, xp=xp)
xp.zeros(1)
lap("cell, device")
f = functional(a.functional, cell)
lap("functional object")
s = System(cell, {}, lambda c: f, nbnd=2)
lap("System")
sp = s.fields(np.ones((1, 1, 2)))
s.now(); lap("fields, first")
s.fields(np.ones((1, 1, 2)))
s.now(); lap("fields, second")
if hasattr(f, "filter"):
    f.filter.forward(sp[0]["rho"])
    s.now(); lap("density filter, first")
    inner = f.energy
    f.energy = lambda *x: (s.now(), lap("inputs of the model"), inner(*x), s.now(), lap("model, energy and derivatives"))[2]
s.xc(sp)
s.now(); lap("rest of the first call")
s.xc(sp)
s.now(); lap("rest of the second call")
for k, v in sorted(events.items(), key=lambda x: -sum(x[1]))[:16]:
    print(f"{k[0]:62s} {k[1]:16s} n {len(v):2d} {sum(v):7.2f} s")

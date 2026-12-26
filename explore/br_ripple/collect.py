"""Condense run directories into one small JSON for the note:  python collect.py OUT.json ROOT [ROOT ...]"""
import glob
import json
import os
import sys

import numpy as np

out = {}
for root in sys.argv[2:]:
    for p in sorted(glob.glob(root + "/*/record.json")):
        r = json.load(open(p))
        key = os.path.basename(os.path.dirname(p))
        name = r["functional"]["name"]
        ph = r["phases"].get(name)
        if not ph or r["status"] == "running":
            continue
        h = ph["history"]
        d = {"system": r["system"], "functional": name, "ecut": r["case"]["ecutwfc"], "mixer": r.get("mixer", "broyden"), "status": r["status"],
             "iterations": len(h), "commit": r["provenance"].get("xcsb_commit"), "root": os.path.basename(os.path.normpath(root)),
             "etot": [x["etot_ry"] for x in h], "dr2": [x["dr2"] for x in h], "l1": [x.get("residual_l1") for x in h], "l2": [x.get("residual_l2") for x in h],
             "v_min": [x["v_min"] for x in h], "v_max": [x["v_max"] for x in h], "spectrum": h[-1]["spectrum"],
             "neg": max(x["negative_charge"] for x in h)}
        q = os.path.dirname(p) + "/profile.npz"
        if os.path.exists(q) and "111" in r["system"]:
            z = np.load(q)
            d["c"] = float(z["lattice"][2, 2]); d["shells"] = z["shell_edges"].tolist()
            for f in ("rho_plane", "v_plane", "v_line"):
                d[f] = np.round(z[f"{name}_{f}"], 6).tolist()
        out[key] = d
json.dump(out, open(sys.argv[1], "w"))
print(len(out), "runs")
for k, d in out.items():
    print(f"{k:34s} {d['status']:14s} {d['iterations']:3d} E {d['etot'][-1]:.6f} spread(last 10) {np.ptp(d['etot'][-10:]):.1e} L1 {d['l1'][-1] if d['l1'][-1] is not None else float('nan'):.1e} "
          f"v [{d['v_min'][-1]:.1f}, {d['v_max'][-1]:.1f}] top shells {sum(d['spectrum'][16:]):.2e}")

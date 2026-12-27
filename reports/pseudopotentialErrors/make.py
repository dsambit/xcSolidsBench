"""Tables (tab_*.tex) and figures (fig_*.pdf) of note.tex from data.json (collect.py).    python make.py"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
D = json.loads((HERE / "data.json").read_text())
OURS, SG15 = D["ours"], D["sg15"]
ATOMS = [n for n in OURS if "r2scan" in OURS[n]]
TEX = {"3s2": "$3s^2$", "3s1 3p2": "$3s^1 3p^2$", "M=1": "$M=1$", "3s1 3p2 M=3": "$3s^1 3p^2$, $M=3$", "3s1": "$3s^1$", "3s1 M=1": "$3s^1$, $M=1$",
       "3s2 3p1": "$3s^2 3p^1$", "3s1 3p3": "$3s^1 3p^3$", "M=2": "$M=2$", "M=4": "$M=4$", "2s2 2p3": "$2s^2 2p^3$", "2s1 2p5": "$2s^1 2p^5$",
       "3d7 4s1": "$3d^7 4s^1$", "3d6 4s1": "$3d^6 4s^1$", "3d9 4s1": "$3d^9 4s^1$", "3d8 4s1": "$3d^8 4s^1$", "1s0.5": "$1s^{0.5}$", "1s1": "$1s^1$"}
CASES = ["no core", "rho core", "rho + tau core", "PseudoDojo rho core", "exact core"]
HEAD = r"no core & $\rho$ core & $\rho+\tau$ core & PseudoDojo & exact core & SG15"


def num(x, f=".0f"):
    s = format(x, f)
    return "$0$" if float(s) == 0 and f == ".0f" else f"${s}$"


def write(name, columns, head, rows):
    (HERE / f"tab_{name}.tex").write_text("\\begin{tabular}{" + columns + "}\n\\toprule\n" + head + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def of_sg15(name, state, key):
    s = SG15.get({"Fe-sp": "Fe", "Ni-sp": "Ni", "Al": None, "Al-sp": "Al"}.get(name, name))          # SG15 Al has 11 valence electrons, as Al-sp
    return s and s["r2scan"][state]["SG15"][key]


def error_table(key):
    rows = []
    for i, n in enumerate(ATOMS):
        for j, (st, e) in enumerate(OURS[n]["r2scan"].items()):
            v = [num(e[c][key]) if c in e else "--" for c in CASES]
            s = of_sg15(n, st, key)
            v[2] = r"\textbf{" + v[2].replace("$-", r"$\boldsymbol{-}$").strip("$") + "}" if v[2][1] != "-" else r"$\mathbf{" + v[2].strip("$") + "}$"
            rows.append(("\\addlinespace\n" if i and not j else "") + " & ".join([n if not j else "", TEX[st], num(e["all-electron"][key]), *v, "--" if s is None else num(s)]) + r" \\")
    write(key, "llrrrrrrr", "atom & state & all-electron & " + HEAD, rows)


error_table("beyond")
error_table("nonlinear")
write("files", "lrrrrll", r"file & electrons & $E_{\rm cut}$ (Ha) & $r_c$ (bohr) & $r_m$ (bohr) & core shells in the model & changed input",
      [" & ".join([n, f"{v['z']:.0f}", f"{v['e_cut']:.0f}", f"{v['r_c'][0]:.2f}--{v['r_c'][1]:.2f}", f"{v['r_m']:.2f}" if "r_m" in v else "--",
                   " ".join(v.get("core_shells", [])) or "none", ", ".join(f"{'spdf'[int(l)]} projector {e:g} Ha" for l, e in v["debl"].items()) or "--"]) + r" \\"
       for n, v in OURS.items()])
rows = []
for n, v in OURS.items():
    x = v["excitations"]
    for j, e in enumerate(x["no core"]):
        rows.append(" & ".join([n if not j else "", TEX[e["state"]], num(e["ae_ev"], ".3f")] + [num(x[c][j]["error_mev"], ".1f") if c in x else "--" for c in (CASES[0], CASES[2], CASES[3])]) + r" \\")
write("pbe", "llrrrr", r"atom & state & energy (eV) & no core & $\rho+\tau$ core & PseudoDojo", rows)
write("scattering", "lrrrrl", r"file & $l=0$ & $l=1$ & $l=2$ & $l=3$ & ghost flag",
      [" & ".join([n] + ["/".join(f"{x:.2f}" for x in v["log_derivatives"][l]) for l in "0123"] +
                  ["; ".join(f"{'spdf'[g['l']]}, {g['energy']:.1f} Ha" for g in v["ghosts"]) or "none"]) + r" \\" for n, v in OURS.items()])


def power(x):
    m, e = f"{x:.0e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


write("grid", "lrrrrr", r"file & $4E_{\rm cut}$ (Ha) & core $\rho$ & core $\tau$ & valence $\rho$ & valence $\tau$",
      [" & ".join([n, f"{4 * OURS[n]['e_cut']:.0f}"] + [power(OURS[n]["band_limit"][k]) for k in ("core rho", "core tau", "valence rho", "valence tau")]) + r" \\" for n in ATOMS])

plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888", "legend.frameon": False,
                     "axes.titlesize": 9, "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42})
MARK = {"no core": ("#257de0", "o", "no core"), "rho core": ("#f47230", "s", r"$\rho$ core"), "rho + tau core": ("#00b894", "D", r"$\rho+\tau$ core")}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 4.0))
for a, names, title in zip(ax, (["Al", "Mg", "Si"], ["O", "Al-sp", "Fe-sp", "Ni-sp"]), ("core shells close to the valence", "compact core shells")):
    y, ticks = 0.0, []
    for n in names:
        for st, e in OURS[n]["r2scan"].items():
            ticks.append((y, f"{n}  {TEX[st]}"))
            for dy, (c, (col, m, lab)) in zip((-0.2, 0, 0.2), MARK.items()):
                a.plot(e[c]["beyond"], y + dy, m, color=col, ms=5, mec="white", mew=0.5, label=lab if y == 0 else None)
            y += 1
        y += 0.5
    a.axvline(0, color="#666666", lw=0.8)
    a.set_yticks([t for t, _ in ticks], [s for _, s in ticks]); a.invert_yaxis(); a.grid(axis="y", visible=False)
    a.set_xlim(-600, 600); a.set_xlabel("error added by r$^2$SCAN (meV)"); a.set_title(title)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3)
fig.savefig(HERE / "fig_errors.pdf")

R = {k: np.array(v) for k, v in OURS["Al"]["radial"].items()}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
for a, q, top, unit in zip(ax, ("rho", "tau"), (0.16, 0.16), (r"$\rho$ (bohr$^{-3}$)", r"$\tau$ (Ha bohr$^{-3}$)")):
    a.plot(R["r"], R[f"ae_core_{q}"], color="#191919", lw=1.4, ls="--", label="all-electron core")
    a.plot(R["r"], R[f"core_{q}"], color="#00b894", lw=2, label="model core")
    a.plot(R["r"], R[f"valence_{q}"], color="#257de0", lw=2, label="pseudo valence")
    a.axvline(OURS["Al"]["r_m"], color="#999999", lw=0.8); a.text(OURS["Al"]["r_m"] + 0.05, 0.93 * top, "$r_m$", color="#555555")
    a.set_ylim(0, top); a.set_xlim(0, 4); a.set_xlabel("$r$ (bohr)"); a.set_ylabel(unit)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3)
fig.savefig(HERE / "fig_core.pdf")
print({q: (round(float(R[f'core_{q}'].max()), 3), round(float(R[f'valence_{q}'].max()), 3)) for q in ("rho", "tau")})
for n in ATOMS:
    print(n, {c: round(max(abs(e[c]["beyond"]) for e in OURS[n]["r2scan"].values() if c in e)) for c in CASES if any(c in e for e in OURS[n]["r2scan"].values())},
          "nonlinear", {c: round(max(abs(e[c]["nonlinear"]) for e in OURS[n]["r2scan"].values() if c in e)) for c in CASES if any(c in e for e in OURS[n]["r2scan"].values())})

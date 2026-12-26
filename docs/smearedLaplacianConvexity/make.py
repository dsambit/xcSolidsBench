"""Figures and tables of the note from data/ (gas.py, planar.py, atoms.py, strength.py, box.py, ordinary.py in explore/smeared_convexity).    python make.py"""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

G, P, A, T, B = (json.load(open(f"data/{n}.json")) for n in ("gas", "planar", "atoms", "strength", "box"))
BLUE, GREEN, ORANGE, GRAY, INK = "#257de0", "#00b894", "#f47230", "#8a8a8a", "#191919"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888", "lines.linewidth": 1.8,
                     "legend.frameon": False, "axes.titlesize": 9, "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "pdf.fonttype": 42})


def save(fig, name):
    fig.tight_layout(); fig.savefig(name + ".pdf"); plt.close(fig)


def table(name, spec, head, rows):
    open(name + ".tex", "w").write("\\begin{tabular}{" + spec + "}\n\\toprule\n" + head + " \\\\\n\\midrule\n" + " \\\\\n".join(rows) + " \\\\\n\\bottomrule\n\\end{tabular}\n")


# 1: response of the gas; short waves
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.6))
x = np.linspace(0, 8, 400)
for c, col in ((3.0, GRAY), (1.5, GREEN), (1.0, INK)):
    y = x ** 2 / 4 / c
    ax[0].plot(x, (1 + y / 3) * np.exp(-y), color=col, label=f"$c={c:g}$")
ax[0].set_xlabel("$k/k_F$"); ax[0].set_ylabel("$N(k)$"); ax[0].legend(); ax[0].set_title("uniform gas"); ax[0].set_ylim(0, 1.05); ax[0].set_xlim(0, 8)
r = P["short_waves"]; k = [q["k"] for q in r]
ax[1].plot(k, [q["smeared"] for q in r], "o-", ms=4, color=GREEN, label="smeared")
ax[1].plot(k, [q["point"] for q in r], "o-", ms=4, color=ORANGE, label="point Laplacian")
ax[1].set_xlim(0, 60); ax[1].set_ylim(-3, 0.1); ax[1].set_xlabel("wave number $k$ (bohr$^{-1}$)"); ax[1].set_ylabel("XC part / kinetic part")
ax[1].set_title("planar density"); ax[1].legend(loc="lower right")
save(fig, "fig_waves")

# 2: potential against the strength of the gradient term
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6))
for a, at, xl, yl in ((ax[0], "N min.", (0, 3), (-3.2, 0)), (ax[1], "Ne", (0, 2.5), (-6, 0))):
    d = T["atoms"][at]; R = np.array(d["r"])
    for nu, col in ((1.0, ORANGE), (0.1, GREEN), (0.0, INK)):
        a.plot(R, d["rows"][f"1.5_{nu}"]["v"], color=col, label=rf"$\nu={nu:g}$", lw=1.6, ls="--" if nu == 0 else "-")
    a.set_xlim(*xl); a.set_ylim(*yl); a.set_xlabel("$r$ (bohr)"); a.set_title({"N min.": "N, minority spin", "Ne": "Ne"}[at])
ax[0].set_ylabel("$v_x$ (Ha)"); ax[0].legend(loc="lower right")
nus = T["nus"]
END = {}
for at, col in (("N min.", BLUE), ("P min.", GRAY), ("Ar", GREEN), ("Ne", INK), ("H", ORANGE)):
    y = [T["atoms"][at]["rows"][f"1.5_{n}"]["tv"] - T["atoms"][at]["rows"][f"1.5_{n}"]["net"] for n in nus]
    ax[2].plot(nus, y, "o-", ms=3.5, color=col, label=at)
ax[2].set_xlim(0, 0.52); ax[2].set_ylim(0, 1.8); ax[2].set_xlabel(r"$\nu$"); ax[2].set_ylabel("excess variation of $v_x$ (Ha)"); ax[2].legend(loc="upper left"); ax[2].set_title("roughness")
save(fig, "fig_strength")

# 3: box
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.6))
for kind, col, lab in (("none", GRAY, "without the Laplacian term"), ("gauss", GREEN, "smeared"), ("point", ORANGE, "point Laplacian")):
    q = sorted((b["k_max"], b["eig"]) for b in B if b["task"] == "basis" and b["kind"] == kind)
    ax[0].plot(*zip(*q), "o-", ms=4, color=col, label=lab)
ax[0].axhline(0, color="#444444", lw=0.9, ls="--"); ax[0].set_ylim(-5.4, 1.4); ax[0].set_xlabel("largest wave number in the basis (bohr$^{-1}$)"); ax[0].set_ylabel("lowest triplet eigenvalue (Ha)"); ax[0].legend(loc="lower left")
for ch, col, lab in (("S", BLUE, "singlet"), ("T", GREEN, "triplet")):
    q = sorted((b["g"], b["exact"], b["bound"]) for b in B if b["task"] == "bound" and b["ch"] == ch)
    g, e, l = zip(*q)
    ax[1].plot(g, e, "o-", ms=4, color=col, label=f"{lab}, exact"); ax[1].plot(g, l, "o--", ms=4, color=col, mfc="white", label=f"{lab}, lower bound")
ax[1].axhline(0, color="#444444", lw=0.9, ls="--"); ax[1].set_xlabel("$G$"); ax[1].set_ylabel("lowest eigenvalue (Ha)"); ax[1].legend(fontsize=7.5, loc="lower left"); ax[1].set_ylim(-0.42, 0.56)
save(fig, "fig_box")

c = {q["c"]: q for q in G["curvature"]}; d = {q["c"]: q for q in G["damping"]}
table("tab_gas", "lrrrrrr", r"$c$ & $N(k_F)$ & $N(2k_F)$ & $N(3k_F)$ & $N(4k_F)$ & largest $\rho k_F^2h_L$ & at $k/k_F$",
      [f"{q:g} & " + " & ".join(f"{d[q][f'N{m}']:.2f}" for m in (1, 2, 3, 4)) + f" & {c[q]['rho_kF2_hL']:.3f} & {c[q]['k_over_kF']:.2f}" for q in (1.0, 1.5, 2.0, 3.0)])
rows = []
for q in (1.0, 1.5, 3.0):
    s = [b for b in G["limits"] if b["c"] == q]
    rows.append(f"$F''(0)$ below, $c={q:g}$ & " + " & ".join(f"{b['F2_triplet']:.1f} ({b['F2_singlet']:.1f})" for b in s))
s = [b for b in G["limits"] if b["c"] == 1.5]
rows.append("$F'(0)$, $c=1.5$ & " + " & ".join(f"${b['F1_triplet'][0]:.0f}$ to ${b['F1_triplet'][1]:.1f}$" for b in s))
table("tab_limits", "lrrrrr", r"$r_s$ & 1 & 2 & 3 & 4 & 5", rows)
table("tab_short", "lrrrrrrr", "$k$ (bohr$^{-1}$) & " + " & ".join(f"{q['k']:.1f}" for q in r),
      ["smeared & " + " & ".join(f"${q['smeared']:.4f}$" for q in r), r"local form, Eq.~\eqref{eq:Heff} & " + " & ".join(f"${q['local_limit']:.4f}$" for q in r),
       "point Laplacian & " + " & ".join(f"${q['point']:.2f}$" for q in r)])
O = json.load(open("data/ordinary.json")); Q = O["linear"]; O = O["rows"]
open("num_ordinary.tex", "w").write("".join(f"\\newcommand{{\\{n}}}{{{v:.3f}}}%\n" for n, v in (("ordpred", Q["predicted"]), ("ordlast", Q["slope"][-1]), ("ordlim", Q["limit"]))))
num = lambda x, n: f"${x:.{n}f}$"
table("tab_ordinary", "llrrrrrrr", r"smallest left side & $e_{\tau L}$ & " + " & ".join(f"$k={q:.0f}$" for q in O[0]["k"]) + r" & limit",
      [" & ".join([num(q["target"], 1), f"{q['e_Lt']:.0f}"] + [num(x, 3) for x in (q["eig"] if q["target"] > 0 else q["slope"])] + ["" if q["target"] > 0 else num(q["limit"], 3)]) for q in O])
table("tab_nuclei", "l" + "r" * len(A["nuclei"]), "$Z$ & " + " & ".join(str(q["Z"]) for q in A["nuclei"]),
      ["without saturation & " + " & ".join(f"${q['without']:.3f}$" for q in A["nuclei"]), "with saturation & " + " & ".join(f"${q['with']:.3f}$" for q in A["nuclei"])])
table("tab_core", "lrrrr", r"density & $r$ (bohr) & $\nabla^2\rho_s$ & one-point width & two-point width",
      [f"{q['case']} & {q['r']:.2f} & {100 * q['ordinary']:.0f} & {100 * q['one_point']:.0f} & {100 * q['symmetric']:.0f}" for q in A["core"]])
rows = []
for q in sorted(A["short_wave"], key=lambda q: ["H", "N, majority spin", "N, minority spin", "Ne", "Ar"].index(q["case"])):
    rows.append(f"{q['case']} & {100 * q['concave_share']:.0f} & {100 * (1 - q['radial_full']):.1f} & {100 * (1 - q['tangential_full']):.1f} & {100 * (1 - q['radial_fixed_width']):.1f} & {100 * (1 - q['tangential_fixed_width']):.1f}")
table("tab_share", "lrrrrr", r" & $e_{LL}<0$ & \multicolumn{2}{c}{with Eq.~\eqref{eq:Heff}} & \multicolumn{2}{c}{derivatives at fixed $\tilde L$} \\ density & (\% of electrons) & radial & tangential & radial & tangential", rows)
rows = []
for at, lab in (("H", "H"), ("N maj.", "N, majority"), ("N min.", "N, minority"), ("Ne", "Ne"), ("P min.", "P, minority"), ("Ar", "Ar")):
    q = T["atoms"][at]["rows"]
    ex = lambda n: q[f"1.5_{n}"]["tv"] - q[f"1.5_{n}"]["net"]
    rows.append(f"{lab} & " + " & ".join(f"{abs(ex(n)):.2f}" for n in nus) + " & " + " & ".join(f"{q[f'1.5_{n}']['tail']['1e-6']:.1f}" for n in (0.0, 0.1, 1.0)))
table("tab_strength", "l" + "r" * (len(nus) + 3), r" & \multicolumn{%d}{c}{excess variation of $v_x$ (Ha)} & \multicolumn{3}{c}{$\tilde L/\nabla^2\rho_s$ at $\rho_s=10^{-6}$} \\ $\nu$" % len(nus)
      + " & " + " & ".join(f"{n:g}" for n in nus) + " & 0 & 0.1 & 1", rows)
table("tab_bound", "lrrrrrr", r"$G$ & gap & singlet, exact & bound & triplet, exact & bound & largest $\mu$ (S, T)",
      [f"{g:g} & {a['gap']:.3f} & ${a['exact']:.3f}$ & ${a['bound']:.3f}$ & ${b['exact']:.3f}$ & ${b['bound']:.3f}$ & {a['fields'][1]:.2f}, {b['fields'][1]:.2f}"
       for g in (0.0, 0.2, 0.5, 1.0, 2.0) for a in B if a["task"] == "bound" and a["g"] == g and a["ch"] == "S" for b in B if b["task"] == "bound" and b["g"] == g and b["ch"] == "T"])
print(max(abs(b["exact"] - b["energy_differences"]) for b in B if b["task"] == "bound"), P["formula_vs_ad"], [(round(q["N"], 4), round(q["N_formula"], 4)) for q in P["gas"]], A["tail_limit"], G["rule"], G["bound_kX"])
for n in ("gas", "limits", "nuclei", "core", "share", "strength", "bound"):
    print(open(f"tab_{n}.tex").read())

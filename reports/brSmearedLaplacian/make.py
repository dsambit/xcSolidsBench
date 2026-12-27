"""Figures and tables of the note from data/: hole.json (explore/br_ripple/hole.py, last at commit d851df2), summary.json (collect.py), analytic.json (analytic.py), tune.json
(tune.py), etest/ (energy_test.py); strength.json of the convexity note (strength.py). collect.py and energy_test.py worked on Quantum ESPRESSO runs and are
in the history up to commit 2ee535e.    python make.py"""
import glob
import json
import re

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

S, A, T, H = (json.load(open(f"data/{n}.json")) for n in ("summary", "analytic", "tune", "hole"))
V = json.load(open("../smearedLaplacianConvexity/data/strength.json"))
C = {"BR": "#f47230", "BR-avg": "#257de0", "BR-gauss": "#00b894", "BR-noLapl": "#8a8a8a", "r2SCAN": "#191919"}
LAB = {"BR": "point Laplacian", "BR-avg": "mean-difference", "BR-gauss": "Gaussian-filtered", "BR-noLapl": "no Laplacian",
       "r2SCAN": "r$^2$SCAN"}
KEY = {"point": "BR", "avg": "BR-avg", "gauss": "BR-gauss"}
SYS = {"Al111x5": "Al(111)", "Pt111x5": "Pt(111)", "Al": "bulk Al", "Li": "bulk Li", "Ne": "Ne atom"}
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888", "lines.linewidth": 1.8,
                     "legend.frameon": False, "axes.titlesize": 9, "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "pdf.fonttype": 42})


def save(fig, name):
    fig.tight_layout(); fig.savefig(name + ".pdf"); plt.close(fig)


def legend(fig, a, name):
    """One legend above all panels."""
    h, l = a.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.24 / fig.get_figheight()))
    fig.legend(h, l, loc="upper center", ncol=len(l), fontsize=8, handlelength=1.8, columnspacing=1.6)
    fig.savefig(name + ".pdf"); plt.close(fig)


def rng(lo, hi):
    return f"$[{lo:.1f},\\,{hi:.1f}]$".replace("-0.0", "0.0")


def in_slab(r):
    """Range of v_x on the line through the atoms, from the slab centre to the outermost atomic plane."""
    v = np.array(r["v_line"]); z = np.arange(len(v)) * r["c"] / len(v)
    v = v[np.minimum(z, r["c"] - z) <= 2 * {"Al111x5": 4.05, "Pt111x5": 3.92}[r["system"]] / 3 ** 0.5 / 0.529177]
    return rng(v.min(), v.max())


def run(system, f, ecut):
    return S.get(f"{system}_{f}_{ecut}")


# 0: the capped hole
fig, ax = plt.subplots(1, 2, figsize=(5.8, 2.6))
h = H["hole"]; key = {float(k): k for k in h if k != "u"}
for x, col, lab in ((H["x_gas"], "#257de0", "uniform gas, $x=0.93$"), (2.0, "#191919", "$x=2$"), (4.0, "#f47230", "$x=4$")):
    ax[0].plot(h["u"], h[key[min(key, key=lambda q: abs(q - x))]], color=col, label=lab)
ax[0].set_xlim(0, 1.2); ax[0].set_ylim(0, 2.6); ax[0].legend(fontsize=7.5); ax[0].set_xlabel(r"$u\,\rho^{1/3}$"); ax[0].set_ylabel(r"$-h(u)/\rho$"); ax[0].set_title("hole")
ax[1].plot(H["Fx"]["x"], H["Fx"]["raw"], color="#8a8a8a", ls="--", label="without cap"); ax[1].plot(H["Fx"]["x"], H["Fx"]["capped"], color="#00b894", label="capped")
ax[1].set_xlim(0, 14); ax[1].set_ylim(0, 8); ax[1].set_xlabel("$x$"); ax[1].set_ylabel(r"$F=e/e_x^{\rm LDA}$"); ax[1].legend(fontsize=7.5, loc="upper left"); ax[1].set_title("energy")
save(fig, "fig_hole")

fig, a = plt.subplots(figsize=(3.3, 2.5))
t, c = (np.array(H["curvature"][k]) for k in ("t", "rho2_eLL")); i = t <= H["inflections_capped"][0]
a.plot(t, 1e4 * c, color="#191919"); a.fill_between(t[i], 1e4 * c[i], 0, color="#f47230", alpha=0.3, lw=0)
a.plot([H["t_gas"]], [1e4 * H["rho2_eLL_gas"]], "o", ms=6, color="#257de0"); a.annotate("uniform gas", (H["t_gas"], 1e4 * H["rho2_eLL_gas"]), (0.2, -2.45), fontsize=8, color="#191919")
a.axhline(0, color="#444444", lw=0.9); a.set_xlim(-8, 8); a.set_ylim(-3.1, 1.8); a.set_xlabel(r"$\hat Q$"); a.set_ylabel(r"$10^4\,\rho^2\,e_{LL}$")
save(fig, "fig_curvature")

# 1: uniform gas
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
for a, rs in zip(ax, (2.07, 4.0, 8.0)):
    g = next(x for x in A["gas"] if x["rs"] == rs)
    for f, n in KEY.items():
        a.plot(g["k"], g[f]["R"], color=C[n], label=LAB[n])
    a.axhline(-1, color="#444444", lw=0.9, ls="--"); a.set_ylim(-4, 1.5); a.set_xlim(g["k"][0], 12)
    a.set_title(f"$r_s={rs:g}$"); a.set_xlabel("ripple wave number $k$ (bohr$^{-1}$)")
ax[0].set_ylabel("$R(k)$"); ax[2].text(11.8, -1.35, "unstable below", ha="right", color="#444444")
legend(fig, ax[0], "fig_gas")

# 2: SCF residual
fig, ax = plt.subplots(2, 3, figsize=(7.0, 4.4), sharex=True, sharey="row")
for j, sy in enumerate(("Al", "Li", "Al111x5")):
    for f in ("BR", "BR-avg", "BR-gauss", "BR-noLapl", "r2SCAN"):
        r = run(sy, f, 100)
        for a, key in zip(ax[:, j], ("l1", "l2")):
            a.semilogy(range(1, r["iterations"] + 1), r[key], color=C[f], label=LAB[f], lw=2.2 if f == "BR" else 1.5)
    ax[0, j].set_title(SYS[sy]); ax[1, j].set_xlabel("iteration"); ax[1, j].set_xlim(1, 60)
ax[0, 0].set_ylabel(r"$\int|\rho_{\rm out}-\rho_{\rm in}|\,d^3r$  (electrons)", fontsize=8)
ax[1, 0].set_ylabel(r"$[\int(\rho_{\rm out}-\rho_{\rm in})^2d^3r]^{1/2}$  (bohr$^{-3/2}$)", fontsize=8)
legend(fig, ax[0, 0], "fig_scf")

# 3: the exchange potential along the surface normal
fig, ax = plt.subplots(2, 2, figsize=(7.0, 3.9), sharex="col")
for j, sy in enumerate(("Al111x5", "Pt111x5")):
    for f in ("BR", "BR-avg", "BR-gauss"):
        r = run(sy, f, 100)
        if not r:
            continue
        for i, key in enumerate(("v_line", "v_plane")):
            v = np.array(r[key]); n = len(v); z = np.arange(n) * r["c"] / n
            ax[i, j].plot(z[: n // 2], v[: n // 2], color=C[f], label=LAB[f], lw=1.2 if f == "BR" else 1.5, zorder=1 if f == "BR" else 2)
    ax[0, j].set_title(SYS[sy] + ", line through the atoms"); ax[1, j].set_title("planar average"); ax[1, j].set_xlabel("distance from the slab centre (bohr)")
ax[0, 0].set_ylabel("$v_x$ (Ha)"); ax[1, 0].set_ylabel("$v_x$ (Ha)"); legend(fig, ax[0, 0], "fig_potential")

# 4: smeared and point Laplacian of the hydrogen atom
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
h = A["atoms"]["H"]; r = np.array(h["r"])
for f, n in KEY.items():
    y = np.array([np.nan if v is None else v for v in h["L_over_n"][f]], float)
    for a in ax:
        a.plot(r, y, color=C[n], label=LAB[n])
ax[0].set_xlim(0, 0.6); ax[0].set_ylim(-60, 3); ax[1].set_xlim(0.6, 12); ax[1].set_ylim(-3, 18)
for a in ax:
    a.set_xlabel("distance from the nucleus (bohr)")
ax[0].set_ylabel(r"$\tilde L/\rho$ (bohr$^{-2}$)"); ax[0].legend(loc="lower right")
b = ax[1].twinx()                                                # the density spans eleven decades: logarithmic
b.semilogy(r, np.exp(-2 * r) / np.pi, color="0.45", ls="--", lw=1.2, label=r"density $\rho$ (right axis)")
b.set_ylim(1e-12, 1); b.set_yticks([1e-12, 1e-9, 1e-6, 1e-3, 1]); b.minorticks_off(); b.grid(False)
b.spines["right"].set_visible(True); b.set_ylabel(r"$\rho$ (bohr$^{-3}$)", color="0.35"); b.tick_params(axis="y", colors="0.35")
b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0))
save(fig, "fig_hydrogen")

# 5: the solved shape parameter in hydrogen, with and without the modulation
HY = json.load(open("data/hydrogen.json"))
fig, a = plt.subplots(figsize=(4.2, 2.5))
r = np.array(HY["shape"]["r"])
for f in ("avg", "gauss"):
    for s, ls, lab in (("", "-", ""), ("-H", "--", ", normed")):
        a.plot(r, np.array(HY["shape"][f + s]) / (2 * r), color=C["BR-" + f], ls=ls, label=LAB["BR-" + f] + lab)
a.axhline(1, color="0.45", lw=0.8); a.set_xlim(0, 5); a.set_ylim(0.8, 1.6)
a.set_xlabel("distance from the nucleus (bohr)"); a.set_ylabel("$x$ / exact $x$"); a.legend(loc="upper right")
save(fig, "fig_normed")


def table(name, spec, head, rows):
    open(name + ".tex", "w").write("\\begin{tabular}{" + spec + "}\n\\toprule\n" + head + " \\\\\n\\midrule\n" + "\n".join(r + (" \\\\" if not r.startswith("\\") else "") for r in rows)
                                   + "\n\\bottomrule\n\\end{tabular}\n")


rows = []
for g in A["gas"]:
    c = [f"{g['rs']:g}"]
    for f in KEY:
        c.append(f"${g[f]['min']:.2f}$" + (" (grows)" if f == "point" else f" at {g[f]['k_min']:.1f}"))
        c.append("--" if g[f]["k_c"] is None else f"{g[f]['k_c']:.2f}")
    c[1] = "unbounded"
    rows.append(" & ".join(c))
table("tab_gas", "rlrlrlr", r"$r_s$ & \multicolumn{2}{c}{point} & \multicolumn{2}{c}{mean-difference} & \multicolumn{2}{c}{Gaussian-filtered} \\ & min $R$ & $k_c$ & min $R$ & $k_c$ & min $R$ & $k_c$", rows)

rows = []
for a in ("H", "Ne"):
    e = A["atoms"][a]["E_x"]
    rows.append(f"{a} & ${e['reference']:.4f}$ & " + " & ".join(f"${e[f]:.4f}$ (${1e3 * (e[f] - e['reference']):+.1f}$)" for f in KEY))
table("tab_atoms", "lrrrr", "atom & exact/HF & point Laplacian & mean-difference & Gaussian-filtered", rows)

rows = []
for t in T:
    if t["form"] == "none":
        rows.append(f"no response of $\\tilde L$ & & {t['onset']:.1f} & & ")
        continue
    row = [{"avg": "mean-difference, $\\lambda$", "gauss": "Gaussian-filtered, $c$"}[t["form"]], f"{t['par']:g}", f"{t['onset']:.1f}", f"${1e3 * t['dE']['H']:+.1f}$", f"${1e3 * t['dE']['Ne']:+.0f}$"]
    rows.append(" & ".join([row[0]] + ["\\textbf{%s}" % c if t["chosen"] and "$" not in c else c for c in row[1:]]))
hy = []
for f, lab in (("point", LAB["BR"]), ("avg", LAB["BR-avg"]), ("avg-H", LAB["BR-avg"] + ", normed"), ("gauss", LAB["BR-gauss"]), ("gauss-H", LAB["BR-gauss"] + ", normed")):
    eta = HY["eta"].get(f[:-2]) if f.endswith("-H") else None
    he = HY["He+"].get(f)
    hy.append(" & ".join([lab, f"${eta:+.4f}$" if eta else "", f"${HY['scf'][f]['E']:.5f}$", f"${1e3 * (HY['scf'][f]['E'] + 0.5):+.1f}$".replace("-0.0", "0.0").replace("+0.0", "0.0"), f"${1e3 * (he + 2):+.1f}$" if he else ""]
                         + [f"${1e3 * (d['E_x'][f] - d['reference']):+.0f}$" for d in HY["atoms"].values()]))
table("tab_normed", "lrrrr" + "r" * len(HY["atoms"]), r" & & \multicolumn{3}{c}{self-consistent energy} & \multicolumn{%d}{c}{exchange energy, error} \\ & $\eta$ & H (Ha) & H, error & He$^+$, error & " % len(HY["atoms"]) + " & ".join(HY["atoms"]), hy)
table("tab_tune", "lrrrr", r" & & onset $r_s$ & $\Delta E_x$(H) & $\Delta E_x$(Ne)", rows[1:] + rows[:1])


def excess(d):
    """Total variation of the point-Laplacian potential beyond its net change, on the points of strength.py."""
    r, n, v = (np.array(d[k]) for k in ("r", "rho", "v_point"))
    v = v[(n > 1e-4) & (r > 0.05)]
    return np.abs(np.diff(v)).sum() - abs(v[-1] - v[0])


rows = []
for a, lab in (("H", "H"), ("N maj.", "N, majority spin"), ("N min.", "N, minority spin"), ("Ne", "Ne"), ("P min.", "P, minority spin"), ("Ar", "Ar")):
    q = [V["atoms"][a]["rows"][f"1.5_{n}"] for n in V["nus"]]
    rows.append(lab + " & " + " & ".join(f"{abs(x['tv'] - x['net']):.2f}" for x in q) + f" & {excess(V['atoms'][a]):.2f}")
table("tab_nu", "l" + "r" * (len(V["nus"]) + 1), r"$\nu$ & " + " & ".join(f"{n:g}" for n in V["nus"]) + " & point", rows)

rows = []
for sy in ("Al111x5", "Pt111x5"):
    for ec in (80, 100, 120):
        for f in ("BR", "BR-avg", "BR-gauss", "BR-noLapl", "r2SCAN"):
            r = run(sy, f, ec)
            if r:
                it = str(r["iterations"]) if r["status"] == "converged" else f"none in {r['iterations']}"
                rows.append(f"{SYS[sy]} & {ec} & {LAB[f]} & {it} & {in_slab(r)} & {rng(r['v_min'][-1], r['v_max'][-1])} & ${r['l1'][-1] * 1e3:.2f}$")
        rows.append(r"\addlinespace")
while rows[-1] == r"\addlinespace":
    rows.pop()
table("tab_slab", "lrlrrrr", r"slab & $E_{\rm cut}$ & exchange & iterations & $v_x$ in the slab & $v_x$, whole cell & residual", rows)

rows = []
for sy in ("Al", "Li"):
    for f in ("BR", "BR-avg", "BR-gauss", "BR-noLapl", "r2SCAN"):
        r = run(sy, f, 100)
        it = str(r["iterations"]) if r["status"] == "converged" else f"none in {r['iterations']}"
        rows.append(f"{SYS[sy]} & {LAB[f]} & {it} & {rng(r['v_min'][-1], r['v_max'][-1])} & ${r['l1'][-1] * 1e3:.2f}$")
    rows.append(r"\addlinespace")
table("tab_bulk", "llrrr", r"metal & exchange & iterations & $v_x$ range & residual", rows[:-1])

# energy test: fig_etest and the table of the smallest R
frac, R = {}, {}
for p in glob.glob("data/etest/*.out"):
    txt = open(p).read().splitlines()
    for i, l in enumerate(txt):
        m = re.match(r"(\S+) \[(\S+)\] electron fraction with e concave in L: ([\d.]+); .*kmax/2: ([\d.]+), below kmax = ([\d.]+): ([\d.]+)", l)
        if m:
            frac[m[1], m[2]] = float(m[6])
        m = re.match(r"(\S+) \[(\S+)\] (all|spot)\s+k\^2\(Ry\)\s+(.*)", l)
        if m:
            R[m[1], m[2], m[3]] = (np.array(m[4].split(), float), np.array(txt[i + 1].split(" R ")[1].split(), float))
have = [s for s in ("Al111x5", "Pt111x5") if (f"{s}_PBE_100", "BR", "spot") in R]
fig, ax = plt.subplots(1, len(have), figsize=(3.5 * len(have), 2.6), sharey=True, squeeze=False)
for a, sy in zip(ax[0], have):
    for f in ("BR", "BR-avg", "BR-gauss"):
        for st, ls in ((f"{sy}_PBE_100", "-"), (f"{sy}_{f}_100", ":")):
            if (st, f, "spot") in R and (ls == "-" or f == "BR"):
                a.plot(*R[st, f, "spot"], color=C[f], ls=ls, label=LAB[f] + ("" if ls == "-" else ", after its SCF"))
    a.axhline(-1, color="#444444", lw=0.9, ls="--"); a.set_ylim(-2, 1); a.set_xlim(0, 100); a.set_title(SYS[sy]); a.set_xlabel("ripple $k^2$ (Ry)")
ax[0, 0].set_ylabel("$R$ (local ripple)"); legend(fig, ax[0, 0], "fig_etest")
rows = []
for sy in have:
    for f in ("BR", "BR-avg", "BR-gauss"):
        c = []
        for st in (f"{sy}_PBE_100", f"{sy}_{f}_100"):
            c += [f"${R[st, f, w][1].min():.2f}$" if (st, f, w) in R else "--" for w in ("all", "spot")] + [f"{100 * frac[st, f]:.1f}" if f == "BR" and (st, f) in frac else ""]
        rows.append(f"{SYS[sy]} & {LAB[f]} & " + " & ".join(c))
    rows.append(r"\addlinespace")
while rows[-1] == r"\addlinespace":
    rows.pop()
table("tab_etest", "llrrrrrr", r" & & \multicolumn{3}{c}{on the PBE density} & \multicolumn{3}{c}{on its own SCF density} \\ slab & Laplacian & all & local & \% & all & local & \%", rows)

# the two normed forms in the metals: iterations at 80, 100, 120 Ry; at 100 Ry the potential and, for the slabs, the smallest R of a local ripple
rows = []
for sy in ("Al111x5", "Pt111x5", "Al", "Li"):
    for f in ("BR-avg-H", "BR-gauss-H"):
        q = [run(sy, f, ec) for ec in (80, 100, 120)]
        assert all(r["status"] == "converged" for r in q)
        slab = "111" in sy; r = q[1]
        rows.append(f"{SYS[sy]} & {LAB[f[:-2]]} & " + " / ".join(str(r["iterations"]) for r in q) + f" & {in_slab(r) if slab else '--'} & {rng(r['v_min'][-1], r['v_max'][-1])} & ${r['l1'][-1] * 1e3:.2f}$ & "
                    + (f"${R[f'{sy}_PBE_100', f, 'spot'][1].min():.2f}$ & ${R[f'{sy}_{f}_100', f, 'spot'][1].min():.2f}$" if slab else "-- & --"))
    rows.append(r"\addlinespace")
table("tab_normed_pw", "llrrrrrr", r"metal & normed form & iterations & $v_x$ in the slab & $v_x$, whole cell & residual & $R$, PBE & $R$, own", rows[:-1])
print(open("tab_normed_pw.tex").read())
print(open("tab_slab.tex").read(), open("tab_etest.tex").read())

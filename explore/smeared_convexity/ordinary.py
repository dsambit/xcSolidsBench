"""Second-order conditions for an integrand of the ordinary Laplacian and tau: the lowest eigenvalue of the orbital Hessian in a growing basis
against the slope 1/2 k^2 min_r [1 + G M(r)], G = e_tt - e_Lt^2/e_LL, M = sum |phi_i'|^2 - (rho')^2/(4 rho).    python ordinary.py OUT.json
With e_LL = 0 and e_Lt != 0 (linear in L) it falls as -k^3 max_r |e_Lt| sqrt(rho M).
Planar density, two orbitals of one spin. e_LL, e_Lt, e_tt are prescribed constants and all other derivatives of e vanish."""
import json
import sys

import numpy as np

PER, N, N0 = 6.0, 2400, 0.25                    # period, grid points, electrons per area and orbital
z = np.arange(N) * PER / N; H = PER / N; G0 = 2 * np.pi / PER
kz = 1j * G0 * np.fft.fftfreq(N, 1 / N)
d = lambda f: np.fft.ifft(kz * np.fft.fft(f, axis=-1), axis=-1).real

P = np.array([1 + 0.35 * np.cos(G0 * z), np.sin(G0 * z) + 0.3 * np.cos(2 * G0 * z)])
w, v = np.linalg.eigh(H * P @ P.T); P = (v / np.sqrt(w)) @ v.T @ P
dP = d(P); rho = N0 * (P ** 2).sum(0)
M = N0 * (dP ** 2).sum(0) - d(rho) ** 2 / 4 / rho


def lowest(m, a, b, c):
    B = np.array([np.ones(N) / np.sqrt(2)] + [f(j * G0 * z) for j in range(1, m + 1) for f in (np.cos, np.sin)]) * np.sqrt(2 / PER)
    dB, n = d(B), len(B)
    dL = np.concatenate([d(d(2 * N0 * p * B)) for p in P])                    # change of L, tau per coefficient
    dt = np.concatenate([N0 * p * dB for p in dP])
    X = a * dL @ dL.T + b * (dL @ dt.T + dt @ dL.T) + c * dt @ dt.T
    T = np.kron(np.eye(2), dB @ dB.T) - np.kron(dP @ dP.T, np.eye(n))          # kinetic cost with the normalization
    A = 0.5 * H * (T + X / N0)
    p = H * B @ P.T; w, v = np.linalg.eigh(np.kron(np.eye(2), p @ p.T)); Q = v[:, w < 0.5]
    return float(np.linalg.eigvalsh(Q.T @ A @ Q)[0])


out = {"M_max": float(M.max()), "rho": [float(rho.min()), float(rho.max())], "rows": []}
a, ms = 2.0, (8, 16, 32, 64, 128, 256)
for target in (0.4, -0.4):
    for b in (0.0, 3.0):
        c = (target - 1) / M.max() + b * b / a
        e = np.array([lowest(m, a, b, c) for m in ms]); k = G0 * np.array(ms); s = 2 * e / k ** 2
        x = k[-4:] ** (-2 / 3); fit = np.polyfit(x, s[-4:], 2)[-1]
        out["rows"].append(dict(target=target, e_LL=a, e_Lt=b, e_tt=c, k=k.tolist(), eig=e.tolist(), slope=s.tolist(), limit=float(fit)))
        print(f"{target:+.1f} e_Lt {b} e_tt {c:7.3f} | eig", " ".join(f"{q:10.3f}" for q in e), "| slope", " ".join(f"{q:7.4f}" for q in s), f"| limit {fit:.4f}")
b = 3.0                                          # linear in the Laplacian with a coefficient that depends on tau
e = np.array([lowest(m, 0.0, b, 0.0) for m in ms]); s = e / k ** 3
out["linear"] = dict(e_Lt=b, k=k.tolist(), eig=e.tolist(), slope=s.tolist(), limit=float(np.polyfit(x, s[-4:], 2)[-1]), predicted=float(-b * np.sqrt(rho * M).max()))
print("linear: eig", np.round(e, 2), "| eig/k^3", np.round(s, 4), "| limit", round(out["linear"]["limit"], 4), "predicted", round(out["linear"]["predicted"], 4))
json.dump(out, open(sys.argv[1], "w"), indent=1)

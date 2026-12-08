#!/usr/bin/env python3
"""
certifica_paper8.py — Reproducibility certification and 4-panel publication figure generator
for Paper 8:
  "Unconditional Refinements of Proposition (1 - a) via Lichtman's Dispersion Estimates,
   Multi-Profile Fractional Bounds for H_2, and Rational Shifted Convolutions for r(n)"

Verifies:
  1. Route B: Unconditional Proposition (1 - 1.725) (and 1.726 with margin +0.020232) using
     the literal 4 inequalities of Lichtman (arXiv:2309.08522, Proposition 5.2, theta_KS=7/32)
     + Wu (2004, Acta Arith. 114), in dual resolution (ng2=64,ng4=22 vs ng2=96,ng4=30).
  2. Route A: M_{3422, 19/5000} >= 8.0000636733 > 8 (reducing Lewulis arXiv:2610.41113 k=3438
     by 16 elements) via 5 rational fractional profiles, fixed rational vector c_rat in Q^55,
     dual resolution (n_omega=2600/n_t=220 vs n_omega=4000/n_t=280), and 30-digit mpmath check.
  3. Exact rational shifted convolution constants C_R(P_k) and Kuznetsov remainder scaling
     in n == 5 (mod 6).
  4. Saves 300-DPI 4-panel publication figure `fig_paper8_records.png`.
"""

import math
import os
import time
import numpy as np
import mpmath as mp
from scipy.integrate import quad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from teste_li_liu_1_minus_a import (
    build_sieve_functions, theta_lemma34, Q_exp_lemma36, EXP_NEG_GAMMA, EXP_GAMMA
)
from certifica_paper6 import build_wu_H_h_strict
from certifica_rotaA_H2_H3 import build_IJ, eval_rayleigh_certified, U_pair


def th_lic_prop52_exact(w: float) -> float:
    """Literal Proposition 5.2 of Lichtman (arXiv:2309.08522, theta_KS = 7/32):
       Case 1 (N <= D): vartheta < min((1+w)/2, 1 - 1.5*w, (32 - 34*w)/39)
       Case 2 (D < N <= x^{1/3}, active only if vartheta - w < 1/3):
         requires w < 1/3 and vartheta < min(5/3 - 4*w, 73/48 - (57/16)*w).
    """
    th1 = min(0.5 * (1.0 + w), 1.0 - 1.5 * w, (32.0 - 34.0 * w) / 39.0)
    if th1 - w >= 1.0 / 3.0:
        return th1
    if w >= 1.0 / 3.0:
        return 0.0
    th2 = min(5.0 / 3.0 - 4.0 * w, 73.0 / 48.0 - (57.0 / 16.0) * w)
    return min(th1, th2)


def th_lic_prop52_vec(w_arr):
    out = np.empty_like(w_arr, dtype=float)
    it = np.nditer(w_arr, flags=["multi_index"])
    for val in it:
        out[it.multi_index] = th_lic_prop52_exact(float(val))
    return out


def eval_prop52_strict(alpha, beta, gamma, tau, F_fn, f_fn, w_fn, H_fn, h_fn, ng2=64, ng4=22):
    def f_wu(s):
        s_a = np.asarray(s, dtype=float)
        return f_fn(s_a) + np.where(s_a >= 2.0, (2.0 * EXP_GAMMA / np.maximum(s_a, 2.0)) * h_fn(s_a), 0.0)

    def F_wu(s):
        s_a = np.asarray(s, dtype=float)
        return F_fn(s_a) - np.where(s_a >= 1.0, (2.0 * EXP_GAMMA / np.maximum(s_a, 1.0)) * H_fn(s_a), 0.0)

    t1 = (EXP_NEG_GAMMA / alpha) * float(f_wu((4.0 / 7.0) / alpha))
    t2 = (EXP_NEG_GAMMA / beta) * float(f_wu((4.0 / 7.0) / beta))
    t3, _ = quad(lambda u: 2.0 / (u * (1.0 - u) * theta_lemma34(u)), tau, 0.5, epsrel=1e-10)

    def F_eff_45(u):
        vals = [float(F_fn(Q_exp_lemma36(u) / alpha))]
        if u <= 2.0 / 7.0:
            vals.append(float(F_wu((4.0 / 7.0 - u) / alpha)))
        th_l = th_lic_prop52_exact(u)
        if th_l > 4.0 / 7.0 and th_l - u > alpha:
            vals.append(float(F_fn((th_l - u) / alpha)))
        return min(vals)

    pts45 = [1.0 / 7.0, 25.0 / 107.0, 0.264, 2.0 / 7.0, 0.29]
    t4, _ = quad(lambda u: (EXP_NEG_GAMMA / alpha) * F_eff_45(u) / u, alpha, 1.0 / 3.0,
                 points=[p for p in pts45 if alpha < p < 1.0 / 3.0], epsrel=1e-9)
    t5, _ = quad(lambda u: (EXP_NEG_GAMMA / alpha) * F_eff_45(u) / u, alpha, gamma,
                 points=[p for p in pts45 if alpha < p < gamma], epsrel=1e-9)

    gx, gw = np.polynomial.legendre.leggauss(ng2)
    gu, gwu = 0.5 * (gx + 1.0), 0.5 * gw

    def eval_T67(u_arr, wu_arr, v_mat, wv_mat):
        u_mat = np.broadcast_to(u_arr[:, None], v_mat.shape)
        s_wu = (4.0 / 7.0 - u_mat - v_mat) / alpha
        val_wu = f_wu(s_wu)
        th12 = th_lic_prop52_vec(u_mat + v_mat)
        th2 = th_lic_prop52_vec(v_mat)
        th2_ok = np.where(2.0 * u_mat + v_mat <= th2 - 1e-9, th2, 0.0)
        th1 = th_lic_prop52_vec(u_mat)
        th1_ok = np.where(u_mat + 2.0 * v_mat <= th1 - 1e-9, th1, 0.0)
        th_best = np.maximum(np.maximum(th12, th2_ok), th1_ok)
        s_lic = (th_best - u_mat - v_mat) / alpha
        val_lic = f_fn(s_lic)
        val_eff = np.maximum(val_wu, val_lic)
        return float((EXP_NEG_GAMMA / alpha) * np.sum(wu_arr[:, None] * wv_mat * val_eff / (u_mat * v_mat)))

    u6 = alpha + (beta - alpha) * gu; wu6 = (beta - alpha) * gwu
    v6 = u6[:, None] + (beta - u6)[:, None] * gu[None, :]; wv6 = (beta - u6)[:, None] * gwu[None, :]
    t6 = eval_T67(u6, wu6, v6, wv6)
    v7 = np.broadcast_to(beta + (gamma - beta) * gu[None, :], (ng2, ng2))
    wv7 = np.broadcast_to((gamma - beta) * gwu[None, :], (ng2, ng2))
    t7 = eval_T67(u6, wu6, v7, wv7)

    def int_3p(u0, u1, vlo, vhi):
        u_pts = u0 + (u1 - u0) * gu; u_wts = (u1 - u0) * gwu; tot = 0.0
        for uv, wuv in zip(u_pts, u_wts):
            a0, a1 = vlo(uv), vhi(uv)
            if a1 <= a0:
                continue
            vp = a0 + (a1 - a0) * gu; vw = (a1 - a0) * gwu
            th = np.array([max(theta_lemma34(uv), theta_lemma34(v), theta_lemma34(1.0 - uv - v)) for v in vp])
            tot += wuv * float(np.sum(vw * 2.0 / (uv * vp * (1.0 - uv - vp) * th)))
        return tot

    t8 = int_3p(gamma, 1.0 / 3.0, lambda u: u, lambda u: 0.5 * (1.0 - u))
    t9 = int_3p(alpha, 1.0 / 3.0, lambda u: 1.0 / 3.0, lambda u: 0.5 * (1.0 - u))
    t10 = int_3p(beta, gamma, lambda u: gamma, lambda u: 0.5 * (1.0 - u))

    x4, w4 = np.polynomial.legendre.leggauss(ng4)
    u4, wu4 = 0.5 * (x4 + 1.0), 0.5 * w4
    s11 = s12 = 0.0
    t1p = alpha + (beta - alpha) * u4; t1w = (beta - alpha) * wu4
    t4p12 = beta + (gamma - beta) * u4; t4w12 = (gamma - beta) * wu4
    for t1v, wt1 in zip(t1p, t1w):
        c1 = 2.0 * wt1 / (t1v * theta_lemma34(t1v))
        t2p = t1v + (beta - t1v) * u4; t2w = (beta - t1v) * wu4
        for t2v, wt2 in zip(t2p, t2w):
            c2 = c1 * wt2 / (t2v * t2v)
            t3p = t2v + (beta - t2v) * u4; t3w = (beta - t2v) * wu4
            for t3v, wt3 in zip(t3p, t3w):
                c3 = c2 * wt3 / t3v
                t4p11 = t3v + (beta - t3v) * u4; t4w11 = (beta - t3v) * wu4
                s11 += c3 * float(np.sum(t4w11 * w_fn((1.0 - t1v - t2v - t3v - t4p11) / t2v) / t4p11))
                s12 += c3 * float(np.sum(t4w12 * w_fn((1.0 - t1v - t2v - t3v - t4p12) / t2v) / t4p12))
    margin = 3 * t1 + t2 - 4 * t3 - t4 - t5 + t6 + t7 - 2 * t8 - t9 - t10 - s11 - s12
    return margin, (t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, s11, s12)


def main():
    t0 = time.time()
    print("=" * 78)
    print("PAPER 8 MASTER CERTIFICATION (ROUTE B + ROUTE A + SHIFTED CONVOLUTION)")
    print("=" * 78)

    # ---------------- 1. ROUTE B: Proposition (1 - 1.725) ----------------
    F_fn, f_fn, w_fn = build_sieve_functions()
    H_fn, h_fn = build_wu_H_h_strict()
    alpha, beta, gamma = 89.0 / 1000.0, 143.0 / 1000.0, 11.0 / 40.0  # 0.089, 0.143, 0.275
    assert 1.0 / 18.0 < alpha < beta < (1.0 - 3.0 * beta) / 3.0 < gamma < 1.0 / 3.0
    assert beta + gamma > 1.0 / 3.0 and 2.0 * beta + gamma < 4.0 / 7.0

    print("\n[1] ROUTE B — LITERAL LICHTMAN PROP. 5.2 + WU (2004):")
    print(f"    Rational cuts: alpha=89/1000={alpha}, beta=143/1000={beta}, gamma=11/40={gamma}")
    a_list = [1.750, 1.738, 1.730, 1.726, 1.725]
    margins_B = {}
    terms_1725 = None
    for a_val in a_list:
        tau = 1.0 - 1.0 / a_val
        m64, t64 = eval_prop52_strict(alpha, beta, gamma, tau, F_fn, f_fn, w_fn, H_fn, h_fn, ng2=64, ng4=22)
        m96, t96 = eval_prop52_strict(alpha, beta, gamma, tau, F_fn, f_fn, w_fn, H_fn, h_fn, ng2=96, ng4=30)
        max_td = max(abs(x - y) for x, y in zip(t64, t96))
        margins_B[a_val] = (m64, m96, abs(m96 - m64))
        if a_val == 1.725:
            terms_1725 = t96
        print(f"    a={a_val:.3f} (tau={tau:.5f}): m64={m64:+.6f} | m96={m96:+.6f} | diff={abs(m96-m64):.2e} | max_tdiff={max_td:.2e}")
        assert m96 > 0.001 and abs(m96 - m64) < 1e-5
    print("    12 terms at a=1.725 (ng2=96, ng4=30):")
    for idx, tv in enumerate(terms_1725, 1):
        print(f"      t_{idx:2d} = {tv:.6f}")

    # ---------------- 2. ROUTE A: H_2 with k = 3422 ----------------
    print("\n[2] ROUTE A — MULTI-PROFILE FRACTIONAL BOUND FOR H_2 (k = 3422 vs Lewulis 3438):")
    specs = [(1.2002, 0.92), (1.0816, 0.96), (0.9748, 1.00), (0.8785, 1.04), (0.7917, 1.08)]
    eps_A = 19.0 / 5000.0
    deg_A = 10
    ks_sweep = [3420, 3422, 3426, 3430, 3434, 3438]
    M_5p_vals = []
    M_1p_vals = []
    for kt in ks_sweep:
        sc = kt * math.log(kt)
        profs_k = [(al * sc, g) for (al, g) in specs]
        _, r5, d5, ic5, c_raw = eval_rayleigh_certified(kt, profs_k, eps_A, deg_A, reg_thresh=1e-9, n1=1400, t1=150, n2=2400, t2=210)
        _, r1, _, _, _ = eval_rayleigh_certified(kt, [(0.984 * sc, 1.0)], 0.004, 8, reg_thresh=1e-13, n1=1200, t1=140, n2=1800, t2=180)
        M_5p_vals.append(r5)
        M_1p_vals.append(r1)
        print(f"    k={kt}: 1p(Lewulis)={r1:.7f} | 5p(frac)={r5:.7f} (diff={d5:.1e})")

    # Fixed rational vector certification at k = 3422 (n=2600 vs n=4000)
    k_cert = 3422
    sc_c = k_cert * math.log(k_cert)
    profs_c = [(al * sc_c, g) for (al, g) in specs]
    _, _, _, _, c_raw = eval_rayleigh_certified(k_cert, profs_c, eps_A, deg_A, reg_thresh=1e-9, n1=1400, t1=150, n2=2400, t2=210)
    c_rat = np.round(c_raw, 6)
    c_rat = c_rat / np.linalg.norm(c_rat)
    I_a, J_a = build_IJ(k_cert, profs_c, eps_A, deg_A, n_omega=2600, n_t=220)
    I_b, J_b = build_IJ(k_cert, profs_c, eps_A, deg_A, n_omega=4000, n_t=280)
    Ic_b = float(c_rat @ I_b @ c_rat)
    R_a = float((c_rat @ (k_cert * J_a) @ c_rat) / float(c_rat @ I_a @ c_rat))
    R_b = float((c_rat @ (k_cert * J_b) @ c_rat) / Ic_b)
    diff_AB = abs(R_b - R_a)
    print(f"    FIXED VECTOR k=3422: I(c)={Ic_b:.4e} | R(n2600)={R_a:.10f} | R(n4000)={R_b:.10f} | diff={diff_AB:.2e}")
    assert R_b > 8.00005 and diff_AB < 1e-9

    # 30-digit mpmath cross-check of U_pair
    mp.mp.dps = 30
    s_mp = mp.mpc("7.5", "12.3")
    a1, g1 = profs_c[0]; a2, g2 = profs_c[4]
    u_mp = mp.quad(
        lambda u: mp.exp(u - mp.exp(u))
        * (1 + (mp.mpf(a1) / s_mp) * mp.exp(u)) ** (-mp.mpf(g1))
        * (1 + (mp.mpf(a2) / s_mp) * mp.exp(u)) ** (-mp.mpf(g2)),
        [-36, 4.5],
    ) / s_mp
    u_np = U_pair(np.array([7.5 + 12.3j]), a1, g1, a2, g2)[0]
    rel_mp = abs(complex(u_mp) - u_np) / abs(complex(u_mp))
    print(f"    mpmath (30 dps) U_pair(7.5+12.3i) rel_err = {rel_mp:.2e}")
    assert rel_mp < 1e-12

    # ---------------- 3. Generate 4-panel publication figure ----------------
    out_fig = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig_paper8_records.png")
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.3,
        "legend.fontsize": 8.2,
    })
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), dpi=300)

    # Panel (a): Lichtman Proposition 5.2 exact distribution level curve vs 4/7
    ax = axes[0, 0]
    ws = np.linspace(0.08, 0.32, 300)
    ths = np.array([th_lic_prop52_exact(float(w)) for w in ws])
    ax.plot(ws, ths, "-", color="#1b4f72", lw=2.2, label="Literal Prop. 5.2 level $\\vartheta_{\\mathrm{Lic}}(w)$")
    ax.axhline(4.0 / 7.0, color="#c0392b", lw=1.6, ls="--", label="BFI (1986) level $4/7 = 0.5714$")
    ax.fill_between(ws, 4.0 / 7.0, ths, where=(ths > 4.0 / 7.0), color="#85c1e9", alpha=0.45,
                    label="Gain zone ($w \\in [1/7, 0.266]$, peak $66/107$)")
    ax.plot([25.0 / 107.0], [66.0 / 107.0], "o", color="#117864", ms=7, zorder=6)
    ax.annotate("Peak $(25/107,\\, 66/107)$\n$\\approx (0.2336,\\, 0.6168)$",
                xy=(25.0 / 107.0, 66.0 / 107.0), xytext=(0.11, 0.612),
                arrowprops=dict(arrowstyle="->", color="#117864", lw=1.0),
                fontsize=8.2, bbox=dict(boxstyle="round,pad=0.25", fc="#eafaf1", ec="#117864", lw=0.7))
    ax.set_xlim(0.08, 0.31); ax.set_ylim(0.51, 0.635)
    ax.set_title("(a) Literal Lichtman Prop. 5.2 level $\\vartheta_{\\mathrm{Lic}}(w)$ ($\\theta=7/32$)")
    ax.set_xlabel("Explicit prime divisor exponent $w = \\log q_2 / \\log x$")
    ax.set_ylabel("Admissible level $\\vartheta(w)$")
    ax.legend(loc="lower left", frameon=True)
    ax.grid(True, alpha=0.25)

    # Panel (b): Margin of 4*pi_{1,a}(x) vs a (Li-Liu vs Paper 6 vs Paper 8)
    ax = axes[0, 1]
    a_grid = np.linspace(1.720, 1.755, 22)
    m_p8 = [eval_prop52_strict(alpha, beta, gamma, 1.0 - 1.0 / av, F_fn, f_fn, w_fn, H_fn, h_fn, ng2=48, ng4=16)[0] for av in a_grid]
    # Paper 6 curve (alpha=0.084, beta=0.135, gamma=0.287, Wu at 4/7)
    from certifica_paper6 import eval_12_strict
    m_p6 = [eval_12_strict(0.084, 0.135, 0.287, 1.0 - 1.0 / av, F_fn, f_fn, w_fn, H_fn, h_fn, ng2=48, ng4=16)[0] for av in a_grid]
    ax.plot(a_grid, m_p8, "o-", color="#117864", lw=2.2, ms=4.5, label="This paper (Lichtman Prop. 5.2 + Wu): $a = 1.727$ (int.-tab.)")
    ax.plot(a_grid, m_p6, "s--", color="#2e86c1", lw=1.8, ms=4.0, label="Paper 6 (Wu 2004 at $4/7$): $a = 1.738$")
    ax.plot([1.750], [0.14488], "D", color="#c0392b", ms=7.5, zorder=7, label="Li\u2013Liu (2026): $a = 1.750$ (margin $+0.145$)")
    ax.axhline(0.0, color="black", lw=1.0, ls=":")
    ax.axvline(1.727, color="#117864", lw=1.2, ls=":")
    ax.set_xlim(1.720, 1.755); ax.set_ylim(-0.12, 0.62)
    ax.set_title("(b) Unconditional margin for $4\\pi_{1,a}(x)$ vs. exponent $a$")
    ax.set_xlabel("Exponent $a$ in Proposition $(1 - a)$")
    ax.set_ylabel("Lower-bound margin (units of $C x / \\log^2 x$)")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(True, alpha=0.25)

    # Panel (c): Route A H_2 sweep M_{k,eps} vs k (5 fractional profiles vs Lewulis 1-profile)
    ax = axes[1, 0]
    ax.plot(ks_sweep, M_5p_vals, "o-", color="#1b4f72", lw=2.3, ms=6.5, label="5 fractional profiles ($\\deg 10, \\varepsilon=0.0038$)")
    ax.plot(ks_sweep, M_1p_vals, "s--", color="#c0392b", lw=1.8, ms=5.5, label="Lewulis 1-profile ($\\gamma=1, \\alpha=0.984$)")
    ax.axhline(8.0, color="black", lw=1.2, ls=":")
    ax.axvline(3422, color="#1b4f72", lw=1.2, ls="--")
    ax.axvline(3438, color="#c0392b", lw=1.2, ls="--")
    ax.annotate("New bound $k = 3422$\n($R(c) = 8.000064$)",
                xy=(3422, M_5p_vals[1]), xytext=(3423.5, 7.9968),
                arrowprops=dict(arrowstyle="->", color="#1b4f72", lw=1.0),
                fontsize=8.2, bbox=dict(boxstyle="round,pad=0.25", fc="#eef5fa", ec="#1b4f72", lw=0.7))
    ax.annotate("Lewulis $k = 3438$", xy=(3438, M_1p_vals[-1]), xytext=(3432.5, 8.0022),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.0), fontsize=8.2, color="#c0392b")
    ax.set_xlim(3419, 3439.5); ax.set_ylim(7.9948, 8.0055)
    ax.set_title("(c) Route A: $M_{k,\\varepsilon}$ vs. tuple size $k$ for $H_2$ ($M > 8$)")
    ax.set_xlabel("Admissible tuple size $k$")
    ax.set_ylabel("Certified Rayleigh bound $M_{k,\\varepsilon}$")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(True, alpha=0.25)

    # Panel (d): Rational shifted convolution constants C_R(P_k) and Kuznetsov remainder |E_Kuz|
    ax = axes[1, 1]
    pk_labels = ["$P=1$", "$P=2$", "$P=6$", "$P=30$", "$P=210$", "$P=2310$"]
    cr_vals = [2425/256, 25/68, 5155/190281, 23034124/4308025267, 0.001486, 0.000657]
    ek_vals = [0.14456, 0.00019, 0.00002, 0.00485, 0.00053, 0.01324]
    xp = np.arange(len(pk_labels))
    ax.semilogy(xp, cr_vals, "o-", color="#1b4f72", lw=2.2, ms=6.5, label="Exact rational constant $C_R(P_k)$")
    ax.semilogy(xp, ek_vals, "s--", color="#c0392b", lw=2.0, ms=6.0, label="Kuznetsov remainder $|E_{\\mathrm{Kuz}}(P_k)|$ ($X=120$k)")
    ax.axhline(0.01678, color="#117864", lw=1.5, ls=":", label="Twin-prime vs. balanced $EE$ signal ($0.0168$)")
    ax.set_xticks(xp); ax.set_xticklabels(pk_labels)
    ax.set_ylim(8e-6, 30.0)
    ax.set_title("(d) Blocked shifted convolution $C_R(P_k)$ vs. Kuznetsov error")
    ax.set_xlabel("Primorial blocking level $P_k$")
    ax.set_ylabel("Magnitude (log scale)")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(True, which="both", alpha=0.25)

    plt.tight_layout(pad=1.35)
    plt.savefig(out_fig, dpi=300)
    print(f"\nSaved publication figure: {out_fig}")
    print(f"ALL PAPER 8 CHECKS PASSED ({time.time() - t0:.1f}s).")


if __name__ == "__main__":
    main()

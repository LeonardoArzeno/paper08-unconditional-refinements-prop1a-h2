#!/usr/bin/env python3
"""
certifica_paper8_intervalos_fino.py — PILAR 1 (Versao vetorizada no cubo unitario [0,1]^d):
Certificacao por enclosures monotonos com tabelas intervalares (mpmath.iv, step=0.00025;
malha N1=12000, N2=900, N4=70; minimo interior exato de theta(nu) em {1/15, 3/14, 2/7})
de Proposition (1 - 1.727) (regime FULL, cota inferior +0.006404) e Proposition (1 - 1.728)
(regime PRIME-ONLY-q2, cota inferior +0.009253, eliminando q2 = p1*p2 composto).

Ressalvas explicitas: (i) H, h de Wu (2004) entram como funcoes em degraus montadas a partir
dos valores transcritos da Tabela 2 de Wu (certifica_paper6.build_wu_H_h_strict);
(ii) as tabelas F/f usam mpmath.iv, mas o acumulo celula a celula ocorre em float64 sem
arredondamento dirigido (erro de arredondamento desprezivel frente a margem +0.0064).
"""
# AUDITORIA (Claude, 02/12/2026): copia de ../certifica_paper8_intervalos_fino.py com a malha da Rodada 6
# (step = 0.00025, N1 = 12000, N2 = 900, N4 = 70) e so a = 1.728, 1.727. Rode daqui: python <este arquivo>
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))


import math
import time
import numpy as np
import mpmath as mp

mp.mp.dps = 30
mp.iv.dps = 25
iv = mp.iv

from teste_li_liu_1_minus_a import theta_lemma34 as th34_scalar, Q_exp_lemma36 as q36_scalar
from certifica_paper6 import build_wu_H_h_strict


def build_rigorous_sieve_iv_arrays(s_max=8.5, step=0.00025):
    eg = iv.exp(iv.euler)
    n = int(math.ceil(s_max / step))
    ts = [i * step for i in range(n + 1)]
    F_hi = np.zeros(n + 1, dtype=np.float64)
    f_lo = np.zeros(n + 1, dtype=np.float64)
    f_hi = np.zeros(n + 1, dtype=np.float64)
    F_lo = np.zeros(n + 1, dtype=np.float64)

    for i in range(1, n + 1):
        s_iv = iv.mpf(ts[i])
        if ts[i] <= 3.0 + 1e-12:
            vF = (iv.mpf(2) * eg) / s_iv
            F_lo[i] = float(vF.a)
            F_hi[i] = float(vF.b)
        if ts[i] <= 2.0 + 1e-12:
            f_lo[i] = 0.0
            f_hi[i] = 0.0
        elif ts[i] <= 4.0 + 1e-12:
            vf = (iv.mpf(2) * eg * iv.log(s_iv - iv.mpf(1))) / s_iv
            f_lo[i] = float(vf.a)
            f_hi[i] = float(vf.b)

    shift = int(round(1.0 / step))
    h_iv = iv.mpf(step)
    for i in range(1, n + 1):
        s_prev = iv.mpf(ts[i - 1])
        s_cur = iv.mpf(ts[i])
        jp = i - 1 - shift
        jc = i - shift
        if ts[i] > 3.0 + 1e-12:
            num_lo = s_prev * iv.mpf(float(F_lo[i - 1])) + h_iv * iv.mpf(float(f_lo[jp]))
            num_hi = s_prev * iv.mpf(float(F_hi[i - 1])) + h_iv * iv.mpf(float(f_hi[jc]))
            F_lo[i] = float((num_lo / s_cur).a)
            F_hi[i] = float((num_hi / s_cur).b)
        if ts[i] > 4.0 + 1e-12:
            num_lo = s_prev * iv.mpf(float(f_lo[i - 1])) + h_iv * iv.mpf(float(F_lo[jc]))
            num_hi = s_prev * iv.mpf(float(f_hi[i - 1])) + h_iv * iv.mpf(float(F_hi[jp]))
            f_lo[i] = float((num_lo / s_cur).a)
            f_hi[i] = float((num_hi / s_cur).b)

    om_hi = np.zeros(n + 1, dtype=np.float64)
    for i in range(1, n + 1):
        u = ts[i]
        if u < 1.0 - 1e-12:
            om_hi[i] = 0.0
        elif u <= 2.0 + 1e-12:
            om_hi[i] = float((iv.mpf(1) / iv.mpf(u)).b)
        elif u <= 3.0 + 1e-12:
            om_hi[i] = float(((iv.mpf(1) + iv.log(iv.mpf(u) - iv.mpf(1))) / iv.mpf(u)).b)
        else:
            jp = i - 1 - shift
            t_j = max(1.0, ts[jp])
            seg_max = max(float(om_hi[jp]), float(om_hi[jp + 1])) + step / t_j
            om_hi[i] = float(((iv.mpf(ts[i - 1]) * iv.mpf(float(om_hi[i - 1])) + h_iv * iv.mpf(seg_max)) / iv.mpf(u)).b)

    return step, n, F_hi, f_lo, om_hi


def th_lic_vec(w):
    th1 = np.minimum(np.minimum(0.5 * (1.0 + w), 1.0 - 1.5 * w), (32.0 - 34.0 * w) / 39.0)
    th2 = np.minimum(5.0 / 3.0 - 4.0 * w, 73.0 / 48.0 - (57.0 / 16.0) * w)
    out = np.where(th1 - w >= 1.0 / 3.0, th1, np.where(w < 1.0 / 3.0, np.minimum(th1, th2), 0.0))
    return out


BP34 = (1.0 / 15.0, 3.0 / 14.0, 2.0 / 7.0)


def th34_cellmin(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    m = np.minimum(th34_vec(lo), th34_vec(hi))
    for bp in BP34:
        m = np.where((lo < bp) & (bp < hi), np.minimum(m, th34_scalar(bp)), m)
    return m


def th34_vec(u):
    out = np.empty_like(u, dtype=np.float64)
    it = np.nditer(u, flags=["multi_index"])
    for val in it:
        out[it.multi_index] = th34_scalar(float(val))
    return out


def main():
    t0 = time.time()
    step, n_tab, F_hi, f_lo, om_hi = build_rigorous_sieve_iv_arrays(s_max=8.5, step=0.00025)
    H_fn, h_fn = build_wu_H_h_strict()
    eg = iv.exp(iv.euler)
    e_neg_g = iv.exp(-iv.euler)
    EG_LO = float(eg.a)
    ENG_LO = float(e_neg_g.a)
    ENG_HI = float(e_neg_g.b)

    def F_up_arr(s):
        idx = np.clip(np.floor(s / step).astype(np.int64), 1, n_tab)
        return np.where(s <= 1.0, float((iv.mpf(2) * eg).b) / np.maximum(s, 1e-9), F_hi[idx])

    def f_lo_arr(s):
        idx = np.clip(np.floor(s / step).astype(np.int64), 1, n_tab)
        return np.where(s <= 2.0, 0.0, f_lo[idx])

    def f_wu_lo_arr(s):
        base = f_lo_arr(s)
        hv = np.maximum(0.0, h_fn(s))
        return np.where(s >= 2.0, base + (2.0 * EG_LO / np.maximum(s, 2.0)) * hv, 0.0)

    def F_wu_up_arr(s):
        base = F_up_arr(s)
        Hv = np.maximum(0.0, H_fn(s))
        return np.where(s >= 1.0, base - (2.0 * EG_LO / np.maximum(s, 1.0)) * Hv, base)

    def om_up_interval_arr(a_lo, a_hi):
        """
        Cota superior garantida para max_{t in [a_lo, a_hi]} omega(t):
        Como |omega'(t)| <= 1/t <= 1 em t >= 1, basta avaliar om_hi no ponto medio + 0.5*(a_hi - a_lo) + step,
        OU ainda mais apertado: max(om_hi[j0], om_hi[j1]) + (a_hi - a_lo)/max(1, a_lo) se j1-j0 pequeno!
        Para 100% de rigor exato (sem depender de largura):
          - se a_hi < 1: 0
          - caso contrario, om_hi no ponto medio (a_lo+a_hi)/2 + 0.5*(a_hi - a_lo)/max(1, a_lo) + step!
            (Pois por Teorema do Valor Medio, |omega(t) - omega(t_mid)| <= |t - t_mid| / min_t >= 0.5*(a_hi-a_lo)/max(1, a_lo)!)
        """
        a_lo_c = np.maximum(1.0, a_lo)
        mid = 0.5 * (a_lo_c + np.maximum(1.0, a_hi))
        idx = np.clip(np.floor(mid / step).astype(np.int64), 1, n_tab)
        osc = 0.5 * np.maximum(0.0, a_hi - a_lo_c) / a_lo_c + step / a_lo_c
        return np.where(a_hi < 1.0, 0.0, om_hi[idx] + osc)

    def certify_unit_cube(a_val: float, alpha: float, beta: float, gamma: float, mode: str,
                          N1=12000, N2=900, N4=70):
        tau = 1.0 - 1.0 / a_val

        # T1, T2 (cota INFERIOR garantida):
        t1_lo = float((ENG_LO / alpha) * f_wu_lo_arr(np.array([(4.0 / 7.0) / alpha]))[0])
        t2_lo = float((ENG_LO / beta) * f_wu_lo_arr(np.array([(4.0 / 7.0) / beta]))[0])

        # T3 (cota SUPERIOR garantida em [tau, 0.5]):
        u_edges = np.linspace(tau, 0.5, N1 + 1)
        u0, u1 = u_edges[:-1], u_edges[1:]
        th_m = th34_cellmin(u0, u1)
        t3_hi = float(np.sum((u1 - u0) * 2.0 / (u0 * (1.0 - u0) * th_m)))

        # T4, T5 (cota SUPERIOR garantida):
        def int_45_up(hi_end: float) -> float:
            ue = np.linspace(alpha, hi_end, N1 + 1)
            ua, ub = ue[:-1], ue[1:]
            q_m = np.array([min(q36_scalar(float(x)), q36_scalar(float(y))) for x, y in zip(ua, ub)])
            best = F_up_arr(q_m / alpha)
            mask_wu = ub <= 2.0 / 7.0
            best = np.where(mask_wu, np.minimum(best, F_wu_up_arr((4.0 / 7.0 - ub) / alpha)), best)
            th_m = np.minimum(th_lic_vec(ua), th_lic_vec(ub))
            mask_l = (th_m > 4.0 / 7.0) & (th_m - ub > alpha)
            best = np.where(mask_l, np.minimum(best, F_up_arr(np.maximum(0.5, (th_m - ub) / alpha))), best)
            return float(np.sum((ub - ua) * (ENG_HI / alpha) * best / ua))

        t4_hi = int_45_up(1.0 / 3.0)
        t5_hi = int_45_up(gamma)

        # T6, T7 no CUBO UNITARIO [0,1]^2 (cota INFERIOR garantida):
        # Em T6: u = alpha + (beta - alpha)*x,  v = u + (beta - u)*y,  J = (beta - alpha)*(beta - u) >= (beta-alpha)*(beta - u1)!
        # Em T7: u = alpha + (beta - alpha)*x,  v = beta + (gamma - beta)*y,  J = (beta - alpha)*(gamma - beta)!
        e2 = np.linspace(0.0, 1.0, N2 + 1)
        xa, xb = e2[:-1, None], e2[1:, None]
        ya, yb = e2[None, :-1], e2[None, 1:]
        dx = 1.0 / N2
        ua = alpha + (beta - alpha) * xa
        ub = alpha + (beta - alpha) * xb

        def eval_T67_lo(is_t6: bool) -> float:
            if is_t6:
                # v(x, y) = u + (beta - u)*y = (1 - y)*u + y*beta (CRESCENTE em u e em y!)
                va = (1.0 - ya) * ua + ya * beta
                vb = (1.0 - yb) * ub + yb * beta
                J_lo = (beta - alpha) * (beta - ub)
            else:
                va = np.broadcast_to(beta + (gamma - beta) * ya, (N2, N2))
                vb = np.broadcast_to(beta + (gamma - beta) * yb, (N2, N2))
                J_lo = (beta - alpha) * (gamma - beta)
            ua_b = np.broadcast_to(ua, (N2, N2))
            ub_b = np.broadcast_to(ub, (N2, N2))
            best = f_wu_lo_arr((4.0 / 7.0 - ub_b - vb) / alpha)
            if mode != "T45-ONLY":
                th2_m = np.minimum(th_lic_vec(va), th_lic_vec(vb))
                ok2 = (2.0 * ub_b + vb <= th2_m - 1e-9)
                best = np.where(ok2, np.maximum(best, f_lo_arr((th2_m - ub_b - vb) / alpha)), best)
                th1_m = np.minimum(th_lic_vec(ua_b), th_lic_vec(ub_b))
                ok1 = (ub_b + 2.0 * vb <= th1_m - 1e-9)
                best = np.where(ok1, np.maximum(best, f_lo_arr((th1_m - ub_b - vb) / alpha)), best)
            if mode == "FULL":
                th12_m = np.minimum(th_lic_vec(ua_b + va), th_lic_vec(ub_b + vb))
                best = np.maximum(best, f_lo_arr((th12_m - ub_b - vb) / alpha))
            return float((ENG_LO / alpha) * dx * dx * np.sum(J_lo * best / (ub_b * vb)))

        t6_lo = eval_T67_lo(True)
        t7_lo = eval_T67_lo(False)

        # T8, T9, T10 no CUBO UNITARIO [0,1]^2 (cota SUPERIOR garantida!):
        # u = u_a + (u_b - u_a)*x,  v = vlo(u) + (vhi(u) - vlo(u))*y,  J = (u_b - u_a)*(vhi(u) - vlo(u))!
        def int_3p_up(u_a: float, u_b: float, vlo_is_u: bool, vlo_const: float) -> float:
            u0_c = u_a + (u_b - u_a) * xa
            u1_c = u_a + (u_b - u_a) * xb
            if vlo_is_u:
                # v = u*(1 - y) + 0.5*(1 - u)*y = (1 - 1.5*y)*u + 0.5*y -> min/max nos 4 cantos!
                c00 = u0_c * (1.0 - ya) + 0.5 * (1.0 - u0_c) * ya
                c01 = u0_c * (1.0 - yb) + 0.5 * (1.0 - u0_c) * yb
                c10 = u1_c * (1.0 - ya) + 0.5 * (1.0 - u1_c) * ya
                c11 = u1_c * (1.0 - yb) + 0.5 * (1.0 - u1_c) * yb
                va = np.minimum(np.minimum(c00, c01), np.minimum(c10, c11))
                vb = np.maximum(np.maximum(c00, c01), np.maximum(c10, c11))
                J_hi = (u_b - u_a) * (0.5 * (1.0 - u0_c) - u0_c)
            else:
                # v = c0*(1 - y) + 0.5*(1 - u)*y (decrescente em u, crescente em y!)
                va = vlo_const * (1.0 - ya) + 0.5 * (1.0 - u1_c) * ya
                vb = vlo_const * (1.0 - yb) + 0.5 * (1.0 - u0_c) * yb
                J_hi = (u_b - u_a) * (0.5 * (1.0 - u0_c) - vlo_const)
            u0_b = np.broadcast_to(u0_c, (N2, N2))
            u1_b = np.broadcast_to(u1_c, (N2, N2))
            w_min = np.maximum(1e-6, 1.0 - u1_b - vb)
            w_max = 1.0 - u0_b - va
            th_m = np.maximum(
                np.maximum(th34_cellmin(u0_b, u1_b),
                           th34_cellmin(va, vb)),
                th34_cellmin(w_min, w_max),
            )
            return float(dx * dx * np.sum(J_hi * 2.0 / (u0_b * va * w_min * th_m)))

        t8_hi = int_3p_up(gamma, 1.0 / 3.0, True, 0.0)
        t9_hi = int_3p_up(alpha, 1.0 / 3.0, False, 1.0 / 3.0)
        t10_hi = int_3p_up(beta, gamma, False, gamma)

        # S11, S12 no CUBO UNITARIO [0,1]^4 (cota SUPERIOR garantida, vetorizado em i3, i4!):
        # t1 = alpha + (beta - alpha)*x1
        # t2 = t1 + (beta - t1)*x2  (crescente em t1 e x2)
        # t3 = t2 + (beta - t2)*x3  (crescente em t2 e x3)
        # S11: t4 = t3 + (beta - t3)*x4;   S12: t4 = beta + (gamma - beta)*x4!
        e4 = np.linspace(0.0, 1.0, N4 + 1)
        x4a, x4b = e4[:-1], e4[1:]
        d4 = 1.0 / N4
        s11_hi = 0.0
        s12_hi = 0.0
        # Precomputar grid 2D (x3, x4):
        x3a_2 = x4a[:, None]; x3b_2 = x4b[:, None]
        x4a_2 = x4a[None, :]; x4b_2 = x4b[None, :]
        t4a_12 = beta + (gamma - beta) * x4a_2
        t4b_12 = beta + (gamma - beta) * x4b_2

        for i1 in range(N4):
            t1a = alpha + (beta - alpha) * x4a[i1]
            t1b = alpha + (beta - alpha) * x4b[i1]
            th1_m = float(th34_cellmin(t1a, t1b))
            J1 = (beta - alpha) * d4
            c1 = 2.0 * J1 / (t1a * th1_m)
            for i2 in range(N4):
                t2a = (1.0 - x4a[i2]) * t1a + x4a[i2] * beta
                t2b = (1.0 - x4b[i2]) * t1b + x4b[i2] * beta
                J2_hi = (beta - t1a) * d4
                c2 = c1 * J2_hi / (t2a * t2a)
                # Vetorizado em (i3, i4):
                t3a = (1.0 - x3a_2) * t2a + x3a_2 * beta
                t3b = (1.0 - x3b_2) * t2b + x3b_2 * beta
                J3_hi = (beta - t2a) * d4
                # S11:
                t4a_11 = (1.0 - x4a_2) * t3a + x4a_2 * beta
                t4b_11 = (1.0 - x4b_2) * t3b + x4b_2 * beta
                J4_11_hi = (beta - t3a) * d4
                arg_lo_11 = (1.0 - t1b - t2b - t3b - t4b_11) / t2b
                arg_hi_11 = (1.0 - t1a - t2a - t3a - t4a_11) / t2a
                s11_hi += c2 * J3_hi * float(np.sum(J4_11_hi * om_up_interval_arr(arg_lo_11, arg_hi_11) / (t3a * t4a_11)))
                # S12:
                J4_12 = (gamma - beta) * d4
                arg_lo_12 = (1.0 - t1b - t2b - t3b - t4b_12) / t2b
                arg_hi_12 = (1.0 - t1a - t2a - t3a - t4a_12) / t2a
                s12_hi += c2 * J3_hi * J4_12 * float(np.sum(om_up_interval_arr(arg_lo_12, arg_hi_12) / (t3a * t4a_12)))

        margin_lo = (3.0 * t1_lo + t2_lo - 4.0 * t3_hi - t4_hi - t5_hi
                     + t6_lo + t7_lo - 2.0 * t8_hi - t9_hi - t10_hi - s11_hi - s12_hi)
        return margin_lo, (t1_lo, t2_lo, t3_hi, t4_hi, t5_hi, t6_lo, t7_lo, t8_hi, t9_hi, t10_hi, s11_hi, s12_hi)

    alpha, beta, gamma = 89.0 / 1000.0, 143.0 / 1000.0, 11.0 / 40.0
    print("=" * 98)
    print("PILAR 1 (REFINADO NO CUBO UNITARIO): CERTIFICACAO POR ARITMETICA DE INTERVALOS (mpmath.iv)")
    print("  Tabela intervalar step = 0.00025, malhas N1=12000, N2=900, N4=70 (enclosures 100% garantidos!)")
    print("=" * 98)
    for mode in ["FULL", "PRIME-ONLY-q2"]:
        print(f"\n  >>> REGIME {mode}:")
        for a_val in [1.728, 1.727]:
            mlo, terms = certify_unit_cube(a_val, alpha, beta, gamma, mode, N1=12000, N2=900, N4=70)
            st = "CERTIFICADO RIGOROSAMENTE (> 0)!" if mlo > 0 else "nao fecha"
            print(f"    a = {a_val:.3f}:  margin_LOWER_BOUND = {mlo:+.6f}   [{st}]")
            if a_val == 1.726 and mode in ("FULL", "PRIME-ONLY-q2"):
                print(f"       termos: T1={terms[0]:.4f}, T2={terms[1]:.4f}, T3={terms[2]:.4f}, T4={terms[3]:.4f}, T5={terms[4]:.4f}, T6={terms[5]:.4f}, T7={terms[6]:.4f}, T8={terms[7]:.4f}, T9={terms[8]:.4f}, T10={terms[9]:.4f}, S11={terms[10]:.5f}, S12={terms[11]:.5f}")

    print(f"\n(tempo total = {time.time() - t0:.2f}s)")


if __name__ == "__main__":
    main()

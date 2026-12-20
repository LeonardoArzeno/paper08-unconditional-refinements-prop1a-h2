# -*- coding: utf-8 -*-
"""
Self-contained directed-rounding interval certificate for Paper 8 v3.0:
  "Unconditional Refinements of Proposition (1 - a) and Goldbach Proposition (1 + a),
   Multi-Profile Fractional Bounds for H_2, and Rational Shifted Convolutions for r(n)"

Certifies with outward-rounded IEEE-754 float64 (math.nextafter) + 40-digit mpmath.iv:
  1. Theorem 1.1 (Fixed-shift / Twin Proposition (1 - a) and r(p+2) band gap):
     - Pure Pascadi (2505.00653v2 Prop. 4.4, Prop. 5.2, Thm. 5.4; ZERO Wu table, prime-only q_2)
     - Pascadi + Wu at level 4/7 only (ZERO Wu above 4/7, prime-only q_2)
  2. Theorem 1.2 (Goldbach Proposition (1 + a), uniform in even N):
     - Pure Lichtman (2309.08522 Prop. 5.2, Prop. 6.1, Prop. 6.6 + degenerate case alpha=1
       + Q_3=1 in g_3 + certified switching K_hi = 2*C_sw^GB <= 6.8842; ZERO Wu table, prime-only q_2)

All outputs written in clean UTF-8.
"""

from __future__ import annotations

import json
import math
import pathlib
import time

import mpmath as mp
import numpy as np

mp.mp.dps = 40
iv = mp.iv
iv.dps = 40

NX = math.nextafter
INF = math.inf
TH = 7.0 / 32.0
FOLGA = 1e-8  # generous relative safety margin for float64 summation rounding


def dn(x: float) -> float:
    return NX(float(x), -INF)


def up(x: float) -> float:
    return NX(float(x), INF)


def dn_arr(a: np.ndarray) -> np.ndarray:
    return np.nextafter(np.asarray(a, dtype=float), -np.inf)


def up_arr(a: np.ndarray) -> np.ndarray:
    return np.nextafter(np.asarray(a, dtype=float), np.inf)


def ivf(x) -> tuple[float, float]:
    return dn(float(x.a)), up(float(x.b))


EG_lo, EG_hi = ivf(iv.exp(iv.euler))
ENG_lo, ENG_hi = ivf(iv.exp(-iv.euler))


def nos_log(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = np.empty(len(x))
    hi = np.empty(len(x))
    for j, xx in enumerate(x):
        lo[j], hi[j] = ivf(iv.log(iv.mpf(float(xx))))
    return lo, hi


def med_log(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = nos_log(x)
    return np.maximum(dn_arr(lo[1:] - hi[:-1]), 0.0), up_arr(hi[1:] - lo[:-1])


def med_inv(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r_lo = dn_arr(1.0 / x)
    r_hi = up_arr(1.0 / x)
    return np.maximum(dn_arr(r_lo[:-1] - r_hi[1:]), 0.0), up_arr(r_hi[:-1] - r_lo[1:])


# ===========================================================================
# 1. Certified linear-sieve functions F, f and Buchstab omega (outward rounded)
# ===========================================================================
class CertifiedSieveTables:
    def __init__(self, s_max: float = 32.0, h_exp: int = 16, w_max: float = 12.0, hw_exp: int = 14):
        t0 = time.time()
        self.hs = 2.0 ** (-h_exp)
        n = int(round(s_max / self.hs))
        self.s = self.hs * np.arange(n + 1)
        self.F_lo = np.zeros(n + 1)
        self.F_hi = np.zeros(n + 1)
        self.f_lo = np.zeros(n + 1)
        self.f_hi = np.zeros(n + 1)
        self.F_lo[0] = self.F_hi[0] = INF
        step1 = int(round(1.0 / self.hs))

        for i in range(1, n + 1):
            si = self.s[i]
            if si <= 3.0:
                self.F_lo[i] = dn(dn(2.0 * EG_lo) / si)
                self.F_hi[i] = up(up(2.0 * EG_hi) / si)
            if 2.0 < si <= 4.0:
                ll, lh = ivf(iv.log(iv.mpf(si) - 1))
                self.f_lo[i] = dn(dn(dn(2.0 * EG_lo) * ll) / si)
                self.f_hi[i] = up(up(up(2.0 * EG_hi) * lh) / si)
            if si > 3.0:
                # (s F(s))' = f(s - 1), f increasing => f(s_{i-1}-1) <= f(t-1) <= f(s_i-1)
                j0, j1 = i - 1 - step1, i - step1
                s_prev = self.s[i - 1]
                self.F_lo[i] = dn(dn(dn(s_prev * self.F_lo[i - 1]) + dn(self.hs * self.f_lo[j0])) / si)
                self.F_hi[i] = up(up(up(s_prev * self.F_hi[i - 1]) + up(self.hs * self.f_hi[j1])) / si)
            if si > 4.0:
                # (s f(s))' = F(s - 1), F decreasing => F(s_i-1) <= F(t-1) <= F(s_{i-1}-1)
                j0, j1 = i - 1 - step1, i - step1
                s_prev = self.s[i - 1]
                self.f_lo[i] = dn(dn(dn(s_prev * self.f_lo[i - 1]) + dn(self.hs * self.F_lo[j1])) / si)
                self.f_hi[i] = up(up(up(s_prev * self.f_hi[i - 1]) + up(self.hs * self.F_hi[j0])) / si)

        # Buchstab omega(t) on [1, w_max], using exact closed forms on [1, 3]
        # and monotonicity of t * omega(t) on [3, w_max]: (t * omega(t))' = omega(t - 1) >= 0.
        self.hw = 2.0 ** (-hw_exp)
        nw = int(round((w_max - 1.0) / self.hw))
        self.tw = 1.0 + self.hw * np.arange(nw + 1)
        self.w_lo = np.zeros(nw + 1)
        self.w_hi = np.zeros(nw + 1)
        self.wc_lo = np.zeros(nw)
        self.wc_hi = np.zeros(nw)
        stepw = int(round(1.0 / self.hw))

        for i in range(nw + 1):
            t = float(self.tw[i])
            if t <= 2.0:
                self.w_lo[i] = dn(1.0 / t)
                self.w_hi[i] = up(1.0 / t)
            elif t <= 3.0:
                ll, lh = ivf(iv.log(iv.mpf(t) - 1))
                self.w_lo[i] = dn(dn(1.0 + ll) / t)
                self.w_hi[i] = up(up(1.0 + lh) / t)
            else:
                c_idx = i - 1 - stepw
                tp = float(self.tw[i - 1])
                self.w_lo[i] = dn(dn(dn(tp * self.w_lo[i - 1]) + dn(self.hw * self.wc_lo[c_idx])) / t)
                self.w_hi[i] = up(up(up(tp * self.w_hi[i - 1]) + up(self.hw * self.wc_hi[c_idx])) / t)
            if i >= 1:
                t0_, t1_ = float(self.tw[i - 1]), float(self.tw[i])
                if t1_ <= 2.0:
                    self.wc_lo[i - 1] = dn(1.0 / t1_)
                    self.wc_hi[i - 1] = up(1.0 / t0_)
                else:
                    self.wc_lo[i - 1] = dn(dn(t0_ * self.w_lo[i - 1]) / t1_)
                    self.wc_hi[i - 1] = up(up(t1_ * self.w_hi[i]) / t0_)

        # Suffix supremum of wc_hi for fast upper bounds on omega(t) for t >= t_min
        self.wc_sup_suffix = np.maximum.accumulate(self.wc_hi[::-1])[::-1]
        self.w_max = w_max
        print(f"Built certified F, f (h=2^-{h_exp}, s<={s_max}) and omega (h=2^-{hw_exp}, t<={w_max}) in {time.time()-t0:.1f}s")
        idx10 = int(round(10.0 / self.hs))
        print(f"  Check s=10: F in [{self.F_lo[idx10]:.6f}, {self.F_hi[idx10]:.6f}], f in [{self.f_lo[idx10]:.6f}, {self.f_hi[idx10]:.6f}]")

    def F_up(self, s_lo):
        """Guaranteed upper bound on F(s) for all s >= s_lo (since F is decreasing)."""
        x = np.asarray(s_lo, dtype=float)
        k = np.floor(x / self.hs).astype(np.int64)
        k = np.clip(k, 1, len(self.s) - 1)
        out = np.where(x <= 0.0, INF, np.where(x <= 3.0, up_arr(up(2.0 * EG_hi) / np.maximum(x, 1e-12)), self.F_hi[k]))
        return out

    def f_dn(self, s_lo):
        """Guaranteed lower bound on f(s) for all s >= s_lo (since f is increasing)."""
        x = np.asarray(s_lo, dtype=float)
        k = np.floor(x / self.hs).astype(np.int64)
        k = np.clip(k, 0, len(self.s) - 1)
        out = np.where(x <= 2.0, 0.0, self.f_lo[k])
        return out

    def w_sup_from(self, t_lo):
        """Guaranteed upper bound on sup_{t >= t_lo} omega(t)."""
        x = np.asarray(t_lo, dtype=float)
        # For t < 1, omega(t) = 0; for t >= 1, take suffix supremum of cell upper bounds (and 1.0 if t_lo <= 1).
        k = np.floor((x - 1.0) / self.hw).astype(np.int64)
        k_clip = np.clip(k, 0, len(self.wc_sup_suffix) - 1)
        return np.where(x <= 1.0, 1.0, self.wc_sup_suffix[k_clip])


# ===========================================================================
# 2. Certified Wu (2004) double-sieve table (ONLY used at level 4/7!)
# ===========================================================================
TAB_WU = [
    (2.1, 0.0287118), (2.2, 0.020399717), (2.3, 0.019005124), (2.4, 0.016618139),
    (2.5, 0.013597508), (2.6, 0.010644985), (2.7, 0.007155027), (2.8, 0.003741586),
    (2.9, 0.001087780),
]


class CertifiedWu47:
    def __init__(self, it: int = 6):
        self.hs = 2.0 ** -10
        s = 1.0 + self.hs * np.arange(int(9.0 / self.hs) + 1)
        self.s = s
        H = np.zeros(len(s))
        for k, x in enumerate(s):
            for shi, val in TAB_WU:
                if x <= shi + 1e-12:
                    H[k] = dn(val)
                    break
        Hbase = H.copy()
        mlo, _ = med_log(s)
        sh = int(1.0 / self.hs)
        j9 = int(round((9.0 - 1.0) / self.hs))
        h = np.zeros(len(s))
        for _ in range(it):
            parc = H[1:] * mlo
            parc[j9:] = 0.0
            cauda = np.concatenate([np.cumsum(parc[::-1])[::-1], [0.0]])
            h_new = np.zeros(len(s))
            idx = np.arange(len(s))
            ok = (s >= 2.0)
            h_new[ok] = cauda[idx[ok] - sh] * (1.0 - 1e-12)
            h = np.maximum(h, h_new)

            hh = h[1:].copy()
            hh[s[1:] < 2.0 + self.hs] = 0.0
            parc = hh * mlo
            parc[j9:] = 0.0
            cauda = np.concatenate([np.cumsum(parc[::-1])[::-1], [0.0]])
            H_new = Hbase.copy()
            okH = (s >= 2.0)
            H_new[okH] = np.maximum(Hbase[okH], cauda[idx[okH] - sh] * (1.0 - 1e-12))
            H = np.maximum(H, H_new)
        self.H, self.h = H, h

    def H_lo(self, x):
        x = np.asarray(x, dtype=float)
        k = np.ceil((x - 1.0) / self.hs + 1e-9).astype(np.int64)
        dentro = (x >= 1.0) & (k <= len(self.s) - 1)
        return np.where(dentro, self.H[np.clip(k, 0, len(self.s) - 1)], 0.0)

    def h_lo(self, x):
        x = np.asarray(x, dtype=float)
        k = np.ceil((x - 1.0) / self.hs + 1e-9).astype(np.int64)
        dentro = (x >= 2.0) & (k <= len(self.s) - 1)
        return np.where(dentro, self.h[np.clip(k, 0, len(self.s) - 1)], 0.0)


def F_wu47_up(C: CertifiedSieveTables, W: CertifiedWu47, s0, s1):
    return C.F_up(s0) - dn_arr((2.0 * EG_lo) / np.maximum(s1, 1e-12)) * W.H_lo(s1) * (1.0 - 1e-12)


def f_wu47_dn(C: CertifiedSieveTables, W: CertifiedWu47, s0, s1):
    return C.f_dn(s0) + np.where(s0 >= 2.0, dn_arr((2.0 * EG_lo) / np.maximum(s1, 1e-12)) * W.h_lo(s1) * (1.0 - 1e-12), 0.0)


# ===========================================================================
# 3. Continuum box lower bounds on Pascadi (Thm 5.4 / Prop 4.4) and Lichtman (Prop 6.6 / 5.2)
# ===========================================================================
def th1_box_lo(mode: str, t0, t1):
    t0 = np.asarray(t0, dtype=float)
    t1 = np.asarray(t1, dtype=float)
    if mode == 'twin':
        return np.maximum(0.5, np.minimum(0.5 * (1.0 + t0), 1.0 - 1.5 * t1)) - 1e-12
    else:
        a = 0.5 * (1.0 + t0)
        b = (1.0 - (1.5 - 2.0 * TH) * t1) / (1.0 + TH)
        c = 1.0 - (TH + 3.0 * t1) / 2.0
        return np.maximum(0.5, np.minimum(np.minimum(a, b), c)) - 1e-12


def psi_box_lo(x_lo, y_hi):
    return np.where(x_lo >= y_hi, x_lo, 0.0)


def th3_box_lo(mode: str, t1: tuple, t2: tuple, t3: tuple) -> float:
    a1, b1 = t1; a2, b2 = t2; a3, b3 = t3
    if mode == 'twin':
        def wfn(x, y, z):
            m = min((5.0 - 3.0 * z[1]) / 8.0, 1.0 - 2.0 * y[1]) - 1e-12
            return m if m >= 0.5 * (1.0 + x[1]) + 1e-12 else 0.0
    else:
        def wfn(x, y, z):
            m = min(((5.0 - 4.0 * TH) - (3.0 - 4.0 * TH) * z[1]) / (8.0 - 6.0 * TH),
                    (5.0 - TH - 3.0 * z[1]) / 8.0, 1.0 - 2.0 * y[1]) - 1e-12
            return m if m >= 0.5 * (1.0 + x[1]) + 1e-12 else 0.0

    cands = [
        0.5,
        float(th1_box_lo(mode, a1, b1)),
        float(th1_box_lo(mode, a2, b2)),
        float(th1_box_lo(mode, a1 + a2, b1 + b2)),
        float(th1_box_lo(mode, a1 + a2 + a3, b1 + b2 + b3)),
        wfn(t1, t2, t3),
        wfn(t2, t1, t3),
        float(psi_box_lo(th1_box_lo(mode, a1 + a3, b1 + b3), b1 + 2.0 * b2 + b3 + 1e-12)),
        float(psi_box_lo(th1_box_lo(mode, a2 + a3, b2 + b3), 2.0 * b1 + b2 + b3 + 1e-12)),
    ]
    return max(cands)


def certify_th0(mode: str, u_max: float, n: int = 40) -> float:
    """Guaranteed continuum lower bound on inf_{0 <= t3 <= t2 <= t1 <= u_max} theta(t1, t2, t3)."""
    g = np.linspace(0.0, u_max, n + 1)
    mn = 1.0
    for i in range(n):
        ti = (float(g[i]), float(g[i + 1]))
        for j in range(i + 1):
            tj = (float(g[j]), float(g[j + 1]))
            for k in range(j + 1):
                tk = (float(g[k]), float(g[k + 1]))
                v = th3_box_lo(mode, ti, tj, tk)
                if v < mn:
                    mn = v
    return mn


def certify_th_u_env(mode: str, u_grid: np.ndarray, al: float, n_al: int = 20) -> np.ndarray:
    """For each cell [u_grid[m], u_grid[m+1]] with u_grid[m+1] <= mu, compute the guaranteed
    continuum lower bound on inf_{0 <= t3 <= t2 <= al} theta(t1, t2, t3) over t1 in [u_m, u_{m+1}].
    By Lemma 4.5(i)-(ii) (jacobsthal v2), for S(A_{p1}, x^al) with d = p1*c, omega(d)<=2 has
    d <= x^{u+al} < x^{1/2} (BV), while omega(d)>=3 has d in D^-(D) with t1=u<=mu and t3<=t2<=al,
    covered verbatim by Pascadi Thm. 5.4(b) / Lichtman Prop. 6.6(b)!
    """
    mu = 0.25 if mode == 'twin' else (1.0 - TH) / 4.0
    g = np.linspace(0.0, al, n_al + 1)
    out = np.full(len(u_grid) - 1, 0.5)
    for m in range(len(u_grid) - 1):
        u0, u1 = float(u_grid[m]), float(u_grid[m + 1])
        if u1 > mu + 1e-12:
            continue
        mn = 1.0
        for j in range(n_al):
            tj = (float(g[j]), float(g[j + 1]))
            for k in range(j + 1):
                tk = (float(g[k]), float(g[k + 1]))
                v = th3_box_lo(mode, (u0, u1), tj, tk)
                if v < mn:
                    mn = v
        out[m] = mn
    return out


def certify_th_uv_env(mode: str, u_grid: np.ndarray, v_grid: np.ndarray, al: float, n_al: int = 16) -> np.ndarray:
    """For each box (u in [u_i, u_{i+1}], v in [v_j, v_{j+1}]) with u <= v <= mu, compute the
    guaranteed continuum lower bound on inf_{0 <= t3 <= al} theta(v, u, t3).
    For S(A_{p1 p2}, x^al) with d = p2*p1*c (p2 >= p1 >= x^al > gpf(c)):
      - omega(d) = 2 (c=1): d = p1*p2 <= x^{u+v} <= x^{2*mu} <= x^{1/2} (BV);
      - omega(d) >= 3: d in D^-(D) whenever v + 3*u <= th, covered by Pascadi Thm 5.4(b) / Lichtman Prop 6.6(b)!
    """
    mu = 0.25 if mode == 'twin' else (1.0 - TH) / 4.0
    g = np.linspace(0.0, al, n_al + 1)
    nu, nv = len(u_grid) - 1, len(v_grid) - 1
    out = np.full((nu, nv), 0.5)
    for j in range(nv):
        v0, v1 = float(v_grid[j]), float(v_grid[j + 1])
        if v1 > mu + 1e-12:
            continue
        for i in range(nu):
            u0, u1 = float(u_grid[i]), float(u_grid[i + 1])
            if u0 > v1:
                continue
            mn = 1.0
            for k in range(n_al):
                tk = (float(g[k]), float(g[k + 1]))
                v = th3_box_lo(mode, (v0, v1), (u0, u1), tk)
                if v < mn:
                    mn = v
            out[i, j] = mn
    return out


def th_pasc_explicit_lo(w0, w1):
    """Pascadi Prop. 4.4 with one explicit prime factor q_2 ~ x^w (theta = 0)."""
    w0 = np.asarray(w0, dtype=float); w1 = np.asarray(w1, dtype=float)
    th1 = np.minimum(0.5 * (1.0 + w0), 1.0 - 1.5 * w1)
    cap = 5.0 / 3.0 - 4.0 * w1
    caso1 = (th1 - w1 >= 1.0 / 3.0 + 1e-12)
    return np.where(caso1, th1, np.where(w1 < 1.0 / 3.0, np.minimum(th1, cap), 0.0)) - 1e-12


def th_lic_explicit_gb_lo(w0, w1):
    """Lichtman Prop. 5.2 (alpha = 1, Goldbach uniform) with one explicit prime q_2 ~ x^w."""
    w0 = np.asarray(w0, dtype=float); w1 = np.asarray(w1, dtype=float)
    th1 = np.minimum(np.minimum(0.5 * (1.0 + w0), 1.0 - TH / 2.0 - 1.5 * w1),
                     (2.0 - (3.0 - 4.0 * TH) * w1) / (2.0 + 2.0 * TH))
    cap = np.minimum(5.0 / 3.0 - TH - 4.0 * w1, 5.0 / 3.0 - 2.0 * TH / 3.0 - (4.0 - 2.0 * TH) * w1)
    caso1 = (th1 - w1 >= 1.0 / 3.0 + 1e-12)
    return np.where(caso1, th1, np.where(w1 < 1.0 / 3.0, np.minimum(th1, cap), 0.0)) - 1e-12


def Q36_lo(u0, u1):
    """Li-Liu Lemma 3.6 exponent Q_1(u) for fixed shift."""
    u0 = np.asarray(u0, dtype=float); u1 = np.asarray(u1, dtype=float)
    c1 = np.where(u1 <= 2.0 / 7.0, 4.0 / 7.0 - u1, -1.0)
    c2 = np.where(u0 >= 2.0 / 7.0, np.maximum(2.0 - 6.0 * u1, 0.0), -1.0)
    c3 = np.where(u1 <= 1.0 / 3.0, 11.0 / 20.0 - u1, -1.0)
    return np.maximum(np.maximum(c1, c2), c3) - 1e-12


def th_sw_pasc_lo(w0, w1):
    """Switched upper-bound level for fixed shift:
    - w1 <= 1/3: Pascadi Prop. 5.2 gives 3/5 = 0.600 on D^+(x^{3/5})
    - w0 >= 1/3, w1 <= 0.495: Q_3=1 (Pascadi Prop. 4.4) gives min((2+3w)/5, 1-w) (concave => min at endpoints)
    - cells straddling 1/3 or > 0.495: conservative minimum!
    """
    w0 = np.asarray(w0, dtype=float); w1 = np.asarray(w1, dtype=float)
    f_q3 = lambda w: np.where(w <= 0.495, np.maximum(0.5, np.minimum((2.0 + 3.0 * w) / 5.0, 1.0 - w)), 0.5)
    q3_box = np.where(w1 <= 0.495, np.minimum(f_q3(w0), f_q3(w1)), 0.5)
    return np.where(w1 <= 1.0 / 3.0, 0.60 - 1e-12,
                    np.where(w0 >= 1.0 / 3.0, q3_box - 1e-12,
                             np.minimum(0.60, q3_box) - 1e-12))


def th_q3_gb_box_lo(w0, w1):
    """Goldbach Q_3=1 level (Lichtman Prop. 5.2) on [0.30, 0.495], BV 1/2 above 0.495."""
    w0 = np.asarray(w0, dtype=float); w1 = np.asarray(w1, dtype=float)
    f_q3 = lambda w: np.where(w <= 0.495, np.maximum(0.5, np.minimum((2.0 - TH + 3.0 * w) / 5.0, 1.0 - w)), 0.5)
    return np.where(w1 <= 0.495, np.minimum(f_q3(w0), f_q3(w1)) - 1e-12, 0.5 - 1e-12)


# ===========================================================================
# 4. Exact certified Goldbach switching constant C_sw^GB <= 3.4421 (K_hi = 6.8842)
# ===========================================================================
def certify_goldbach_Csw(C: CertifiedSieveTables) -> float:
    z0 = 0.10
    z1 = 25.0 / 128.0  # 0.1953125
    th0 = certify_th0('gb', z0, n=40)
    ub0 = up(up(ENG_hi / z0) * float(C.F_up(dn(th0 / z0))))
    n_sub = 4000
    t = np.linspace(z0, z1, n_sub + 1)
    inv_lo, _ = med_inv(t)
    t0_, t1_ = t[:-1], t[1:]
    th_t = th1_box_lo('gb', t0_, t1_)
    ok = (3.0 * t1_ <= th_t)
    s_lo = dn_arr((th_t - t1_) / t1_)
    sub_lo = dn(ENG_lo * float(np.sum(np.where(ok, C.f_dn(s_lo) * inv_lo, 0.0)))) * (1.0 - FOLGA)
    C_sw_hi = up(ub0 - sub_lo) * (1.0 + FOLGA)
    print(f"[CERTIFIED Goldbach switching] th0(0.10) >= {th0:.6f}, ub0 <= {ub0:.6f}, sub >= {sub_lo:.6f} ==> C_sw^GB <= {C_sw_hi:.6f}")
    return C_sw_hi


# ===========================================================================
# 5. Exact closed-form directed-rounding upper bound on t3 / g3 (Q_3 = 1!)
# ===========================================================================
def exact_semiprime_t3_up(tau: float, factor_num: float) -> float:
    """Exact mpmath.iv upper bound on int_{tau}^{1/2} (factor_num / th(u)) du/(u(1-u)),
    where th(u) = 1 - u on [tau, 0.495] (valid since tau >= 0.405 > 103/256 > 3/8!)
    and th(u) = 1/2 on [0.495, 0.50] (Bombieri-Vinogradov).
    Uses exact antiderivative:
      int du / (u (1 - u)^2) = log(u / (1 - u)) + 1 / (1 - u),
      int du / (u (1 - u))   = log(u / (1 - u)).
    """
    assert tau >= 0.403, f"Need tau > 103/256 = 0.40234, got {tau}"
    T = iv.mpf(str(tau))
    B = iv.mpf('0.495')
    H = iv.mpf('0.5')
    # Part 1: [tau, 0.495] with th(u) = 1 - u
    ant = lambda X: iv.log(X / (1 - X)) + 1 / (1 - X)
    part1 = iv.mpf(str(factor_num)) * (ant(B) - ant(T))
    # Part 2: [0.495, 0.50] with th(u) = 1/2 (so factor_num / (1/2) = 2 * factor_num)
    part2 = iv.mpf(str(2.0 * factor_num)) * (iv.log(H / (1 - H)) - iv.log(B / (1 - B)))
    return up(float((part1 + part2).b))


# ===========================================================================
# 6. Helper for exact 4D diagonal measures (s11, s12 / g11, g12)
# ===========================================================================
def pares_exatos_4d(t: np.ndarray):
    p12, p23, p34 = [], [], []
    for a, b in zip(t[:-1], t[1:]):
        A, B = iv.mpf(float(a)), iv.mpf(float(b))
        L = iv.log(B / A)
        p12.append(up(float((1 / A - (1 + L) / B).b)))
        p23.append(up(float((L / A - (1 / A - 1 / B)).b)))
        p34.append(up(float((L * L / 2).b)))
    return np.array(p12), np.array(p23), np.array(p34)


# ===========================================================================
# 7. Rigorous certificate for Theorem 1.1: Fixed-shift Proposition (1 - a)
# ===========================================================================
def certify_twins_p8_v3(C: CertifiedSieveTables, W: CertifiedWu47,
                        al: float, be: float, ga: float, use_wu47: bool,
                        n1: int = 30000, n2: int = 1200, n3p: int = 1200, n4: int = 60) -> dict:
    assert 1.0 / 18.0 < al < be < (1.0 - 3.0 * be) / 3.0 < ga < 1.0 / 3.0
    assert be + ga > 1.0 / 3.0

    th_al = certify_th0('twin', al, n=40)
    th_be = certify_th0('twin', be, n=40)
    cl, ch = dn(ENG_lo / al), up(ENG_hi / al)
    out = {'th_al': th_al, 'th_be': th_be}

    # t1, t2: Pascadi Thm 5.4(b) (and if use_wu47, max with Wu strictly at level 4/7!)
    t1_pasc = dn(cl * float(C.f_dn(dn(th_al / al))))
    t2_pasc = dn(dn(ENG_lo / be) * float(C.f_dn(dn(th_be / be))))
    if use_wu47:
        s1_47 = (4.0 / 7.0) / al
        s2_47 = (4.0 / 7.0) / be
        t1_wu = dn(cl * float(f_wu47_dn(C, W, np.array([dn(s1_47)]), np.array([up(s1_47)]))[0]))
        t2_wu = dn(dn(ENG_lo / be) * float(f_wu47_dn(C, W, np.array([dn(s2_47)]), np.array([up(s2_47)]))[0]))
        out['t1'] = max(t1_pasc, t1_wu)
        out['t2'] = max(t2_pasc, t2_wu)
    else:
        out['t1'] = t1_pasc
        out['t2'] = t2_pasc

    # t4, t5 (upper bound: includes Pascadi Thm 5.4(b) 3-prime envelope on u <= 1/4!)
    for key, hi in (('t4', 1.0 / 3.0), ('t5', ga)):
        u = np.unique(np.concatenate([np.linspace(al, hi, n1 + 1), [x for x in (0.25, 2.0 / 7.0) if al < x < hi]]))
        _, mhi = med_log(u)
        u0, u1 = u[:-1], u[1:]
        q36 = Q36_lo(u0, u1)
        th1 = th1_box_lo('twin', u0, u1)
        th_exp = th_pasc_explicit_lo(u0, u1)
        # Coarse continuum envelope of Thm 5.4(b) on [al, 0.25] (100 boxes, conservative on every fine cell!)
        u_env_grid = np.linspace(al, 0.25, 101)
        th_env_coarse = certify_th_u_env('twin', u_env_grid, al, n_al=20)
        idx_c = np.clip(np.searchsorted(u_env_grid, u1, side='right') - 1, 0, len(th_env_coarse) - 1)
        idx_c0 = np.clip(np.searchsorted(u_env_grid, u0, side='right') - 1, 0, len(th_env_coarse) - 1)
        th_env = np.where(u1 <= 0.25, np.minimum(th_env_coarse[idx_c0], th_env_coarse[idx_c]), 0.5)
        rem = q36
        rem = np.where((2.0 * u1 <= th1) & (th1 - u1 > al), np.maximum(rem, th1 - u1), rem)
        rem = np.where((2.0 * u1 <= th_env) & (th_env - u1 > al), np.maximum(rem, th_env - u1), rem)
        rem = np.where(th_exp - u1 > al, np.maximum(rem, th_exp - u1), rem)
        best = C.F_up(np.maximum(dn_arr(rem / al), 1e-9))
        if use_wu47:
            sw0 = dn_arr((4.0 / 7.0 - u1) / al)
            sw1 = up_arr((4.0 / 7.0 - u0) / al)
            best = np.where(u1 <= 2.0 / 7.0, np.minimum(best, F_wu47_up(C, W, sw0, sw1)), best)
        out[key] = ch * float(np.sum(best * mhi)) * (1.0 + FOLGA)

    # t6, t7 (lower bound, STRICTLY PRIME-ONLY q_2 + Pascadi Thm 5.4(b) strictly in D^-(D)!)
    def int67(vlo, vhi, tri):
        u = np.linspace(al, be, n2 + 1)
        v = np.linspace(vlo, vhi, n2 + 1)
        mu, _ = med_log(u)
        mv, _ = med_log(v)
        U0, V0 = np.meshgrid(u[:-1], v[:-1], indexing='ij')
        U1, V1 = np.meshgrid(u[1:], v[1:], indexing='ij')
        dentro = (U1 <= V0) if tri else np.ones_like(U0, dtype=bool)
        if use_wu47:
            best = f_wu47_dn(C, W, dn_arr((4.0 / 7.0 - U1 - V1) / al), up_arr((4.0 / 7.0 - U0 - V0) / al))
        else:
            best = C.f_dn(dn_arr((4.0 / 7.0 - U1 - V1) / al))
        tv = th_pasc_explicit_lo(V0, V1)
        best = np.where(2.0 * U1 + V1 <= tv - 1e-9, np.maximum(best, C.f_dn(dn_arr((tv - U1 - V1) / al))), best)
        tu = th_pasc_explicit_lo(U0, U1)
        best = np.where(U1 + 2.0 * V1 <= tu - 1e-9, np.maximum(best, C.f_dn(dn_arr((tu - U1 - V1) / al))), best)
        t1v = th1_box_lo('twin', V0, V1)
        best = np.where((V1 <= 0.25) & (V1 + 3.0 * U1 <= t1v - 1e-9),
                        np.maximum(best, C.f_dn(dn_arr((t1v - U1 - V1) / al))), best)
        # Coarse 2D continuum envelope of Pascadi Thm 5.4(b) on V <= 0.25 (60x60 boxes, conservative on every fine box!)
        if vlo < 0.25:
            v_top = min(vhi, 0.25)
            uc = np.linspace(al, be, 41)
            vc = np.linspace(vlo, v_top, 41)
            th_uv_c = certify_th_uv_env('twin', uc, vc, al, n_al=16)
            iu0 = np.clip(np.searchsorted(uc, u[:-1], side='right') - 1, 0, len(uc) - 2)
            iu1 = np.clip(np.searchsorted(uc, u[1:], side='right') - 1, 0, len(uc) - 2)
            iv0 = np.clip(np.searchsorted(vc, v[:-1], side='right') - 1, 0, len(vc) - 2)
            iv1 = np.clip(np.searchsorted(vc, v[1:], side='right') - 1, 0, len(vc) - 2)
            IU0, IV0 = np.meshgrid(iu0, iv0, indexing='ij')
            IU1, IV1 = np.meshgrid(iu1, iv1, indexing='ij')
            th_uv = np.minimum(np.minimum(th_uv_c[IU0, IV0], th_uv_c[IU0, IV1]),
                               np.minimum(th_uv_c[IU1, IV0], th_uv_c[IU1, IV1]))
            best = np.where((V1 <= 0.25) & (U1 <= V0) & (V1 + 3.0 * U1 <= th_uv - 1e-9),
                            np.maximum(best, C.f_dn(dn_arr((th_uv - U1 - V1) / al))), best)
        return cl * float(np.sum(np.where(dentro, best, 0.0) * np.outer(mu, mv))) * (1.0 - FOLGA)

    out['t6'] = int67(al, be, True)
    out['t7'] = int67(be, ga, False)

    # t8, t9, t10 (upper bound, using Pascadi Prop 5.2 = 3/5 on <=1/3 and Q_3=1 on [1/3, 0.495]!)
    def int3p(u_a, u_b, vlo_fn, vhi_fn):
        u = np.linspace(u_a, u_b, n3p + 1)
        vmin = float(np.min(vlo_fn(u)))
        vmax = float(np.max(vhi_fn(u)))
        v = np.linspace(vmin, vmax, n3p + 1)
        _, mu = med_log(u)
        _, mv = med_log(v)
        U0, V0 = np.meshgrid(u[:-1], v[:-1], indexing='ij')
        U1, V1 = np.meshgrid(u[1:], v[1:], indexing='ij')
        toca = (V1 >= np.minimum(vlo_fn(U0), vlo_fn(U1))) & (V0 <= np.maximum(vhi_fn(U0), vhi_fn(U1)))
        w0 = 1.0 - U1 - V1
        w1 = 1.0 - U0 - V0
        th = np.maximum(np.maximum(th_sw_pasc_lo(U0, U1), th_sw_pasc_lo(V0, V1)), th_sw_pasc_lo(w0, w1))
        integ = up_arr(2.0 / (dn_arr(np.maximum(w0, 1e-12)) * th))
        return float(np.sum(np.where(toca & (w0 > 0), integ, 0.0) * np.outer(mu, mv))) * (1.0 + FOLGA)

    out['t8'] = int3p(ga, 1.0 / 3.0, lambda U: U, lambda U: (1.0 - U) / 2.0)
    out['t9'] = int3p(al, 1.0 / 3.0, lambda U: np.full_like(U, 1.0 / 3.0), lambda U: (1.0 - U) / 2.0)
    out['t10'] = int3p(be, ga, lambda U: np.full_like(U, ga), lambda U: (1.0 - U) / 2.0)

    # s11, s12 (upper bound, Pascadi Prop. 5.2 = 3/5 on t1 <= be < 1/3, exact 4D diagonal measures!)
    def s1112(caso):
        t = np.linspace(al, be, n4 + 1)
        _, lg = med_log(t)
        _, i2 = med_inv(t)
        p12, p23, p34 = pares_exatos_4d(t)
        t4v = t if caso == 11 else np.linspace(be, ga, n4 + 1)
        _, lg4 = med_log(t4v)
        I3, I4 = np.meshgrid(np.arange(n4), np.arange(n4), indexing='ij')
        A3, A4 = np.meshgrid(t[:-1], t4v[:-1], indexing='ij')
        B3, B4 = np.meshgrid(t[1:], t4v[1:], indexing='ij')
        W34 = np.outer(lg, lg4)
        if caso == 11:
            W34 = np.where(I3 == I4, p34[I3], W34)
        c_sw = up(10.0 / 3.0)  # Pascadi Prop. 5.2 level 3/5 => 2/(3/5) = 10/3
        tot = 0.0
        for i1 in range(n4):
            a1, b1 = t[i1], t[i1 + 1]
            for i2_ in range(i1, n4):
                a2, b2 = t[i2_], t[i2_ + 1]
                W12 = p12[i1] if i1 == i2_ else lg[i1] * i2[i2_]
                toca = (a2 <= B3) & (I3 >= i2_)
                if caso == 11:
                    toca &= (A3 <= B4) & (I4 >= I3)
                arg = (1.0 - b1 - b2 - B3 - B4) / b2
                ws = C.w_sup_from(dn_arr(arg) - 1e-12)
                peso = W12 * W34
                alt = lg[i1] * p23[i2_] * (lg4[I4] if caso == 12 else np.where(I3 == I4, lg4[I4], lg4[I4]))
                peso = np.where(I3 == i2_, np.minimum(peso, alt), peso)
                tot += c_sw * float(np.sum(np.where(toca, ws * peso, 0.0)))
        return tot * (1.0 + FOLGA)

    out['s11'] = s1112(11)
    out['s12'] = s1112(12)
    return out


# ===========================================================================
# 8. Rigorous certificate for Theorem 1.2: Goldbach Proposition (1 + a)
# ===========================================================================
def certify_goldbach_p8_v3(C: CertifiedSieveTables, al: float, be: float, ga: float, K_hi: float,
                           n1: int = 30000, n2: int = 1200, n3p: int = 1200, n4: int = 60) -> dict:
    assert 1.0 / 18.0 < al < be < (1.0 - 3.0 * be) / 3.0 < ga < 1.0 / 3.0
    assert be + ga > 1.0 / 3.0 and ga > 0.25

    th_al = certify_th0('gb', al, n=40)
    th_be = certify_th0('gb', be, n=40)
    cl, ch = dn(2.0 * ENG_lo / al), up(2.0 * ENG_hi / al)
    out = {'th_al': th_al, 'th_be': th_be, 'K_hi': K_hi}

    # g1, g2: Lichtman Prop. 6.6 (alpha = 1, Goldbach uniform)
    out['g1'] = dn(cl * float(C.f_dn(dn(th_al / al))))
    out['g2'] = dn(dn(2.0 * ENG_lo / be) * float(C.f_dn(dn(th_be / be))))

    # g4, g5 (upper bound: includes Lichtman Prop. 6.6(b) 3-prime envelope on u <= 25/128!)
    mu1 = 25.0 / 128.0
    u_env_g = np.linspace(al, mu1, 81)
    th_env_g_coarse = certify_th_u_env('gb', u_env_g, al, n_al=20)
    for key, hi in (('g4', 1.0 / 3.0), ('g5', ga)):
        u = np.unique(np.concatenate([np.linspace(al, hi, n1 + 1), [x for x in (mu1, 57.0 / 224.0) if al < x < hi]]))
        _, mhi = med_log(u)
        u0, u1 = u[:-1], u[1:]
        th1 = th1_box_lo('gb', u0, u1)
        th_exp = th_lic_explicit_gb_lo(u0, u1)
        idx_c = np.clip(np.searchsorted(u_env_g, u1, side='right') - 1, 0, len(th_env_g_coarse) - 1)
        idx_c0 = np.clip(np.searchsorted(u_env_g, u0, side='right') - 1, 0, len(th_env_g_coarse) - 1)
        th_env = np.where(u1 <= mu1, np.minimum(th_env_g_coarse[idx_c0], th_env_g_coarse[idx_c]), 0.5)
        th = np.full_like(u0, 0.5)
        th = np.where(2.0 * u1 <= th1, np.maximum(th, th1), th)
        th = np.where(2.0 * u1 <= th_env, np.maximum(th, th_env), th)
        th = np.maximum(th, th_exp)
        s_lo = dn_arr((th - u1) / al)
        out[key] = ch * float(np.sum(C.F_up(s_lo) * mhi)) * (1.0 + FOLGA)

    # g6, g7 (lower bound, STRICTLY PRIME-ONLY q_2 + Lichtman Prop. 6.6(b) strictly in D^-(D)!)
    def int67(vlo, vhi, tri):
        u = np.linspace(al, be, n2 + 1)
        v = np.linspace(vlo, vhi, n2 + 1)
        mu, _ = med_log(u)
        mv, _ = med_log(v)
        U0, V0 = np.meshgrid(u[:-1], v[:-1], indexing='ij')
        U1, V1 = np.meshgrid(u[1:], v[1:], indexing='ij')
        dentro = (U1 <= V0) if tri else np.ones_like(U0, dtype=bool)
        th = np.full_like(U0, 0.5)
        tv = th_lic_explicit_gb_lo(V0, V1)
        th = np.where(2.0 * U1 + V1 <= tv - 1e-9, np.maximum(th, tv), th)
        tu = th_lic_explicit_gb_lo(U0, U1)
        th = np.where(U1 + 2.0 * V1 <= tu - 1e-9, np.maximum(th, tu), th)
        t1v = th1_box_lo('gb', V0, V1)
        th = np.where((V1 <= mu1) & (V1 + 3.0 * U1 <= t1v - 1e-9), np.maximum(th, t1v), th)
        if vlo < mu1:
            v_top = min(vhi, mu1)
            uc = np.linspace(al, be, 41)
            vc = np.linspace(vlo, v_top, 41)
            th_uv_c = certify_th_uv_env('gb', uc, vc, al, n_al=16)
            iu0 = np.clip(np.searchsorted(uc, u[:-1], side='right') - 1, 0, len(uc) - 2)
            iu1 = np.clip(np.searchsorted(uc, u[1:], side='right') - 1, 0, len(uc) - 2)
            iv0 = np.clip(np.searchsorted(vc, v[:-1], side='right') - 1, 0, len(vc) - 2)
            iv1 = np.clip(np.searchsorted(vc, v[1:], side='right') - 1, 0, len(vc) - 2)
            IU0, IV0 = np.meshgrid(iu0, iv0, indexing='ij')
            IU1, IV1 = np.meshgrid(iu1, iv1, indexing='ij')
            th_uv = np.minimum(np.minimum(th_uv_c[IU0, IV0], th_uv_c[IU0, IV1]),
                               np.minimum(th_uv_c[IU1, IV0], th_uv_c[IU1, IV1]))
            th = np.where((V1 <= mu1) & (U1 <= V0) & (V1 + 3.0 * U1 <= th_uv - 1e-9), np.maximum(th, th_uv), th)
        s_lo = dn_arr((th - U1 - V1) / al)
        return cl * float(np.sum(np.where(dentro, C.f_dn(s_lo), 0.0) * np.outer(mu, mv))) * (1.0 - FOLGA)

    out['g6'] = int67(al, be, True)
    out['g7'] = int67(be, ga, False)

    # g8, g9, g10 (upper bound: K_hi on <= 1/3 - 1e-4, Q_3=1 4/th on [1/3 - 1e-4, 0.495], 8 above 0.495)
    def K_box_hi(w0, w1):
        w0 = np.asarray(w0, dtype=float); w1 = np.asarray(w1, dtype=float)
        k_q3 = up_arr(4.0 / th_q3_gb_box_lo(w0, w1))
        return np.where(w1 <= 1.0 / 3.0 - 1e-4, np.minimum(K_hi, k_q3), k_q3)

    def int3p(u_a, u_b, vlo_fn, vhi_fn):
        u = np.linspace(u_a, u_b, n3p + 1)
        vmin = float(np.min(vlo_fn(u)))
        vmax = float(np.max(vhi_fn(u)))
        v = np.linspace(vmin, vmax, n3p + 1)
        _, mu = med_log(u)
        _, mv = med_log(v)
        U0, V0 = np.meshgrid(u[:-1], v[:-1], indexing='ij')
        U1, V1 = np.meshgrid(u[1:], v[1:], indexing='ij')
        toca = (V1 >= np.minimum(vlo_fn(U0), vlo_fn(U1))) & (V0 <= np.maximum(vhi_fn(U0), vhi_fn(U1)))
        w0 = 1.0 - U1 - V1
        w1 = 1.0 - U0 - V0
        K_min = np.minimum(np.minimum(K_box_hi(U0, U1), K_box_hi(V0, V1)), K_box_hi(w0, w1))
        integ = up_arr(K_min / dn_arr(np.maximum(w0, 1e-12)))
        return float(np.sum(np.where(toca & (w0 > 0), integ, 0.0) * np.outer(mu, mv))) * (1.0 + FOLGA)

    out['g8'] = int3p(ga, 1.0 / 3.0, lambda U: U, lambda U: (1.0 - U) / 2.0)
    out['g9'] = int3p(al, 1.0 / 3.0, lambda U: np.full_like(U, 1.0 / 3.0), lambda U: (1.0 - U) / 2.0)
    out['g10'] = int3p(be, ga, lambda U: np.full_like(U, ga), lambda U: (1.0 - U) / 2.0)

    # g11, g12 (upper bound, K_hi on t1 <= be < 1/3 - 0.15, exact 4D diagonal measures!)
    def g1112(caso):
        t = np.linspace(al, be, n4 + 1)
        _, lg = med_log(t)
        _, i2 = med_inv(t)
        p12, p23, p34 = pares_exatos_4d(t)
        t4v = t if caso == 11 else np.linspace(be, ga, n4 + 1)
        _, lg4 = med_log(t4v)
        I3, I4 = np.meshgrid(np.arange(n4), np.arange(n4), indexing='ij')
        A3, A4 = np.meshgrid(t[:-1], t4v[:-1], indexing='ij')
        B3, B4 = np.meshgrid(t[1:], t4v[1:], indexing='ij')
        W34 = np.outer(lg, lg4)
        if caso == 11:
            W34 = np.where(I3 == I4, p34[I3], W34)
        tot = 0.0
        for i1 in range(n4):
            a1, b1 = t[i1], t[i1 + 1]
            for i2_ in range(i1, n4):
                a2, b2 = t[i2_], t[i2_ + 1]
                W12 = p12[i1] if i1 == i2_ else lg[i1] * i2[i2_]
                toca = (a2 <= B3) & (I3 >= i2_)
                if caso == 11:
                    toca &= (A3 <= B4) & (I4 >= I3)
                arg = (1.0 - b1 - b2 - B3 - B4) / b2
                ws = C.w_sup_from(dn_arr(arg) - 1e-12)
                peso = W12 * W34
                alt = lg[i1] * p23[i2_] * lg4[I4]
                peso = np.where(I3 == i2_, np.minimum(peso, alt), peso)
                tot += K_hi * float(np.sum(np.where(toca, ws * peso, 0.0)))
        return tot * (1.0 + FOLGA)

    out['g11'] = g1112(11)
    out['g12'] = g1112(12)
    return out


def margin_twins(T: dict, a: float) -> tuple[float, float]:
    tau = 1.0 - 1.0 / a
    t3 = exact_semiprime_t3_up(tau, 2.0)
    val = (3.0 * T['t1'] + T['t2'] - 4.0 * t3 - T['t4'] - T['t5']
           + T['t6'] + T['t7'] - 2.0 * T['t8'] - T['t9'] - T['t10'] - T['s11'] - T['s12'])
    scale = (3.0 * T['t1'] + T['t2'] + 4.0 * t3 + T['t4'] + T['t5']
             + T['t6'] + T['t7'] + 2.0 * T['t8'] + T['t9'] + T['t10'] + T['s11'] + T['s12'])
    return val - 1e-9 * scale, t3


def margin_goldbach(G: dict, a: float) -> tuple[float, float]:
    tau = 1.0 - 1.0 / a
    g3 = exact_semiprime_t3_up(tau, 4.0)
    val = (3.0 * G['g1'] + G['g2'] - 4.0 * g3 - G['g4'] - G['g5']
           + G['g6'] + G['g7'] - 2.0 * G['g8'] - G['g9'] - G['g10'] - G['g11'] - G['g12'])
    scale = (3.0 * G['g1'] + G['g2'] + 4.0 * g3 + G['g4'] + G['g5']
             + G['g6'] + G['g7'] + 2.0 * G['g8'] + G['g9'] + G['g10'] + G['g11'] + G['g12'])
    return val - 1e-9 * scale, g3


def main() -> None:
    t0 = time.time()
    C = CertifiedSieveTables()
    W = CertifiedWu47(it=6)
    results = {}

    # 1. Fixed-shift Proposition (1 - a): Pure Pascadi (ZERO Wu!) and Pascadi + Wu at 4/7 only
    al_t, be_t, ga_t = 0.089, 0.143, 0.275
    print(f"\n=== THEOREM 1.1: FIXED-SHIFT PROPOSITION (1 - a) [cuts ({al_t}, {be_t}, {ga_t}), PRIME-ONLY q_2] ===")
    for label, use_wu in [("pure_pascadi_no_wu", False), ("pascadi_plus_wu47", True)]:
        T = certify_twins_p8_v3(C, W, al_t, be_t, ga_t, use_wu47=use_wu)
        print(f"\n  [{label}] th0(al) >= {T['th_al']:.6f}, th0(be) >= {T['th_be']:.6f}")
        for k in ('t1', 't2', 't4', 't5', 't6', 't7', 't8', 't9', 't10', 's11', 's12'):
            sgn = ">=" if k in ('t1', 't2', 't6', 't7') else "<="
            print(f"    {k:4s} {sgn} {T[k]:.6f}")
        rows = []
        for a in (1.750, 1.726, 1.716, 1.714, 1.713, 1.712, 1.711, 1.710, 1.709):
            m, t3 = margin_twins(T, a)
            tau = 1.0 - 1.0 / a
            status = "CERTIFIED PASS" if m > 0 else "fail"
            print(f"    a = {a:.3f} (tau={tau:.5f}, band-gap={3-tau:.5f}) | t3 <= {t3:.6f} | margin >= {m:+.6f} [{status}]")
            rows.append({'a': a, 'tau': tau, 'band_gap': 3.0 - tau, 't3_hi': t3, 'margin_lo': m, 'pass': bool(m > 0)})
        results[label] = {'cuts': [al_t, be_t, ga_t], 'terms': T, 'margins': rows}

    # 2. Goldbach Proposition (1 + a): Pure Lichtman + Q_3=1 in g3 + certified K_hi (ZERO Wu, PRIME-ONLY q_2!)
    print("\n=== THEOREM 1.2: GOLDBACH PROPOSITION (1 + a) [PRIME-ONLY q_2, ZERO Wu] ===")
    C_sw_gb = certify_goldbach_Csw(C)
    assert C_sw_gb < 3.4421
    K_hi = up(2.0 * 3.4421)  # 6.8842 (conservative)
    al_g, be_g, ga_g = 0.088, 0.140, 0.251
    G = certify_goldbach_p8_v3(C, al_g, be_g, ga_g, K_hi=K_hi)
    print(f"\n  [goldbach_pure_lichtman] cuts ({al_g}, {be_g}, {ga_g}), th0(al) >= {G['th_al']:.6f}, th0(be) >= {G['th_be']:.6f}, K_hi = {K_hi:.6f}")
    for k in ('g1', 'g2', 'g4', 'g5', 'g6', 'g7', 'g8', 'g9', 'g10', 'g11', 'g12'):
        sgn = ">=" if k in ('g1', 'g2', 'g6', 'g7') else "<="
        print(f"    {k:4s} {sgn} {G[k]:.6f}")
    rows_g = []
    for a in (1.900, 1.850, 1.813, 1.795, 1.790, 1.788, 1.786, 1.785, 1.784, 1.782):
        m, g3 = margin_goldbach(G, a)
        tau = 1.0 - 1.0 / a
        status = "CERTIFIED PASS" if m > 0 else "fail"
        print(f"    a = {a:.3f} (tau={tau:.5f}) | g3 <= {g3:.6f} | margin >= {m:+.6f} [{status}]")
        rows_g.append({'a': a, 'tau': tau, 'g3_hi': g3, 'margin_lo': m, 'pass': bool(m > 0)})
    results['goldbach_pure_lichtman'] = {'cuts': [al_g, be_g, ga_g], 'C_sw_gb_hi': C_sw_gb, 'terms': G, 'margins': rows_g}

    out_json = pathlib.Path(__file__).with_name("certificado_p8_v3.json")
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8", newline="\n")
    print(f"\nDone in {time.time()-t0:.1f}s. Saved UTF-8 JSON to {out_json.name}.")


if __name__ == "__main__":
    main()

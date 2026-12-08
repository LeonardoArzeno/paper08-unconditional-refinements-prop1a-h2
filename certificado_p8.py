# -*- coding: utf-8 -*-
"""CERTIFICADO RIGOROSO (motor de certificado_goldbach.py) da Proposicao (1 - a) do Paper 8 (gemeos):
4 pi_{1,a}(x) >= (3t1 + t2 - 4t3 - t4 - t5 + t6 + t7 - 2t8 - t9 - t10 - s11 - s12) C x / log^2 x
com os termos exatamente como em certifica_paper8_intervalos_fino.py (o que o P8 afirma):
  t1, t2:  (e^-g/x) f_Wu((4/7)/x)                         [Wu (2004) no nivel 4/7]
  t3:      2 int_tau^{1/2} du / (u(1-u) theta34(u))      [Li-Liu Lema 3.4]
  t4, t5:  (e^-g/al) int (1/u) min{ F(Q36(u)/al), F_Wu((4/7-u)/al) [u<=2/7], F((thLic(u)-u)/al) [thLic>4/7, thLic-u>al] } du
  t6, t7:  (e^-g/al) intint max{ f_Wu((4/7-u-v)/al), f((thLic(v)-u-v)/al) [2u+v<=thLic(v)], f((thLic(u)-u-v)/al) [u+2v<=thLic(u)],
                                  f((thLic(u+v)-u-v)/al) [so regime FULL] } du dv/(uv)
  t8, t9, t10: 2 intint du dv / (u v (1-u-v) max(theta34(u), theta34(v), theta34(1-u-v)))
  s11, s12: 2 int dt1/(t1 theta34(t1)) int dt2/t2^2 int dt3/t3 int dt4/t4 omega((1-t1-t2-t3-t4)/t2)
Wu: F_Wu = F - (2e^g/s) H(s), f_Wu = f + (2e^g/s) h(s) (Wu (3.2): A = sF/2e^g, a = sf/2e^g).
    H >= passo da Tabela 2 de Wu (H(2.1) >= 0.0287118; H(s_i) >= Psi2(s_i), Prop. 4; H decrescente, Cor. 1);
    h(s) >= int_{s-1}^{9} H(t)/t dt e H(s) >= int_{s-1}^{9} h(t)/t dt (Prop. 2, 2 <= s <= 10), iterado; h decrescente em [2, 10].
Hipoteses matematicas NAO certificadas aqui: o lema de Lichtman com primo externo (t4..t7) e o uso de Wu a 4/7 nesses termos (P6).
"""
import json
import math
import time

import numpy as np
import mpmath as mp

from certificado_goldbach import (Crivo, dn, up, dn_arr, up_arr, med_log, med_inv, ivf, iv, EG_lo, EG_hi, ENG_lo, ENG_hi, FOLGA)

AL, BE, GA = 0.089, 0.143, 0.275
TH = 7.0 / 32.0


# ---------------- Lema 3.4 de Li-Liu: theta(nu), continua, linear por partes ----------------
BP34 = np.array([1 / 15, 1 / 10, 3 / 14, 1 / 4, 2 / 7, 2 / 5, 1 / 2])


def th34(nu):
    nu = np.asarray(nu, dtype=float)
    return np.select([nu <= 0, nu <= 1 / 15, nu <= 1 / 10, nu <= 3 / 14, nu <= 1 / 4, nu <= 2 / 7, nu <= 2 / 5, nu <= 1 / 2],
                     [0.5, (6 - 5 * nu) / 10, (1 + 2 * nu) / 2, (5 - 2 * nu) / 8, (3 + 2 * nu) / 6, (2 - nu) / 3, (2 + nu) / 4, 1 - nu], 0.5)


def th34_lo(a, b):
    """minimo de theta34 em [a, b] (pontas e quebras internas), menos folga."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.minimum(th34(a), th34(b))
    for bp in BP34:
        m = np.where((a < bp) & (bp < b), np.minimum(m, th34(bp)), m)
    return m - 1e-12


# ---------------- Lichtman com a = -2 (alpha = 0), lema do P8 ----------------
def thLic_lo(w0, w1):
    th1 = np.minimum(np.minimum(0.5 * (1 + w0), 1 - 1.5 * w1), (32 - 34 * w1) / 39)
    cap = np.minimum(5.0 / 3 - 4 * w1, 73.0 / 48 - 57.0 / 16 * w1)
    caso1 = th1 - w1 >= 1.0 / 3 + 1e-12
    return np.where(caso1, th1, np.where(w1 < 1.0 / 3, np.minimum(th1, cap), 0.0)) - 1e-12


# ---------------- Lema 3.6: expoente Q1(u), cota inferior em [u0, u1] ----------------
def Q36_lo(u0, u1):
    c1 = np.where(u1 <= 2 / 7, 4 / 7 - u1, -1.0)          # (C.1) valido em toda a celula
    c2 = np.where(u0 >= 2 / 7, np.maximum(2 - 6 * u1, 0.0), -1.0)   # (C.2)
    c3 = np.where(u1 <= 1 / 3, 11 / 20 - u1, -1.0)        # (C.3)
    return np.maximum(np.maximum(c1, c2), c3) - 1e-12


# ---------------- Wu: H, h rigorosos ----------------
TAB_WU = [(2.1, 0.0287118), (2.2, 0.020399717), (2.3, 0.019005124), (2.4, 0.016618139), (2.5, 0.013597508),
          (2.6, 0.010644985), (2.7, 0.007155027), (2.8, 0.003741586), (2.9, 0.001087780)]


class Wu:
    def __init__(self, it=6, H_desde=2.0):
        self.hs = 2.0 ** -10
        s = 1.0 + self.hs * np.arange(int(9.0 / self.hs) + 1)     # nos em [1, 10], exatos
        self.s = s
        H = np.zeros(len(s))
        for k, x in enumerate(s):
            for shi, val in TAB_WU:
                if x <= shi + 1e-12:
                    H[k] = dn(val)
                    break
        Hbase = H.copy()
        mlo, _ = med_log(s)                                       # log(s_{j+1}/s_j) cota inferior
        sh = int(1.0 / self.hs)
        j9 = int(round((9.0 - 1.0) / self.hs))
        h = np.zeros(len(s))
        for _ in range(it):
            # h(s_k) >= sum_{j: s_j >= s_k - 1, s_{j+1} <= 9} H(s_{j+1}) log(s_{j+1}/s_j)   (H decrescente)
            parc = H[1:] * mlo
            parc[j9:] = 0.0
            cauda = np.concatenate([np.cumsum(parc[::-1])[::-1], [0.0]])
            h_new = np.zeros(len(s))
            k = np.arange(len(s))
            ok = (s >= 2.0)
            h_new[ok] = cauda[k[ok] - sh] * (1 - 1e-12)
            h = np.maximum(h, h_new)
            # H(s_k) >= sum h(s_{j+1}) log(...) para s_k >= 2 (h decrescente em [2, 10]; h = 0 abaixo de 2 por seguranca)
            hh = h[1:].copy()
            hh[s[1:] < 2.0 + self.hs] = 0.0
            parc = hh * mlo
            parc[j9:] = 0.0
            cauda = np.concatenate([np.cumsum(parc[::-1])[::-1], [0.0]])
            H_new = Hbase.copy()
            okH = (s >= H_desde)                                   # Prop. 2 vale para s >= 2; H_desde = 3 reproduz o P6
            H_new[okH] = np.maximum(Hbase[okH], cauda[k[okH] - sh] * (1 - 1e-12))
            H = np.maximum(H, H_new)
        self.H, self.h = H, h

    def _ceil(self, x):
        k = np.ceil((np.asarray(x, dtype=float) - 1.0) / self.hs + 1e-9).astype(np.int64)
        return k

    def H_lo(self, x):
        """H(x) >= H_lo no no a direita (H decrescente em [1, 10]); 0 fora."""
        x = np.asarray(x, dtype=float)
        k = self._ceil(x)
        dentro = (x >= 1.0) & (k <= len(self.s) - 1)
        return np.where(dentro, self.H[np.clip(k, 0, len(self.s) - 1)], 0.0)

    def h_lo(self, x):
        """h(x) >= h_lo no no a direita (h decrescente em [2, 10]); 0 fora."""
        x = np.asarray(x, dtype=float)
        k = self._ceil(x)
        dentro = (x >= 2.0) & (k <= len(self.s) - 1)
        return np.where(dentro, self.h[np.clip(k, 0, len(self.s) - 1)], 0.0)


def F_wu_up(C, W, s0, s1):
    """F_Wu(s) <= F(s0) - (2e^g/s1) H(s1) para s em [s0, s1]."""
    return C.F_up(s0) - dn_arr((2.0 * EG_lo) / s1) * W.H_lo(s1) * (1 - 1e-12)


def f_wu_dn(C, W, s0, s1):
    """f_Wu(s) >= f(s0) + (2e^g/s1) h(s1) para s em [s0, s1] (s0 >= 2)."""
    return C.f_dn(s0) + np.where(s0 >= 2.0, dn_arr((2.0 * EG_lo) / s1) * W.h_lo(s1) * (1 - 1e-12), 0.0)


# ---------------- os doze termos ----------------
def termos_p8(C, W, regime='FULL', n1=40000, n2=2500, n4=100, nT=2500):
    out = {}
    cl, ch = dn(ENG_lo / AL), up(ENG_hi / AL)
    s1 = (4.0 / 7.0) / AL
    out['t1'] = dn(cl * float(f_wu_dn(C, W, np.array([dn(s1)]), np.array([up(s1)]))[0]))
    s2 = (4.0 / 7.0) / BE
    out['t2'] = dn(dn(ENG_lo / BE) * float(f_wu_dn(C, W, np.array([dn(s2)]), np.array([up(s2)]))[0]))

    # t4, t5 (superior)
    for k, hi in (('t4', 1.0 / 3.0), ('t5', GA)):
        u = np.unique(np.concatenate([np.linspace(AL, hi, n1 + 1), [x for x in (2 / 7, 29 / 100) if AL < x < hi]]))
        mlo, mhi = med_log(u)
        u0, u1 = u[:-1], u[1:]
        q = Q36_lo(u0, u1)
        best = C.F_up(np.maximum(dn_arr(q / AL), 1e-9))
        sw0 = dn_arr((4 / 7 - u1) / AL)
        sw1 = up_arr((4 / 7 - u0) / AL)
        best = np.where(u1 <= 2 / 7, np.minimum(best, F_wu_up(C, W, sw0, sw1)), best)
        th = thLic_lo(u0, u1)
        okl = (th > 4 / 7) & (th - u1 > AL)
        best = np.where(okl, np.minimum(best, C.F_up(np.maximum(dn_arr((th - u1) / AL), 0.5))), best)
        out[k] = ch * float(np.sum(best * mhi)) * (1 + FOLGA)

    # t6, t7 (inferior)
    def int67(vlo, vhi, tri):
        u = np.linspace(AL, BE, n2 + 1)
        v = np.linspace(vlo, vhi, n2 + 1)
        mu, _ = med_log(u)
        mv, _ = med_log(v)
        U0, V0 = np.meshgrid(u[:-1], v[:-1], indexing='ij')
        U1, V1 = np.meshgrid(u[1:], v[1:], indexing='ij')
        dentro = (U1 <= V0) if tri else np.ones_like(U0, dtype=bool)
        best = f_wu_dn(C, W, dn_arr((4 / 7 - U1 - V1) / AL), up_arr((4 / 7 - U0 - V0) / AL))
        tv = thLic_lo(V0, V1)
        best = np.where(2 * U1 + V1 <= tv - 1e-9, np.maximum(best, C.f_dn(dn_arr((tv - U1 - V1) / AL))), best)
        tu = thLic_lo(U0, U1)
        best = np.where(U1 + 2 * V1 <= tu - 1e-9, np.maximum(best, C.f_dn(dn_arr((tu - U1 - V1) / AL))), best)
        if regime == 'FULL':
            t12 = thLic_lo(U0 + V0, U1 + V1)
            best = np.maximum(best, C.f_dn(dn_arr((t12 - U1 - V1) / AL)))
        return cl * float(np.sum(np.where(dentro, best, 0.0) * np.outer(mu, mv))) * (1 - FOLGA)

    out['t6'] = int67(AL, BE, True)
    out['t7'] = int67(BE, GA, False)

    # t8, t9, t10 (superior): 2 intint du dv / (u v (1-u-v) theta)
    def int3p(u_a, u_b, vlo, vhi):
        u = np.linspace(u_a, u_b, nT + 1)
        vmin, vmax = float(np.min(vlo(u))), float(np.max(vhi(u)))
        v = np.linspace(vmin, vmax, nT + 1)
        _, mu = med_log(u)
        _, mv = med_log(v)
        U0, V0 = np.meshgrid(u[:-1], v[:-1], indexing='ij')
        U1, V1 = np.meshgrid(u[1:], v[1:], indexing='ij')
        toca = (V1 >= vlo(U0)) & (V0 <= vhi(U0))       # vlo crescente ou constante; vhi decrescente: toca se ha (u, v) na celula
        toca &= (V1 >= np.minimum(vlo(U0), vlo(U1))) & (V0 <= np.maximum(vhi(U0), vhi(U1)))
        w0, w1 = 1 - U1 - V1, 1 - U0 - V0
        th = np.maximum(np.maximum(th34_lo(U0, U1), th34_lo(V0, V1)), th34_lo(w0, w1))
        integ = up_arr(2.0 / (up_arr(np.maximum(w0, 1e-12)) * th))
        return float(np.sum(np.where(toca & (w0 > 0), integ, 0.0) * np.outer(mu, mv))) * (1 + FOLGA)

    out['t8'] = int3p(GA, 1 / 3, lambda U: U, lambda U: (1 - U) / 2)
    out['t9'] = int3p(AL, 1 / 3, lambda U: np.full_like(U, 1 / 3), lambda U: (1 - U) / 2)
    out['t10'] = int3p(BE, GA, lambda U: np.full_like(U, GA), lambda U: (1 - U) / 2)

    # s11, s12 (superior)
    def pares_exatos(t):
        """medidas exatas (cota superior, mpmath.iv) das celulas diagonais [a, b]:
        p12 = intint_{a<=t1<=t2<=b} dt1 dt2/(t1 t2^2) = 1/a - (1 + log(b/a))/b
        p23 = intint_{a<=t2<=t3<=b} dt2 dt3/(t2^2 t3) = log(b/a)/a - (1/a - 1/b)
        p34 = intint_{a<=t3<=t4<=b} dt3 dt4/(t3 t4)  = log(b/a)^2 / 2"""
        p12, p23, p34 = [], [], []
        for a, b in zip(t[:-1], t[1:]):
            A, B = iv.mpf(float(a)), iv.mpf(float(b))
            L = iv.log(B / A)
            p12.append(up(float((1 / A - (1 + L) / B).b)))
            p23.append(up(float((L / A - (1 / A - 1 / B)).b)))
            p34.append(up(float((L * L / 2).b)))
        return np.array(p12), np.array(p23), np.array(p34)

    def s1112(caso):
        t = np.linspace(AL, BE, n4 + 1)
        _, lg = med_log(t)
        _, i2 = med_inv(t)
        p12, p23, p34 = pares_exatos(t)
        t4v = t if caso == 11 else np.linspace(BE, GA, n4 + 1)
        _, lg4 = med_log(t4v)
        I3, I4 = np.meshgrid(np.arange(n4), np.arange(n4), indexing='ij')
        A3, A4 = np.meshgrid(t[:-1], t4v[:-1], indexing='ij')
        B3, B4 = np.meshgrid(t[1:], t4v[1:], indexing='ij')
        W34 = np.outer(lg, lg4)
        if caso == 11:
            W34 = np.where(I3 == I4, p34[I3], W34)            # t3 <= t4 na mesma celula
        tot = 0.0
        for i1 in range(n4):
            a1, b1 = t[i1], t[i1 + 1]
            c1 = up(2.0 / float(th34_lo(a1, b1)))
            for i2_ in range(i1, n4):
                a2, b2 = t[i2_], t[i2_ + 1]
                W12 = p12[i1] if i1 == i2_ else lg[i1] * i2[i2_]
                toca = (a2 <= B3) & (I3 >= i2_)
                if caso == 11:
                    toca &= (A3 <= B4) & (I4 >= I3)
                arg = (1.0 - b1 - b2 - B3 - B4) / b2
                ws = C.w_sup(dn_arr(arg) - 1e-12)
                peso = W12 * W34
                # alternativa com o empate t2 <= t3 (i2 == i3) exato: lg[i1] * p23 * lg4 (superconjunto do dominio)
                alt = lg[i1] * p23[i2_] * (lg4[I4] if caso == 12 else np.where(I3 == I4, lg[I3] * 0 + lg4[I4], lg4[I4]))
                peso = np.where(I3 == i2_, np.minimum(peso, alt), peso)
                tot += c1 * float(np.sum(np.where(toca, ws * peso, 0.0)))
        return tot * (1 + FOLGA)

    out['s11'] = s1112(11)
    out['s12'] = s1112(12)
    return out


def t3_up(tau, n=20000):
    u = np.linspace(tau, 0.5, n + 1)
    # medida de du/(u(1-u)) = log(u_{j+1}/u_j) + log((1-u_j)/(1-u_{j+1})), cotas por mpmath nos nos
    lo_u, hi_u = med_log(u)
    lo_1, hi_1 = med_log(1 - u[::-1])
    hi_1 = hi_1[::-1]                     # log((1-u_j)/(1-u_{j+1}))
    meas = up_arr(hi_u + hi_1)            # = log(u_{j+1}/u_j) + log((1-u_j)/(1-u_{j+1}))
    th = th34_lo(u[:-1], u[1:])
    return up(2.0 * float(np.sum(meas / th)) * (1 + FOLGA))


def margem(T, t3):
    return (3 * T['t1'] + T['t2'] - 4 * t3 - T['t4'] - T['t5'] + T['t6'] + T['t7'] - 2 * T['t8'] - T['t9'] - T['t10'] - T['s11'] - T['s12']
            - 1e-9 * (3 * T['t1'] + T['t2'] + 4 * t3 + T['t4'] + T['t5'] + T['t6'] + T['t7'] + 2 * T['t8'] + T['t9'] + T['t10'] + T['s11'] + T['s12']))


if __name__ == '__main__':
    t0 = time.time()
    C = Crivo()
    W = Wu()
    print('Wu: H(2.1) >= %.7f  H(2.5) >= %.7f  H(3.5) >= %.3e  h(2.5) >= %.6f  h(4.0) >= %.3e  h(6.42) >= %.3e' %
          (W.H_lo(2.1), W.H_lo(2.5), W.H_lo(3.5), W.h_lo(2.5), W.h_lo(4.0), W.h_lo(6.42)), flush=True)
    ref = dict(t1=6.308351, t2=3.844123, t4=8.721407, t5=7.176974, t6=0.697262, t7=1.586564, t8=0.238591, t9=1.888047, t10=1.782925,
               s11=0.037129, s12=0.195462)
    registro = {}
    AS = (1.75, 1.738, 1.73, 1.728, 1.727, 1.726, 1.725, 1.724, 1.723)
    T3 = {a: t3_up(1 - 1 / a) for a in AS}
    print('t3 (Lema 3.4) cotas superiores: ' + ', '.join('%.3f: %.6f' % (a, v) for a, v in T3.items()), flush=True)
    for regime in ('FULL', 'PRIMO'):
        T = termos_p8(C, W, regime)
        print('== regime %s (%.0f s)' % (regime, time.time() - t0), flush=True)
        for k, v in T.items():
            lado = '>=' if k in ('t1', 't2', 't6', 't7') else '<='
            print('   %-4s %s %.6f   (quadratura P8 FULL: %.6f)' % (k, lado, v, ref[k]), flush=True)
        res = []
        for a in AS:
            t3 = T3[a]
            M = margem(T, t3)
            res.append(dict(a=a, t3_sup=t3, margem_inf=M, certificado=bool(M > 0)))
            print('   a = %.3f  t3 <= %.6f  margem >= %+.6f  %s' % (a, t3, M, 'CERTIFICADO' if M > 0 else 'nao fecha'), flush=True)
        registro[regime] = dict(termos=T, margens=res)
    registro['parametros'] = dict(alpha=AL, beta=BE, gamma=GA)
    with open('certificado_p8.json', 'w', encoding='utf-8') as f:
        json.dump(registro, f, indent=1)
    print('tempo total %.0f s' % (time.time() - t0))

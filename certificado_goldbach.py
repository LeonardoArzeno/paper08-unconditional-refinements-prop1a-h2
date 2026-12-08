# -*- coding: utf-8 -*-
"""CERTIFICADO RIGOROSO (aritmetica de intervalos / arredondamento dirigido) da Proposicao (1 + a) de Goldbach
na desigualdade de Li-Liu (arXiv 2606.05224, Prop. 4.3), com
  * nivel de Lichtman (Prop. 5.2, a^theta = N^theta) nos termos g4..g7 (primo explicito no modulo);
  * constante G(c) de Lichtman (eq. 7.5, alpha = 1) nos termos trocados g8..g12 (versao V1) e tambem em g3 (versao V2).

Rigor:
  - e^gamma em mpmath.iv; tabelas de F, f (crivo linear) e omega (Buchstab) por integracao monotonica da EDA com
    arredondamento dirigido em cada operacao (math.nextafter): F decrescente, f crescente, omega Lipschitz (|w'| <= 1/t <= 1).
  - cada integral = soma sobre celulas de (medida exata da celula, por mpmath nos nos) x (cota do integrando na celula,
    por monotonicidade e cota inferior intervalar do nivel). Termos com sinal + : cota inferior (so celulas inteiras no dominio);
    termos com sinal - : cota superior (toda celula que toca o dominio).
  - somas em float64 de parcelas >= 0 com folga relativa 1e-8 (>> (n-1) u).
  - G(c) = 1/c + E_A + E_B + E_C + E_D (identidade exata: as partes "F = f = 1" de (7.5) somam 1/c), cada E >= 0 cotado por cima.
O que NAO e certificado aqui (hipoteses matematicas, ver RESULTADO_GOLDBACH_LICHTMAN_2026-12-03.md):
  o encaixe do nivel de Lichtman com primo externo (g4..g7), o uso de G(c) nos termos trocados (g8..g12) e, na V2, em g3.
"""
import math
import sys
import time

import numpy as np
import mpmath as mp

mp.mp.dps = 40
iv = mp.iv
iv.dps = 40

NX = math.nextafter
INF = math.inf


def dn(x):
    return NX(x, -INF)


def up(x):
    return NX(x, INF)


def ivf(x):
    """(lo, hi) floats que cercam o intervalo mpmath x."""
    return dn(float(x.a)), up(float(x.b))


EG_lo, EG_hi = ivf(iv.exp(iv.euler))
ENG_lo, ENG_hi = ivf(iv.exp(-iv.euler))
TH = 7.0 / 32.0                          # exato em binario
FOLGA = 1e-8


# ============================== 1. tabelas rigorosas ==============================
def tabelas_crivo(h_exp=17, s_max=32.0):
    h = 2.0 ** (-h_exp)
    n = int(s_max / h)
    sh = int(1.0 / h)
    Flo = [0.0] * (n + 1)
    Fhi = [0.0] * (n + 1)
    flo = [0.0] * (n + 1)
    fhi = [0.0] * (n + 1)
    Flo[0] = Fhi[0] = INF
    for k in range(1, n + 1):
        s = k * h                               # exato (h potencia de 2)
        if s <= 3.0:
            Flo[k] = dn((2.0 * EG_lo) / s)       # 2*EG exato; divisao arredondada a mais/menos proximo -> dn/up
            Fhi[k] = up((2.0 * EG_hi) / s)
        if s > 2.0:
            # s f(s) = (s-h) f(s-h) + int_{s-h}^{s} F(t-1) dt,  F decrescente
            a_lo = dn((s - h) * flo[k - 1]) if flo[k - 1] > 0 else 0.0
            a_hi = up((s - h) * fhi[k - 1])
            i_lo = dn(h * Flo[k - sh])           # F(t-1) >= F(s-1)
            i_hi = up(h * Fhi[k - 1 - sh])       # F(t-1) <= F(s-1-h)
            flo[k] = dn(dn(a_lo + i_lo) / s)
            fhi[k] = up(up(a_hi + i_hi) / s)
        if s > 3.0:
            # s F(s) = (s-h) F(s-h) + int f(t-1) dt,  f crescente
            a_lo = dn((s - h) * Flo[k - 1])
            a_hi = up((s - h) * Fhi[k - 1])
            i_lo = dn(h * flo[k - 1 - sh])
            i_hi = up(h * fhi[k - sh])
            Flo[k] = dn(dn(a_lo + i_lo) / s)
            Fhi[k] = up(up(a_hi + i_hi) / s)
    return h, np.array(Flo), np.array(Fhi), np.array(flo), np.array(fhi)


def tabela_omega(h_exp=14, u_max=12.0):
    h = 2.0 ** (-h_exp)
    n = int(u_max / h)
    sh = int(1.0 / h)
    wlo = [0.0] * (n + 1)
    whi = [0.0] * (n + 1)
    for k in range(sh, n + 1):
        u = k * h
        if u <= 2.0:
            wlo[k] = dn(1.0 / u)
            whi[k] = up(1.0 / u)
            continue
        # u w(u) = (u-h) w(u-h) + int_{u-h}^{u} w(t-1) dt ; |w'| <= 1 em [1, oo)
        j0, j1 = k - 1 - sh, k - sh
        sup = up(max(whi[j0], whi[j1]) + 0.5 * h)
        inf_ = dn(min(wlo[j0], wlo[j1]) - 0.5 * h)
        wlo[k] = dn(dn(dn((u - h) * wlo[k - 1]) + dn(h * inf_)) / u)
        whi[k] = up(up(up((u - h) * whi[k - 1]) + up(h * sup)) / u)
    return h, np.array(wlo), np.array(whi)


class Crivo:
    def __init__(self):
        t0 = time.time()
        self.h, self.Flo, self.Fhi, self.flo, self.fhi = tabelas_crivo()
        self.hw, self.wlo, self.whi = tabela_omega()
        # sup de omega em [a, oo): maximo de sufixo de whi (+ h, Lipschitz 1)
        self.wsuf = np.maximum.accumulate(self.whi[::-1])[::-1] + self.hw
        print('tabelas: F, f com h = 2^-17 ate s = 32; omega com h = 2^-14 ate 12  (%.0f s)' % (time.time() - t0), flush=True)
        k = int(round(10.0 / self.h))
        print('  largura em s = 10: F %.2e  f %.2e ;  F_hi(10)-1 = %.2e, 1-f_lo(10) = %.2e' %
              (self.Fhi[k] - self.Flo[k], self.fhi[k] - self.flo[k], self.Fhi[k] - 1, 1 - self.flo[k]), flush=True)

    def _idx(self, s, h, n):
        k = np.floor(np.asarray(s, dtype=float) / h - 1e-6).astype(np.int64)
        return np.clip(k, 0, n)

    def F_up(self, s_min):
        """cota superior de F(s) para todo s >= s_min (F decrescente; F(s) <= F(s_k), s_k <= s_min)."""
        s_min = np.asarray(s_min, dtype=float)
        if np.any(s_min <= 0):
            raise ValueError('F com s <= 0')
        k = self._idx(s_min, self.h, len(self.Fhi) - 1)
        k = np.maximum(k, 1)
        # se s_min < h, F(s) <= 2 e^g / s_min
        return np.where(s_min < self.h, (2.0 * EG_hi) / s_min * (1 + 1e-15), self.Fhi[k])

    def f_dn(self, s_min):
        """cota inferior de f(s) para todo s >= s_min (f crescente)."""
        s_min = np.asarray(s_min, dtype=float)
        k = self._idx(s_min, self.h, len(self.flo) - 1)
        return np.where(s_min <= 2.0, 0.0, self.flo[np.maximum(k, 0)])

    def w_sup(self, a_min):
        """cota superior de omega(u) para todo u >= a_min (a_min >= 1)."""
        k = self._idx(np.maximum(a_min, 1.0) - self.hw, self.hw, len(self.wsuf) - 1)
        return self.wsuf[k]


# ============================== 2. niveis (cotas inferiores em celulas) ==============================
def th6_lo(t_lo, t_hi, alpha):
    """Lichtman (6.2): min((1+t)/2, (1-(3/2-2th)t)/(1+th), 1-(alpha th+3t)/2): cota inferior em [t_lo, t_hi]."""
    a = 0.5 * (1.0 + t_lo)
    b = (1.0 - (1.5 - 2.0 * TH) * t_hi) / (1.0 + TH)
    c = 1.0 - (alpha * TH + 3.0 * t_hi) / 2.0
    return np.minimum(np.minimum(a, b), c) - 1e-12


def th6_hi(t_lo, t_hi, alpha):
    a = 0.5 * (1.0 + t_hi)
    b = (1.0 - (1.5 - 2.0 * TH) * t_lo) / (1.0 + TH)
    c = 1.0 - (alpha * TH + 3.0 * t_lo) / 2.0
    return np.minimum(np.minimum(a, b), c) + 1e-12


def psi_lo(x_lo, y_hi):
    return np.where(x_lo >= y_hi, x_lo, 0.0)


def w_lo(t, u, v, alpha):
    """w(t,u,v) = psi(min{((5-4th)-(3-4th)v)/(8-6th), (5-alpha th-3v)/8, 1-2u}, (1+t)/2): cota inferior; t,u,v = (lo,hi)."""
    m = np.minimum(np.minimum(((5 - 4 * TH) - (3 - 4 * TH) * v[1]) / (8 - 6 * TH), (5 - alpha * TH - 3 * v[1]) / 8.0), 1 - 2 * u[1]) - 1e-12
    return psi_lo(m, 0.5 * (1 + t[1]) + 1e-12)


def soma_iv(a, b):
    return (a[0] + b[0], a[1] + b[1])


def th73_lo(t, u, v, alpha):
    """Lichtman (7.3) com tres primos explicitos (t >= u >= v): cota inferior em caixas."""
    tu = soma_iv(t, u)
    tuv = soma_iv(tu, v)
    tv = soma_iv(t, v)
    uv = soma_iv(u, v)
    c = [th6_lo(*t, alpha), th6_lo(*u, alpha), th6_lo(*tu, alpha), th6_lo(*tuv, alpha), w_lo(t, u, v, alpha), w_lo(t, v, u, alpha),
         psi_lo(th6_lo(*tv, alpha), t[1] + 2 * u[1] + v[1] + 1e-12), psi_lo(th6_lo(*uv, alpha), 2 * t[1] + u[1] + v[1] + 1e-12)]
    out = c[0]
    for x in c[1:]:
        out = np.maximum(out, x)
    return out


def thC_lo(t, u, eps, alpha):
    """nivel conservador para p q d, d | P(x^eps): so termos validos para qualquer 3o primo v <= eps (ou nenhum)."""
    tu = soma_iv(t, u)
    e = (0.0, eps)
    c = [th6_lo(*t, alpha), th6_lo(*u, alpha), th6_lo(*tu, alpha), w_lo(t, u, e, alpha), w_lo(t, e, u, alpha)]
    out = c[0]
    for x in c[1:]:
        out = np.maximum(out, x)
    return out


def thL_lo(w_lo_, w_hi_):
    """nivel de Lichtman para q = q2 * d (q2 ~ N^w explicito), residuo a = N (alpha = 1), cota inferior em [w_lo, w_hi]."""
    th1 = np.minimum(np.minimum(0.5 * (1 + w_lo_), 1 - TH / 2 - 1.5 * w_hi_), (2 - (3 - 4 * TH) * w_hi_) / (2 + 2 * TH))
    cap = np.minimum(5.0 / 3 - TH - 4 * w_hi_, 5.0 / 3 - 2 * TH / 3 - (4 - 2 * TH) * w_hi_)
    certo_caso1 = (th1 - w_hi_ >= 1.0 / 3 + 1e-12)
    out = np.where(certo_caso1, th1, np.where(w_hi_ < 1.0 / 3, np.minimum(th1, cap), 0.0))
    return out - 1e-12


# ============================== 3. medidas exatas nos nos ==============================
def nos_log(x):
    """log(x_j) cercado por mpmath.iv para cada no (lo, hi)."""
    lo = np.empty(len(x))
    hi = np.empty(len(x))
    for j, xx in enumerate(x):
        L = iv.log(iv.mpf(float(xx)))
        lo[j], hi[j] = ivf(L)
    return lo, hi


def med_log(x):
    """cotas de log(x_{j+1}/x_j) (>= 0)."""
    lo, hi = nos_log(x)
    return np.maximum(dn_arr(lo[1:] - hi[:-1]), 0.0), up_arr(hi[1:] - lo[:-1])


def dn_arr(a):
    return np.nextafter(a, -np.inf)


def up_arr(a):
    return np.nextafter(a, np.inf)


def med_inv(x):
    """cotas de 1/x_j - 1/x_{j+1}."""
    r_lo = dn_arr(1.0 / x)
    r_hi = up_arr(1.0 / x)
    return np.maximum(dn_arr(r_lo[:-1] - r_hi[1:]), 0.0), up_arr(r_hi[:-1] - r_lo[1:])


# ============================== 4. G(c) rigoroso ==============================
def G_rigoroso(C, c, eps=0.03, alpha=1, nB=4000, nC=600, nD=120):
    Lc_lo, Lc_hi = ivf(iv.log(iv.mpf(c) / iv.mpf(eps)))
    inv_c = up(1.0 / c)
    # E_A = (F(th_e/eps) - 1)/eps, th_e = 1/2 (conservador)
    EA = up((float(C.F_up(dn(0.5 / eps))) - 1.0) / eps)
    # E_B = (1/eps) int_eps^c (1 - f((th(t) - t)/eps)) dt/t
    t = np.linspace(eps, c, nB + 1)
    mlo, mhi = med_log(t)
    th = th6_lo(t[:-1], t[1:], alpha)
    sB = dn_arr((th - t[1:]) / eps)
    EB = float(np.sum((1.0 - C.f_dn(sB)) * mhi)) / eps * (1 + FOLGA)
    # E_C = (1/eps) intint_{eps<u<t<c} (F((thC(t,u) - t - u)/eps) - 1) dt du/(tu)
    t = np.linspace(eps, c, nC + 1)
    m_lo, m_hi = med_log(t)
    T0, U0 = np.meshgrid(t[:-1], t[:-1], indexing='ij')
    T1, U1 = np.meshgrid(t[1:], t[1:], indexing='ij')
    toca = U0 <= T1                                    # caixa toca u <= t
    thc = thC_lo((T0, T1), (U0, U1), eps, alpha)
    sC = dn_arr((thc - T1 - U1) / eps)
    integ = np.where(toca, C.F_up(np.maximum(sC, 1e-9)) - 1.0, 0.0)
    EC = float(np.sum(integ * np.outer(m_hi, m_hi))) / eps * (1 + FOLGA)
    # E_D = intintint_{eps<v<u<t<c} (1 - f((th73 - t - u - v)/v)) dt du dv/(t u v^2)
    t = np.linspace(eps, c, nD + 1)
    lg_lo, lg_hi = med_log(t)
    iv_lo, iv_hi = med_inv(t)
    ED = 0.0
    for i in range(nD):
        ti = (t[i], t[i + 1])
        U0, V0 = np.meshgrid(t[:-1], t[:-1], indexing='ij')
        U1, V1 = np.meshgrid(t[1:], t[1:], indexing='ij')
        toca = (U0 <= ti[1]) & (V0 <= U1)
        thd = th73_lo(ti, (U0, U1), (V0, V1), alpha)
        num = thd - ti[1] - U1
        sD = np.where(num > 0, dn_arr(num / V1) - 1.0, -1.0)
        integ = np.where(toca, 1.0 - C.f_dn(sD), 0.0)
        ED += lg_hi[i] * float(np.sum(integ * np.outer(lg_hi, iv_hi)))
    ED *= (1 + FOLGA)
    G = up(inv_c + EA + EB + EC + ED)
    return G * (1 + FOLGA), dict(inv_c=inv_c, EA=EA, EB=EB, EC=EC, ED=ED)


def _log_up(a, b):
    """cota superior rigorosa de log(b/a), 0 < a <= b: log(b/a) <= (b - a)/sqrt(a b) (media logaritmica >= geometrica)."""
    return (b - a) / np.sqrt(a * b) * (1 + 1e-14)


def ED_adaptativo(C, c, eps, alpha=1, n0=32, alvo=2e-3, max_caixas=6_000_000, max_iter=14, verbose=True):
    """E_D = intintint_{eps<v<u<t<c} (1 - f((th73 - t - u - v)/v)) dt du dv/(t u v^2) por subdivisao adaptativa.
    Cota superior rigorosa = soma das cotas das caixas-folha (toda caixa que toca o dominio entra inteira).
    O criterio de divisao (estimativa da diferenca superior - inferior) so escolhe ONDE dividir; nao entra na cota."""
    g = np.linspace(eps, c, n0 + 1)
    T0, U0, V0 = np.meshgrid(g[:-1], g[:-1], g[:-1], indexing='ij')
    T1, U1, V1 = np.meshgrid(g[1:], g[1:], g[1:], indexing='ij')
    B = [x.ravel() for x in (T0, T1, U0, U1, V0, V1)]
    m = (B[2] <= B[1]) & (B[4] <= B[3])
    B = [x[m] for x in B]
    fechadas = 0.0
    for it in range(max_iter):
        t0, t1, u0, u1, v0, v1 = B
        thd = th73_lo((t0, t1), (u0, u1), (v0, v1), alpha)
        num = thd - t1 - u1
        s_min = np.where(num > 0, dn_arr(num / v1) - 1.0, -1.0)
        sup = 1.0 - C.f_dn(s_min)
        peso = _log_up(t0, t1) * _log_up(u0, u1) * ((v1 - v0) / (v0 * v1)) * (1 + 1e-14)
        cota = sup * peso
        # estimativa (nao rigorosa) da cota inferior, so para decidir onde dividir
        num2 = thd - t0 - u0
        s_max = np.where(num2 > 0, num2 / v0 - 1.0, -1.0)
        inf_est = 1.0 - C.f_dn(s_max + 0.0)
        borda = ~((v1 <= u0) & (u1 <= t0))
        inf_est = np.where(borda, 0.0, np.minimum(inf_est, sup))
        gap = (sup - inf_est) * peso
        total = fechadas + float(np.sum(cota))
        gtot = float(np.sum(gap))
        if verbose:
            print('   E_D it %2d: caixas %8d  cota %.6f  folga estimada %.6f' % (it, len(t0), total, gtot), flush=True)
        if gtot < alvo or it == max_iter - 1:
            break
        # dividir as caixas de maior folga, respeitando o orcamento
        cap = max(1, (max_caixas - len(t0)) // 7)
        if cap <= 0:
            break
        ordem = np.argsort(-gap)
        k = min(cap, int(np.sum(gap > 0.25 * gtot / max(1, len(t0)) * 4)), len(t0))
        k = max(k, 1)
        sel = np.zeros(len(t0), dtype=bool)
        sel[ordem[:k]] = True
        manter = [x[~sel] for x in B]
        d = [x[sel] for x in B]
        tm, um, vm = 0.5 * (d[0] + d[1]), 0.5 * (d[2] + d[3]), 0.5 * (d[4] + d[5])
        filhos = [[], [], [], [], [], []]
        for (ta, tb) in ((d[0], tm), (tm, d[1])):
            for (ua, ub) in ((d[2], um), (um, d[3])):
                for (va, vb) in ((d[4], vm), (vm, d[5])):
                    for lst, arr in zip(filhos, (ta, tb, ua, ub, va, vb)):
                        lst.append(arr)
        F_ = [np.concatenate(l) for l in filhos]
        mm = (F_[2] <= F_[1]) & (F_[4] <= F_[3])
        B = [np.concatenate([a, b[mm]]) for a, b in zip(manter, F_)]
    return total * (1 + FOLGA)


def G_adaptativo(C, c, eps=0.03, alpha=1, **kw):
    G0, partes = G_rigoroso(C, c, eps, alpha, nD=20)
    ED = ED_adaptativo(C, c, eps, alpha, **kw)
    G = up(partes['inv_c'] + partes['EA'] + partes['EB'] + partes['EC'] + ED) * (1 + FOLGA)
    partes['ED'] = ED
    return G, partes


# ============================== 5. os doze termos ==============================
def termos_rigorosos(C, al, be, ga, K_hi, n1=40000, n2=1500, n4=80):
    """devolve cotas: g1,g2,g6,g7 inferiores; g4,g5,g8..g12 superiores (sem g3)."""
    cl = dn(2.0 * ENG_lo / al)
    ch = up(2.0 * ENG_hi / al)
    out = {}
    out['g1'] = dn(cl * float(C.f_dn(dn(0.5 / al))))
    out['g2'] = dn(dn(2.0 * ENG_lo / be) * float(C.f_dn(dn(0.5 / be))))

    # g4, g5 (superior): c int F((th(u) - u)/al) du/u, th = max(1/2, thL(u))
    for k, hi in (('g4', 1.0 / 3.0), ('g5', ga)):
        u = np.linspace(al, hi, n1 + 1)
        mlo, mhi = med_log(u)
        th = np.maximum(0.5, thL_lo(u[:-1], u[1:]))
        s = dn_arr((th - u[1:]) / al)
        out[k] = ch * float(np.sum(C.F_up(s) * mhi)) * (1 + FOLGA)

    # g6, g7 (inferior): c intint f((th(u,v) - u - v)/al) du dv/(uv)
    def int67(vlo_, vhi_, triangular):
        u = np.linspace(al, be, n2 + 1)
        v = np.linspace(vlo_, vhi_, n2 + 1)
        mu_lo, _ = med_log(u)
        mv_lo, _ = med_log(v)
        U0, V0 = np.meshgrid(u[:-1], v[:-1], indexing='ij')
        U1, V1 = np.meshgrid(u[1:], v[1:], indexing='ij')
        dentro = (U1 <= V0) if triangular else np.ones_like(U0, dtype=bool)
        th = np.full(U0.shape, 0.5)
        th = np.maximum(th, thL_lo(U0 + V0, U1 + V1))                      # q2 = p1 p2
        tv = thL_lo(V0, V1)
        th = np.where(2 * U1 + V1 + 1e-12 <= tv, np.maximum(th, tv), th)     # q2 = p2 (p1 <= D certificado)
        tu = thL_lo(U0, U1)
        th = np.where(U1 + 2 * V1 + 1e-12 <= tu, np.maximum(th, tu), th)     # q2 = p1
        s = dn_arr((th - U1 - V1) / al)
        integ = np.where(dentro, C.f_dn(s), 0.0)
        return cl * float(np.sum(integ * np.outer(mu_lo, mv_lo))) * (1 - FOLGA)

    out['g6'] = int67(al, be, True)
    out['g7'] = int67(be, ga, False)

    # g8, g9, g10 (superior): 1D com integral interna exata; integrandos decrescentes em u (kappa crescente: avaliado em u_hi)
    def int1d(u0, u1, integrando, kappa, n=20000):
        if u1 <= u0:
            return 0.0
        uu = np.linspace(u0, u1, n + 1)
        tot = mp.mpf(0)
        for a, b in zip(uu[:-1], uu[1:]):
            A = iv.mpf([float(a), float(a)])
            val = integrando(A) * iv.mpf(kappa(float(b))) * (iv.mpf(float(b)) - A)
            tot += val.b
        return up(float(tot))

    kap8 = lambda u: K_hi
    kap35 = lambda u: K_hi   # min(36/(5(1-u)), K) <= K
    out['g8'] = int1d(ga, 1.0 / 3.0, lambda U: iv.log((1 - 2 * U) / U) / (U * (1 - U)), kap8)
    out['g9'] = (int1d(al, min(0.1, 1.0 / 3.0), lambda U: iv.log(2 - 3 * U) / (U * (1 - U)), kap35)
                 + int1d(max(al, 0.1), 1.0 / 3.0, lambda U: iv.log(2 - 3 * U) / (U * (1 - U)), kap8))
    out['g10'] = int1d(be, ga, lambda U: iv.log((1 - U - iv.mpf(ga)) / iv.mpf(ga)) / (U * (1 - U)), kap8)

    # g11, g12 (superior): caixas 4D, medida exata por fatores, omega por sup de sufixo
    def int1112(caso):
        t = np.linspace(al, be, n4 + 1)
        lg_lo, lg_hi = med_log(t)
        i2_lo, i2_hi = med_inv(t)
        t4v = t if caso == 11 else np.linspace(be, ga, n4 + 1)
        lg4_lo, lg4_hi = med_log(t4v)
        tot = 0.0
        for i1 in range(n4):
            a1, b1 = t[i1], t[i1 + 1]
            kap = K_hi            # kappa = min(36/(5(1-u)), K) <= K em toda parte
            for i2 in range(n4):
                a2, b2 = t[i2], t[i2 + 1]
                if a1 > b2:
                    continue
                A3, A4 = np.meshgrid(t[:-1], t4v[:-1], indexing='ij')
                B3, B4 = np.meshgrid(t[1:], t4v[1:], indexing='ij')
                toca = (a2 <= B3)
                if caso == 11:
                    toca &= (A3 <= B4)
                arg_lo = (1.0 - b1 - b2 - B3 - B4) / b2
                ws = C.w_sup(dn_arr(arg_lo) - 1e-12)
                peso = lg_hi[i1] * i2_hi[i2] * np.outer(lg_hi, lg4_hi)
                tot += kap * float(np.sum(np.where(toca, ws, 0.0) * peso))
        return tot * (1 + FOLGA)

    out['g11'] = int1112(11)
    out['g12'] = int1112(12)
    return out


def margem(T, K3_hi, a):
    g3 = up(float(K3_hi) * float(iv.log(1 / (iv.mpf(a) - 1)).b))
    lo = (3 * T['g1'] + T['g2'] - 4 * g3 - T['g4'] - T['g5'] + T['g6'] + T['g7'] - 2 * T['g8'] - T['g9'] - T['g10'] - T['g11'] - T['g12'])
    # folga para os arredondamentos desta combinacao (12 parcelas)
    return lo - 1e-9 * (abs(3 * T['g1']) + T['g2'] + 4 * g3 + T['g4'] + T['g5'] + T['g6'] + T['g7'] + 2 * T['g8'] + T['g9'] + T['g10'] + T['g11'] + T['g12']), g3


if __name__ == '__main__':
    t0 = time.time()
    C = Crivo()
    # --- G(c): malha uniforme (conferencia) e subdivisao adaptativa (cota usada) ---
    Gs = []
    for nD in (60, 140):
        Gv, partes = G_rigoroso(C, 0.195, eps=0.03, nD=nD)
        Gs.append(Gv)
        print('G(0.195) rigoroso, malha uniforme nD = %d: %.6f   E_D = %.6f   (%.0f s)' % (nD, Gv, partes['ED'], time.time() - t0), flush=True)
    Ga, partes = G_adaptativo(C, 0.195, eps=0.03)
    Gs.append(Ga)
    print('G(0.195) rigoroso, adaptativo: %.6f   partes %s   (%.0f s)' % (Ga, {k: round(float(v), 6) for k, v in partes.items()}, time.time() - t0), flush=True)
    G_hi = min(Gs)
    K_hi = up(2.0 * ENG_hi * G_hi)
    print('=> G_hi = %.6f   K_hi = 2 e^-gamma G_hi = %.6f   (quadratura: 6.066933 / 6.812674)' % (G_hi, K_hi), flush=True)
    al, be, ga = 0.085, 0.133, 0.251
    T = termos_rigorosos(C, al, be, ga, K_hi)
    print('termos rigorosos (cortes %.3f, %.3f, %.3f):' % (al, be, ga))
    for k, v in T.items():
        print('   %-4s %s %.6f' % (k, '>=' if k in ('g1', 'g2', 'g6', 'g7') else '<=', v))
    registro = {}
    for rot, K3 in (('V1 (g3 com 8)', 8.0), ('V2 (g3 com K)', K_hi)):
        print('== %s' % rot)
        res = []
        for a in (1.83, 1.825, 1.82, 1.815, 1.813, 1.812, 1.81, 1.80, 1.79, 1.785, 1.784, 1.783):
            M, g3 = margem(T, K3, a)
            res.append(dict(a=a, g3_sup=g3, margem_inf=M, certificado=bool(M > 0)))
            print('   a = %.3f   g3 <= %.6f   margem >= %+.6f   %s' % (a, g3, M, 'CERTIFICADO' if M > 0 else 'nao fecha'), flush=True)
        registro[rot] = res
    import json
    registro.update(dict(cortes=[al, be, ga], G_sup=G_hi, K_sup=K_hi, termos=T, eps=0.03, c=0.195,
                         tabelas='F,f: h=2^-17, s<=32; omega: h=2^-14, u<=12; arredondamento dirigido (nextafter)'))
    with open('certificado_goldbach.json', 'w', encoding='utf-8') as fj:
        json.dump(registro, fj, indent=1)
    print('tempo total %.0f s' % (time.time() - t0))

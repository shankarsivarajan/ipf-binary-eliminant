"""Reproduce every numerical claim of Appendix A of the paper from the data printed there.

Each check recomputes the quantity independently and compares it with the value stated in the paper.
Real-root counts use certified root isolation (Arb balls in python-flint); polynomials over Q are exact.

Usage:
    python reproduce.py          # full verification (Examples A.1-A.9)
    python reproduce.py --fast   # skip Example A.7 (2x3x4)
    python reproduce.py --jobs 1 # serial evaluation of the primes in A.6 and A.7
"""
import argparse
import itertools
import sys
import time
from fractions import Fraction as F
from math import comb, factorial, lcm

import flint
import numpy as np

from ipf_binary_eliminant import (
    build_exact,
    corner_eliminant,
    default_jobs,
    delta,
    eliminant_22k as eliminant_22K,
    ipf_ntwi,
    limit_eliminant_mod_p,
    ml_eliminant,
    orbit_basis,
    pi_matrix,
)

RESULTS = []
T0 = time.time()


def check(label, ok, detail=""):
    RESULTS.append((label, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"   ({detail})" if detail else ""), flush=True)


def close(a, b, digits=10):
    return abs(a - b) <= 0.6 * 10 ** (-digits) * max(1.0, abs(b))


def to_fmpz(P):
    """Convert an fmpq_poly (or coefficient list) to a primitive integer fmpz_poly."""
    cs = P.coeffs() if hasattr(P, "coeffs") else P
    L = 1
    for c in cs:
        q = int(c.q) if hasattr(c, "q") else 1
        L = lcm(L, q)
    return flint.fmpz_poly([int(c * L) if hasattr(c, "q") else int(c) for c in cs])


def real_roots_certified(Z):
    """Certified real roots of a squarefree fmpz_poly: a root is real iff its isolating ball meets R."""
    roots = Z.complex_roots()
    real = sorted(float(z.real.mid()) for z, _ in roots if z.imag.contains(0))
    nonreal = sum(1 for z, _ in roots if not z.imag.contains(0))
    assert len(real) + nonreal == Z.degree()
    return real


def irreducible(Z):
    _, fac = Z.factor()
    return len(fac) == 1 and fac[0][1] == 1


def table22(t_slices, n_slices):
    """Convert K slices (x_{ij}) to shape-(2, 2, K) float arrays."""
    return (
        np.stack([np.array(s, dtype=float) for s in t_slices], axis=2),
        np.stack([np.array(s, dtype=float) for s in n_slices], axis=2),
    )


def common_odds_ratio(P, T):
    or_ratios = P[0, 0] * P[1, 1] / (P[0, 1] * P[1, 0]) / (T[0, 0] * T[1, 1] / (T[0, 1] * T[1, 0]))
    assert np.allclose(or_ratios, or_ratios[0])
    return float(or_ratios[0])


def stirling2(n, k):
    if n == k:
        return 1
    if k == 0 or k > n:
        return 0
    return k * stirling2(n - 1, k) + stirling2(n - 1, k - 1)


def pole_count(a, b, r):
    """N(a, b; r) of Proposition 4.13."""
    return sum((-1) ** (a - s) * factorial(s - 1) * stirling2(a - r, s - r) * s ** (b - r) for s in range(max(r, 1), a + 1))


def tutte01(a, b):
    """tau(a, b) = |sum over forests of K_{a,b} of (-1)^|F||, by splitting off the tree of a fixed vertex."""
    memo = {}

    def fs(p, q):
        if p == 0 or q == 0:
            return 1
        if (p, q) not in memo:
            tot = 0
            for i in range(1, p + 1):
                for j in range(0, q + 1):
                    if j == 0 and i > 1:
                        continue
                    t = 1 if j == 0 else i ** (j - 1) * j ** (i - 1)
                    tot += comb(p - 1, i - 1) * comb(q, j) * (-1) ** (i + j - 1) * t * fs(p - i, q - j)
            memo[(p, q)] = tot
        return memo[(p, q)]
    return abs(fs(a, b))


def deg_E0(J, K):
    """Corollary 4.14: (deg E_0, total), summing tau * N over sets of disjoint bicliques."""
    rects = [(set(S), set(Q)) for r1 in range(1, J + 1) for S in itertools.combinations(range(J), r1)
             for r2 in range(1, K + 1) for Q in itertools.combinations(range(K), r2)]
    out = [0, 0]

    def rec(start, ur, uc, fam):
        w = 1
        for S, Q in fam:
            w *= tutte01(len(S), len(Q))
        if w:
            n = pole_count(J - sum(len(S) - 1 for S, _ in fam), K - sum(len(Q) - 1 for _, Q in fam), len(fam))
            out[1] += w * n
            if not any(0 in S and 0 in Q for S, Q in fam):
                out[0] += w * n
        for i in range(start, len(rects)):
            S, Q = rects[i]
            if not (S & ur or Q & uc):
                rec(i + 1, ur | S, uc | Q, fam + [(S, Q)])
    rec(0, set(), set(), [])
    return tuple(out)



def main():
    parser = argparse.ArgumentParser(description="Verify Examples A.1-A.9 from the paper.")
    parser.add_argument("--fast", action="store_true", help="Skip Example A.7 (2x3x4).")
    parser.add_argument(
        "--jobs", type=int, default=default_jobs(),
        help="Worker processes for the independent primes in Examples A.6 and A.7 (default: up to 8; "
        "the dense modular linear algebra is memory-bound, so more workers rarely help).",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------ Example A.1
    T, n = table22(
        [[[2, 1], [1, 5]], [[1, 4], [3, 1]], [[3, 1], [2, 2]]],
        [[[12, 5], [8, 10]], [[7, 14], [11, 6]], [[9, 6], [4, 13]]],
    )
    E = eliminant_22K(T.astype(int), n.astype(int))
    Z = to_fmpz([E[i] for i in range(E.degree() + 1)])
    check("A.1: E has degree 12", Z.degree() == 12)
    check("A.1: E irreducible over Q", irreducible(Z))
    rr = real_roots_certified(Z)
    stated = [0.1734984020, 0.1779707973, 0.9717681410, 1.2197185992, 1.9477252408, 2.8146073184]
    check("A.1: real roots as stated", len(rr) == 6 and all(close(a, b) for a, b in zip(rr, stated)), f"{rr}")
    psi_hat = common_odds_ratio(ipf_ntwi(T, n), T)
    check("A.1: psi-hat = 1.2197185992", close(psi_hat, 1.2197185992), f"{psi_hat:.10f}")

    # ------------------------------------------------------------ Example A.2
    T1 = np.ones_like(T)
    E = eliminant_22K(T1.astype(int), n.astype(int))
    Z = to_fmpz([E[i] for i in range(E.degree() + 1)])
    x1 = flint.fmpz_poly([-1, 1])
    e = 0
    while Z.degree() > 0 and Z % x1 == 0:
        Z = Z // x1
        e += 1
    c = Z.content()
    Fp = Z / c if c != 0 else Z
    if Fp.coeffs()[-1] < 0:
        Fp = -Fp
    stated_F = [-16963914240, -54554310492, -75784685929, -45268267044, 5810133454, 27735604391, 17421462240, 4236232000]
    check("A.2: E = const * (psi-1)^5 * F", e == 5 and Fp.degree() == 7, f"power {e}, deg F {Fp.degree()}")
    check("A.2: F coefficients as stated", [int(v) for v in Fp.coeffs()] == stated_F)
    check("A.2: F irreducible over Q", irreducible(Fp))
    rr = real_roots_certified(Fp)
    psi_hat = common_odds_ratio(ipf_ntwi(T1, n), T1)
    check(
        "A.2: single real root = MLE 1.4210239993",
        len(rr) == 1 and close(rr[0], 1.4210239993) and close(psi_hat, 1.4210239993),
        f"{rr}, IPF {psi_hat:.10f}",
    )

    # ------------------------------------------------------------ Example A.3
    # Theorem 3.3(4): coinciding odds ratios rho = 10, 10, 3, counts of Example A.1
    T3c = np.stack([np.array(t) for t in ([[2, 1], [1, 5]], [[5, 1], [1, 2]], [[3, 1], [2, 2]])], axis=2)
    n3c = np.stack([np.array(t) for t in ([[12, 5], [8, 10]], [[7, 14], [11, 6]], [[9, 6], [4, 13]])], axis=2)
    E = eliminant_22K(T3c, n3c)

    def order_at(P, num, den):
        f = flint.fmpz_poly([-num, den])
        k = 0
        while True:
            q, r = divmod(P, f)
            if r != 0:
                return P, k
            P, k = q, k + 1

    F3, e10 = order_at(E, 1, 10)
    _, e3 = order_at(F3, 1, 3)
    check("A.3: E has a zero of order 2 at 1/10 and none at 1/3", e10 == 2 and e3 == 0, f"orders {e10}, {e3}")
    Z3 = to_fmpz([F3[i] for i in range(F3.degree() + 1)])
    check("A.3: F has degree 10 and is irreducible over Q", Z3.degree() == 10 and irreducible(Z3))
    rr = real_roots_certified(Z3)
    stated = [0.1866899379, 0.1914227063, 0.2048183050, 0.2301448908]
    check("A.3: real roots as stated", len(rr) == 4 and all(close(a, b) for a, b in zip(rr, stated)), f"{rr}")
    P = ipf_ntwi(T3c.astype(float), n3c.astype(float))
    psi_hat = P[0, 0, 0] * P[1, 1, 0] / (P[0, 1, 0] * P[1, 0, 0]) / 10
    check("A.3: psi-hat = 0.2048183050", close(psi_hat, 0.2048183050), f"{psi_hat:.10f}")

    # ------------------------------------------------------------ Example A.4
    T3 = np.array([[[3, 3, 4], [5, 1, 1], [5, 5, 2]], [[2, 5, 3], [2, 5, 2], [3, 4, 3]]])
    n3 = np.array([[[1, 1, 8], [7, 8, 5], [8, 3, 5]], [[8, 2, 3], [2, 5, 9], [2, 4, 4]]])
    P11, _ = corner_eliminant(T3, n3)
    Z = to_fmpz(P11)
    check("A.4: E_11 has degree 81", Z.degree() == 81)
    check("A.4: E_11 irreducible over Q", irreducible(Z))
    rr = real_roots_certified(Z)
    m11 = int(n3[0, 0, 0] + n3[1, 0, 0])
    inside = [r for r in rr if 0 < r < m11]
    stated = [2.2887616252, 2.7354972215, 3.2838372433, 4.2591282778, 4.5510375640]
    check("A.4: 33 real roots", len(rr) == 33, f"{len(rr)}")
    check(
        "A.4: m11 = 9 and five roots in (0, 9) as stated",
        m11 == 9 and len(inside) == 5 and all(close(a, b) for a, b in zip(inside, stated)),
        f"{inside}",
    )
    x_hat = float(ipf_ntwi(T3.astype(float), n3.astype(float))[0, 0, 0])
    check("A.4: fitted P_111 = 3.2838372433", close(x_hat, 3.2838372433), f"{x_hat:.10f}")

    # ------------------------------------------------------------ Example A.5
    # Theorem 4.8: joint eigenvalues of the Gamma_q outside U for the first two columns of Example A.4
    T4, n4 = T3[:, :, :2], n3[:, :, :2]
    eqs4 = build_exact(T4, n4)
    G = [flint.fmpq_mat([[flint.fmpq(int(v)) for v in row] for row in delta(eqs4, q)]) for q in range(5)]
    Dinv = G[2].inv()
    G = [Dinv * g for g in G]  # Gamma_q normalized by alpha'_3 = 1
    dim = G[0].nrows()
    I36 = flint.fmpq_mat(dim, dim, [int(i == j) for i in range(dim) for j in range(dim)])
    c = (7, 11, 0, 13, 17)  # L = sum_q c_q Gamma_q has eigenvalue 7 a'_1 + 11 a'_2 + 13 b_1 + 17 b_2 at theta
    L = sum((c[q] * G[q] for q in range(5)), flint.fmpq_mat(dim, dim))
    fac = flint.fmpq_poly(L.charpoly()).factor()[1]
    stated = {(0, F(4, 15), F(-4, 15), 0): 1, (F(63, 20), 0, F(3, 5), 0): 1, (0, F(16, 1625), 0, F(-24, 65)): 1,
              (F(-9, 125), 0, 0, F(-6, 25)): 1, (0, 0, F(-1, 10), 0): 2, (0, 0, 0, F(-16, 55)): 2, (0, 0, 0, 0): 16}
    by_value = {7 * t[0] + 11 * t[1] + 13 * t[2] + 17 * t[3]: t for t in stated}
    found, semisimple = {}, True
    for f, e in fac:
        if f.degree() == 1:
            lam = -f[0] / f[1]
            found[by_value.get(F(int(lam.p), int(lam.q)))] = e
            semisimple &= dim - (L - lam * I36).rank() == e
    deg_U = [f.degree() for f, e in fac if f.degree() > 1]
    check("A.5: dim H = 36, and the 12 complex solutions form one factor in U", dim == 36 and deg_U == [12], f"{deg_U}")
    check("A.5: boundary eigenvalues and multiplicities as stated", found == stated, f"{len(found)} points")
    check("A.5: boundary eigenvalues semisimple", semisimple)
    # entries in the column k of B: saturated rows give m_jk, the other rows j < 3 give R_j, row 3 the rest of C_k
    m4, R4, C4 = n4[0] + n4[1], n4[0].sum(1), n4[0].sum(0)
    tables = {((0,), 0): (9, 15, -8), ((1,), 0): (2, 9, 5), ((0,), 1): (3, 15, -6), ((1,), 1): (2, 13, -3),
              ((0, 1), 0): (9, 9, -2), ((0, 1), 1): (3, 13, -4)}
    ok = list(m4[:, 0]) == [9, 9, 10] and list(m4[:, 1]) == [3, 13, 7] and list(R4) == [2, 15, 11] and list(C4) == [16, 12]
    for (sig, k), col in tables.items():
        X = [int(m4[j, k]) if j in sig else int(R4[j]) for j in (0, 1)]
        ok &= (X[0], X[1], int(C4[k]) - X[0] - X[1]) == col
    check("A.5: margins and boundary entries X_jk as stated", ok)

    # ---------------------------------------------------- Examples A.6 & A.7
    def mle_case(n_arr, label, stated_R, stated_deg, stated_root):
        res = ml_eliminant(n_arr, jobs=args.jobs)
        Eml, mult, x_mle = res.E, res.R_multiplicity, res.value
        check(f"{label}: E_ML degree {stated_deg}, irreducible", Eml.degree() == stated_deg and irreducible(Eml), f"{Eml.degree()}")
        check(
            f"{label}: R degree {stated_R} and E_ML divides R with multiplicity one (mod p)",
            res.R_degree == stated_R and mult == 1,
            f"R_deg {res.R_degree}, mult {mult}",
        )
        rr_ml = real_roots_certified(Eml)
        check(
            f"{label}: single real root = fitted P_111 = {stated_root}",
            len(rr_ml) == 1 and close(rr_ml[0], stated_root) and close(x_mle, stated_root),
            f"{rr_ml}, IPF {x_mle:.10f}",
        )

    mle_case(n3, "A.6", 89, 31, 4.1615312803)
    # Example A.6, E_0 (Theorem 4.10): factorization checked modulo a prime for two directions T'
    E_ml6 = ml_eliminant(n3, jobs=args.jobs).E
    pp = 1073741789
    factors6 = [([288, -104, 11], 1), ([29808, -10233, 1045], 1), ([2025, -663, 92], 1), ([7290, -3393, 430], 1),
                ([720, -191, 21], 1), ([-90, 23], 2), ([-36, 7], 2)]
    pred = flint.nmod_poly([int(c) % pp for c in E_ml6.coeffs()], pp)
    for cs, mu in factors6:
        pred *= flint.nmod_poly([c % pp for c in cs], pp) ** mu
    pred *= flint.nmod(1, pp) / pred.coeffs()[-1]
    ok6 = True
    for seed in (21, 22):
        E0, _ = limit_eliminant_mod_p(n3, np.random.default_rng(seed).integers(1, 10, size=n3.shape), pp)
        ok6 = ok6 and E0 == pred
    check("A.6: E_0 = c E_ML (11x^2-104x+288)...(23x-90)^2(7x-36)^2, degree 45, for two directions (mod p)",
          ok6 and pred.degree() == 45)
    if args.fast:
        print("[SKIP] A.7 (--fast mode)", flush=True)
    else:
        n5 = np.array([[[8, 3, 5, 8], [2, 3, 2, 5], [9, 2, 4, 4]], [[9, 2, 5, 3], [1, 7, 1, 3], [5, 5, 2, 9]]])
        mle_case(n5, "A.7", 477, 115, 9.9706390967)
    check("A.6, A.7: deg E_0 = 45 and 216 by Corollary 4.14 (totals 81 and 432)", deg_E0(3, 3) == (45, 81) and deg_E0(3, 4) == (216, 432), f"{deg_E0(3, 3)}, {deg_E0(3, 4)}")

    # ------------------------------------------------------------ Definition 4.9
    # the weights tau(a, b) by direct enumeration of the forests of K_{a,b}
    def tau(a, b):
        edges = [(i, a + j) for i in range(a) for j in range(b)]
        total = 0
        for mask in range(1 << len(edges)):
            parent = list(range(a + b))

            def find(x):
                while parent[x] != x:
                    x = parent[x]
                return x
            forest, size = True, 0
            for e, (u, v) in enumerate(edges):
                if mask >> e & 1:
                    ru, rv = find(u), find(v)
                    if ru == rv:
                        forest = False
                        break
                    parent[ru] = rv
                    size += 1
            if forest:
                total += (-1) ** size
        return abs(total)

    taus = {(a, b): tau(a, b) for (a, b) in [(1, 3), (2, 2), (2, 3), (2, 4), (3, 3), (3, 4), (4, 4)]}
    check("Definition 4.9: tau = 0, 1, 2, 3, 20, 96, 1071", [taus[k] for k in sorted(taus)] == [0, 1, 2, 3, 20, 96, 1071], f"{taus}")

    # ------------------------------------------------------------ Example A.8
    T6, n6 = table22(
        [[[197, 53], [98, 102]], [[23, 5], [23, 57]], [[142, 79], [85, 48]]],
        [[[132, 430], [663, 34]], [[77, 439], [472, 34]], [[107, 518], [785, 3493]]],
    )
    E = eliminant_22K(T6.astype(int), n6.astype(int))
    Z = to_fmpz([E[i] for i in range(E.degree() + 1)])
    check("A.8: E has degree 12", Z.degree() == 12)
    roots = [complex(z.real.mid(), z.imag.mid()) for z, _ in Z.complex_roots()]
    r_ = n6[0].sum(0)
    rp = n6[1].sum(0)
    c_ = n6[:, 0, :].sum(0)
    N_tot = n6[0, 0, :].sum()
    rho = T6[0, 0] * T6[1, 1] / (T6[0, 1] * T6[1, 0])

    def solution(psi):
        xs = [
            np.roots([1 - psi * rho[k], rp[k] - c_[k] + psi * rho[k] * (r_[k] + c_[k]), -psi * rho[k] * r_[k] * c_[k]])
            for k in range(3)
        ]
        best = min((abs(sum(xs[k][ch[k]] for k in range(3)) - N_tot), ch) for ch in itertools.product(range(2), repeat=3))
        x = np.array([xs[k][best[1][k]] for k in range(3)])
        S = np.zeros((2, 2, 3), complex)
        S[0, 0] = x
        S[0, 1] = r_ - x
        S[1, 0] = c_ - x
        S[1, 1] = rp - c_ + x
        return S

    def radius(S):
        I_ = np.eye(S.size)
        B = orbit_basis(S.shape)
        D = (I_ - pi_matrix(S, 0)) @ (I_ - pi_matrix(S, 1)) @ (I_ - pi_matrix(S, 2))
        return float(np.max(np.abs(np.linalg.eigvals(np.linalg.pinv(B) @ D @ B))))

    psi_hat = common_odds_ratio(ipf_ntwi(T6, n6), T6)
    check("A.8: psi-hat = 0.0103229485", close(psi_hat, 0.0103229485), f"{psi_hat:.10f}")
    pair = [
        z for z in roots
        if abs(z - complex(-0.0429312847, 0.0067384684)) < 1e-8
        or abs(z - complex(-0.0429312847, -0.0067384684)) < 1e-8
    ]
    check("A.8: conjugate pair psi = -0.0429312847 +- 0.0067384684i is a root", len(pair) == 2)
    rads = [radius(solution(z)) for z in pair]
    check("A.8: spectral radius 0.5347 at the pair", all(abs(r - 0.5347) < 5e-5 for r in rads), f"{rads}")
    check(
        "A.8: spectral radius 0.7310 at the fitted table",
        abs(radius(solution(psi_hat)) - 0.7310) < 5e-5,
        f"{radius(solution(psi_hat)):.6f}",
    )

    # ------------------------------------------------------------ Example A.9
    T7, n7 = table22([[[1, 1], [1, 1]], [[1, 1], [1, 1]]], [[[10, 1], [3, 1]], [[1, 1], [50, 10]]])
    E = eliminant_22K(T7.astype(int), n7.astype(int))
    Z = to_fmpz([E[i] for i in range(E.degree() + 1)])
    x1 = flint.fmpz_poly([-1, 1])
    e = 0
    while Z.degree() > 0 and Z % x1 == 0:
        Z = Z // x1
        e += 1
    c = Z.content()
    Fp = Z / c if c != 0 else Z
    if Fp.coeffs()[-1] < 0:
        Fp = -Fp
    r7 = n7[0].sum(0)
    c7 = n7[:, 0, :].sum(0)
    N7 = n7[0, 0, :].sum()
    Nk7 = n7.sum((0, 1))
    check("A.9: N = 11 differs from sum r_k c_k / N_k", N7 == 11 and abs(N7 - (r7 * c7 / Nk7).sum()) > 1e-6)
    check("A.9: E = const * (psi-1) * F, F as stated", e == 1 and [int(v) for v in Fp.coeffs()] == [-2420, -5687, 3686, 10812])
    check("A.9: F irreducible over Q", irreducible(Fp))
    rr = real_roots_certified(Fp)
    check(
        "A.9: three real roots as stated",
        len(rr) == 3 and all(close(a, b) for a, b in zip(rr, [-0.5882641171, -0.5054368472, 0.7527834652])),
        f"{rr}",
    )
    rp7 = n7[1].sum(0)
    allreal = True
    for psi in rr:
        xs = [np.roots([1 - psi, rp7[k] - c7[k] + psi * (r7[k] + c7[k]), -psi * r7[k] * c7[k]]) for k in range(2)]
        ok = any(
            abs(xs[0][a] + xs[1][b] - N7) < 1e-8 * N7
            and abs(np.imag(xs[0][a])) < 1e-12
            and abs(np.imag(xs[1][b])) < 1e-12
            for a in range(2)
            for b in range(2)
        )
        allreal &= ok
    check("A.9: each real root carries a solution with real entries", allreal)
    check("A.9: psi-hat = 0.7527834652", close(common_odds_ratio(ipf_ntwi(T7, n7), T7), 0.7527834652))

    nfail = sum(1 for _, ok in RESULTS if not ok)
    print(f"\n{len(RESULTS) - nfail}/{len(RESULTS)} checks passed in {(time.time() - T0) / 60:.1f} min")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()

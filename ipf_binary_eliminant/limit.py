"""The limit E_0 of the corner eliminants along the line of seeds T(eta) = 1 + eta T' (Theorem 4.10), modulo a prime.

E_eta, the monic corner eliminant for the seed T(eta), is evaluated modulo p at eta = 1/N, N = 1, 2, ..., through the
integer seed N*1 + T' (the same model). Each coefficient is a rational function of eta, recovered by rational
reconstruction from the interpolating polynomial; the number of points is increased until the result stabilizes.
Clearing denominators and dividing by the largest power of eta gives E_0 modulo p, up to a constant factor.
"""
import flint

from ._common import to_corner
from .atkinson import build_exact, delta
from .corner_pencil import monic_mod_p


def _eta_point(n, Tp, N, p):
    T = N + Tp
    J, K = n.shape[1], n.shape[2]
    eqs = build_exact(T, n)
    Ds = [delta(eqs, q) for q in range(J + K)]
    s11 = flint.nmod(int(T[0, 0, 0]), p) / flint.nmod(int(T[1, 0, 0]), p)
    _, co = monic_mod_p(Ds, J, flint.nmod(int(n[0, 0, 0] + n[1, 0, 0]), p), s11, p)
    return co


def _interpolate(xs, ys, p):
    c = list(ys)
    for j in range(1, len(xs)):
        for i in range(len(xs) - 1, j - 1, -1):
            c[i] = (c[i] - c[i - 1]) * pow(xs[i] - xs[i - j], -1, p) % p
    poly = flint.nmod_poly([c[-1]], p)
    for i in range(len(xs) - 2, -1, -1):
        poly = poly * flint.nmod_poly([-xs[i] % p, 1], p) + c[i]
    return poly


def _ratrecon(f, M, p):
    r0, r1 = M, f
    t0, t1 = flint.nmod_poly([0], p), flint.nmod_poly([1], p)
    while r1.degree() >= M.degree() // 2:
        q, r = divmod(r0, r1)
        r0, r1, t0, t1 = r1, r, t1, t0 - q * t1
    return r1, t1


def _E0_at(n, Tp, npts, p):
    pts, vals, N = [], [], 0
    while len(pts) < npts:
        N += 1
        try:
            co = _eta_point(n, Tp, N, p)
        except ZeroDivisionError:
            continue
        pts.append(pow(N, -1, p))
        vals.append([int(c) for c in co])
    deg = len(vals[0]) - 1
    if any(len(v) - 1 != deg for v in vals):
        raise ArithmeticError("the degree of E_eta varies over the sample points")
    M = flint.nmod_poly([1], p)
    for e in pts:
        M *= flint.nmod_poly([-e % p, 1], p)
    nums, dens = [], []
    for i in range(deg + 1):
        r, d = _ratrecon(_interpolate(pts, [v[i] for v in vals], p), M, p)
        nums.append(r)
        dens.append(d)
    q = flint.nmod_poly([1], p)
    for d in dens:
        q = q * d / q.gcd(d)
    coeffs = [nums[i] * (q / dens[i]) for i in range(deg + 1)]
    v = min(next(j for j, c in enumerate(ce.coeffs()) if int(c)) for ce in coeffs if ce.degree() >= 0)
    E0 = [int(ce.coeffs()[v]) if ce.degree() >= v else 0 for ce in coeffs]
    while E0 and E0[-1] == 0:
        E0.pop()
    E0 = flint.nmod_poly(E0, p)
    return E0 * (flint.nmod(1, p) / E0.coeffs()[-1]), max(c.degree() for c in coeffs)


def limit_eliminant_mod_p(n, direction, p=1073741789, start=120, maxpts=2000):
    """Monic E_0(x) mod p for the counts n (a 2 x J x K array of integers) and an integer direction T' of the same shape.

    The binary variable must be on axis 0 and the cell is (0, 0, 0). The number of sample points grows from `start`
    until two successive reconstructions agree and exceed twice the degree in eta. Returns (E_0 mod p, degree in eta).
    """
    n, Tp = to_corner(n, (0, 0, 0), direction)
    prev, npts = None, start
    while npts <= maxpts:
        E0, deg_eta = _E0_at(n, Tp, npts, p)
        if prev is not None and E0 == prev and npts > 2 * deg_eta + 2:
            return E0, deg_eta
        prev, npts = E0, int(npts * 1.5)
    raise RuntimeError("reconstruction of E_0 did not stabilize")

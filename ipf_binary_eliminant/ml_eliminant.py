"""Maximum likelihood eliminant E_ML of a 2 x J x K table (uniform seed T = 1; Section 4).

For T = 1 the corner pencil is singular, so E_11 is not defined. Instead the regular part R(x) of the
pencil is computed modulo many primes (R_mod_p), its simple part is reconstructed over Q, and E_ML is
the irreducible factor of R that vanishes at the fitted value, which IPF supplies.
"""
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from math import lcm

import flint
import numpy as np

from ._common import descending_primes, multimodular, to_corner
from .atkinson import build_exact, delta
from .ipf import ipf_ntwi
from .mle_regular_part import R_mod_p


@dataclass
class MLEliminant:
    """Result of ml_eliminant.

    E: the maximum likelihood eliminant, a primitive irreducible fmpz_poly with positive leading coefficient.
        Its roots are the values of the chosen cell at all complex critical points of the likelihood.
    value: the fitted value of the cell (by IPF), a real root of E.
    cell: the cell of the original table that E describes.
    R_degree: degree of the regular part R(x) of the singular pencil, which E divides.
    R_multiplicity: multiplicity of E in R modulo a prime (1 in every example of the paper).
    primes: number of primes combined in the reconstruction.
    """

    E: flint.fmpz_poly
    value: float
    cell: tuple
    R_degree: int
    R_multiplicity: int
    primes: int

    @property
    def degree(self):
        return self.E.degree()

    def real_roots(self):
        """Certified real roots of E, as floats, in increasing order."""
        return sorted(float(z.real.mid()) for z, _ in self.E.complex_roots() if z.imag.contains(0))


_WORKER = {}


def _init_worker(Ds, J, m11):
    _WORKER.update(Ds=Ds, J=J, m11=m11)


def _R_task(p):
    """Coefficients of R(x) mod p, or None if p is unlucky."""
    w = _WORKER
    try:
        return R_mod_p(w["Ds"], w["J"], Fraction(1), w["m11"], p)[2]
    except ZeroDivisionError:
        return None


def _R_stream(Ds, J, m11, jobs):
    """(p, R mod p or None) for primes below 2^62 in decreasing order, evaluated by `jobs` processes."""
    Ds_used = {0: Ds[0], J: Ds[J]}  # R_mod_p reads only these
    primes = descending_primes()
    if jobs <= 1:
        _init_worker(Ds_used, J, m11)
        for p in primes:
            yield p, _R_task(p)
        return
    with ProcessPoolExecutor(jobs, initializer=_init_worker, initargs=(Ds_used, J, m11)) as pool:
        while True:
            batch = list(itertools.islice(primes, jobs))
            yield from zip(batch, pool.map(_R_task, batch))


def _simple_part(co, p):
    P = flint.nmod_poly(co, p)
    out = flint.nmod_poly([1], p)
    for f, mu in P.factor_squarefree()[1]:
        if mu == 1:
            out *= f
    return [int(v) for v in out.coeffs()]


def _primitive(f):
    cs = f.coeffs()
    L = 1
    for c in cs:
        L = lcm(L, int(c.q))
    return flint.fmpz_poly([int(c * L) for c in cs])


def ml_eliminant(n, cell=(0, 0, 0), jobs=1, maxp=400):
    """Maximum likelihood eliminant of one cell of a 2 x J x K table of counts.

    n: nonnegative integer counts with positive two-way margins. Any one axis may be the binary
        variable (shape (2, J, K), (J, 2, K) or (J, K, 2)), with J, K >= 2.
    cell: the 0-based cell (in the axis order of n) whose fitted value E describes.
    jobs: worker processes for the independent primes. With jobs > 1, call this from code guarded by
        `if __name__ == "__main__":` (the usual multiprocessing requirement for scripts).
    maxp: maximum number of primes to combine.

    Returns an MLEliminant; E.degree() is the maximum likelihood degree for generic counts.
    """
    m, _ = to_corner(n, cell)
    J, K = m.shape[1], m.shape[2]
    T = np.ones(m.shape, dtype=np.int64)
    eqs = build_exact(T, m)
    Ds = [delta(eqs, q) for q in range(J + K)]
    m11 = int(m[0, 0, 0] + m[1, 0, 0])

    first = []  # (p, coefficients of R mod p) at the first good prime

    def stream():
        for p, co in _R_stream(Ds, J, m11, jobs):
            if co is None:
                yield p, None, None
                continue
            if not first:
                first.append((p, co))
            sp = _simple_part(co, p)
            yield p, len(sp) - 1, sp

    gen = stream()
    try:
        rec, npr = multimodular(gen, maxp)
    finally:
        gen.close()  # shuts down the worker pool

    # E_ML is the irreducible factor of the simple part of R that vanishes at the IPF fit.
    S = flint.fmpq_poly([flint.fmpq(c.numerator, c.denominator) for c in rec])
    value = float(ipf_ntwi(T.astype(float), m.astype(float))[0, 0, 0])
    best = None
    for f, _ in S.factor()[1]:
        Zf = _primitive(flint.fmpq_poly(f))
        cs = [float(c) for c in Zf.coeffs()]
        res = abs(sum(c * value**i for i, c in enumerate(cs))) / sum(abs(c) * abs(value) ** i for i, c in enumerate(cs))
        if best is None or res < best[0]:
            best = (res, Zf)
    E = best[1]
    if not any(abs(r - value) <= 1e-6 * max(1.0, abs(value)) for r in
               (float(z.real.mid()) for z, _ in E.complex_roots() if z.imag.contains(0))):
        raise ArithmeticError("no factor of the regular part has a real root at the IPF fit")

    p0, co0 = first[0]
    R = flint.nmod_poly(co0, p0)
    Ep = flint.nmod_poly([int(c) % p0 for c in E.coeffs()], p0)
    mult, Q = 0, R
    while Q.degree() >= Ep.degree():
        q, r = divmod(Q, Ep)
        if r != 0:
            break
        Q, mult = q, mult + 1

    return MLEliminant(E=E, value=value, cell=tuple(int(c) for c in cell), R_degree=R.degree(),
                       R_multiplicity=mult, primes=npr)


def default_jobs():
    """A sensible worker count: the computation is memory-bound, so more than 8 rarely helps."""
    return min(os.cpu_count() or 1, 8)

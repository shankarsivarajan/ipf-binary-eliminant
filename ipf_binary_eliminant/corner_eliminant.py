"""Exact corner-entry eliminant E_{11}(x) of Theorem 4.7 over Q via CRT and rational reconstruction."""
from fractions import Fraction as F

import flint

from ._common import descending_primes, multimodular, to_corner
from .atkinson import build_exact, delta
from .corner_pencil import monic_mod_p


def eliminant_T(T, n, maxp=600, cell=(0, 0, 0)):
    """Compute the monic eliminant E_{11}(x) in Q[x] for seed table T and counts n.

    T: a positive integer seed table, generic (for the uniform seed T = 1 the pencil is singular;
        use ml_eliminant instead). n: nonnegative integer counts with positive two-way margins.
    Any one axis may be the binary variable. cell: the 0-based cell whose fitted value E describes.
    Returns (E, number of primes used).
    """
    n, T = to_corner(n, cell, T)  # the same relabeling for both
    J, K = T.shape[1], T.shape[2]
    eqs = build_exact(T, n)
    Ds = [delta(eqs, q) for q in range(J + K)]
    s11 = F(int(T[0, 0, 0]), int(T[1, 0, 0]))
    m11 = int(n[0, 0, 0] + n[1, 0, 0])

    def stream():
        for p in descending_primes():
            try:
                cs = flint.nmod(s11.numerator, p) / flint.nmod(s11.denominator, p)
                N, co = monic_mod_p(Ds, J, flint.nmod(m11, p), cs, p)
            except ZeroDivisionError:
                yield p, None, None
                continue
            yield p, N, co

    try:
        rec, npr = multimodular(stream(), maxp)
    except ArithmeticError as e:
        raise ValueError(
            "the corner pencil is singular for this seed table (" + str(e) + "); this happens for "
            "non-generic seeds such as T = 1, whose eliminant is computed by ml_eliminant(n)"
        ) from None
    return flint.fmpq_poly([flint.fmpq(c.numerator, c.denominator) for c in rec]), npr

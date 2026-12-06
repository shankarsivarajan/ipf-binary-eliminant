"""Shared input handling and multimodular reconstruction for the corner and maximum likelihood eliminants."""
import flint
import numpy as np

from .mle_regular_part import ratrec


def as_count_table(a, name):
    """Return a as a 3-way int64 array, checking that its entries are integers."""
    arr = np.asarray(a)
    if arr.ndim != 3:
        raise ValueError(f"{name} must be a 3-way table, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        if not np.all(np.isfinite(arr)) or not np.all(arr == np.round(arr)):
            raise ValueError(f"{name} must have integer entries (the eliminants are computed exactly)")
    return arr.astype(np.int64)


def to_corner(n, cell, T=None):
    """Move the binary variable to axis 0 and the target cell to (0, 0, 0).

    The axes are permuted so that a variable with two levels comes first, and on each axis level 0 is
    swapped with the level of `cell`. Relabeling commutes with fitting, so the fitted value of `cell`
    in the original table is the fitted corner entry of the returned table. T, if given, is moved with n.
    """
    n = as_count_table(n, "n")
    if T is not None:
        T = as_count_table(T, "T")
        if T.shape != n.shape:
            raise ValueError(f"T and n must have the same shape, got {T.shape} and {n.shape}")
        if (T <= 0).any():
            raise ValueError("the seed table T must be positive")
    if (n < 0).any():
        raise ValueError("counts n must be nonnegative")
    binary = [a for a in range(3) if n.shape[a] == 2]
    if not binary:
        raise ValueError(
            f"one variable must be binary (a 2 x J x K table in some axis order), got shape {n.shape}"
        )
    perm = [binary[0]] + [a for a in range(3) if a != binary[0]]
    if min(n.shape[a] for a in perm[1:]) < 2:
        raise ValueError(f"the other two variables need at least two levels each, got shape {n.shape}")
    cell = tuple(int(c) for c in cell)
    if len(cell) != 3 or any(not 0 <= c < s for c, s in zip(cell, n.shape)):
        raise IndexError(f"cell {cell} is out of range for a table of shape {n.shape}")

    def move(a):
        a = a.transpose(perm)
        for ax, lev in enumerate(cell[x] for x in perm):
            idx = list(range(a.shape[ax]))
            idx[0], idx[lev] = lev, 0
            a = np.take(a, idx, axis=ax)
        return np.ascontiguousarray(a)

    n = move(n)
    for m in (n.sum(axis=2), n.sum(axis=1), n.sum(axis=0)):
        if (m <= 0).any():
            raise ValueError("every two-way margin of n must be positive")
    return n, (None if T is None else move(T))


def descending_primes(start=1 << 62):
    """Primes below start, in decreasing order."""
    p = start
    while True:
        p -= 1
        while not flint.fmpz(p).is_prime():
            p -= 1
        yield p


def multimodular(stream, maxp, max_failures=40):
    """Reconstruct rational coefficients from (p, key, coeffs mod p) results, primes in decreasing order.

    A result with coeffs None is an unlucky prime. The key of the first good prime fixes the expected
    shape (dimension or degree); primes whose key differs are skipped. The coefficients are combined
    by CRT and rationally reconstructed until the reconstruction is the same for three primes in a row.
    Returns (list of Fractions, number of primes used).
    """
    crt = prev = key0 = None
    mod, npr, stable, tried, failures = 1, 0, 0, 0, 0
    for p, key, co in stream:
        tried += 1
        if co is None:
            failures += 1
            if npr == 0 and failures >= max_failures:
                raise ArithmeticError(f"the computation failed modulo the first {failures} primes")
            continue
        if key0 is None:
            key0 = key
        if key == key0:
            npr += 1
            if crt is None:
                crt, mod = list(co), p
            else:
                inv = pow(mod, -1, p)
                crt = [a + mod * (((b - a) * inv) % p) for a, b in zip(crt, co)]
                mod *= p
            rec = [ratrec(c, mod) for c in crt]
            if None not in rec and rec == prev:
                stable += 1
                if stable >= 2:
                    return rec, npr
            else:
                stable = 0
            prev = rec
        if npr >= maxp or tried >= 2 * maxp + max_failures:
            break
    raise RuntimeError(f"rational reconstruction did not stabilize ({npr} primes used, {tried} tried)")

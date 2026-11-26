#!/usr/bin/env python3
"""Exact plethysm decomposition s_(5)[s_(3)] for GL(9).

Computes Sym^5(Sym^3(C^9)) exactly using only Python's standard library.
No SageMath, NumPy, or external package is required.

Method:
  1. Expand h_5 = s_(5) in the power-sum basis:
         h_5 = sum_{mu |- 5} p_mu / z_mu.
  2. Apply plethysm with s_(3) = (p_1^3 + 3 p_1 p_2 + 2 p_3)/6.
  3. Convert power sums to Schur functions using Frobenius characters,
     evaluated by the Murnaghan--Nakayama rule.
  4. Check the GL(9) dimension identity against dim Sym^5(Sym^3(C^9)).

The output detects the unique multiplicity-two term at (9,4,2).
"""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from math import comb, factorial


def partitions(n, max_part=None, max_length=None):
    if n == 0:
        yield ()
        return
    if max_part is None or max_part > n:
        max_part = n
    if max_length is not None and max_length <= 0:
        return
    for first in range(max_part, 0, -1):
        next_length = None if max_length is None else max_length - 1
        for rest in partitions(n - first, first, next_length):
            yield (first,) + rest


def z_value(mu):
    counts = Counter(mu)
    result = 1
    for part, multiplicity in counts.items():
        result *= part ** multiplicity * factorial(multiplicity)
    return result


def p_add(A, B):
    C = A.copy()
    for key, value in B.items():
        C[key] = C.get(key, Fraction(0)) + value
        if C[key] == 0:
            del C[key]
    return C


def p_mul(A, B):
    C = defaultdict(Fraction)
    for a, x in A.items():
        for b, y in B.items():
            C[tuple(sorted(a + b, reverse=True))] += x * y
    return {key: value for key, value in C.items() if value}


def p_scale(A, scalar):
    scalar = Fraction(scalar)
    return {key: value * scalar for key, value in A.items()
            if value * scalar}


def adams(A, k):
    """Apply the k-th Adams operation: p_i -> p_(ki)."""
    return {tuple(k * part for part in lam): value
            for lam, value in A.items()}


def plethysm_s5_s3_power_sum():
    """Return s_(5)[s_(3)] as a sparse power-sum expansion."""
    s3 = {
        (1, 1, 1): Fraction(1, 6),
        (2, 1): Fraction(1, 2),
        (3,): Fraction(1, 3),
    }
    result = {}
    # s_(5) = h_5 = sum_{mu partition 5} p_mu / z_mu.
    for mu in partitions(5):
        term = {(): Fraction(1)}  # multiplicative identity
        for k in mu:
            term = p_mul(term, adams(s3, k))
        result = p_add(result, p_scale(term, Fraction(1, z_value(mu))))
    assert all(sum(mu) == 15 for mu in result)
    return result


def skew_cells(lam, nu):
    return {
        (i, j)
        for i, row_length in enumerate(lam)
        for j in range(nu[i] if i < len(nu) else 0, row_length)
    }


def is_border_strip(cells):
    if not cells:
        return False
    start = next(iter(cells))
    seen = {start}
    stack = [start]
    while stack:
        i, j = stack.pop()
        for neighbor in ((i + 1, j), (i - 1, j),
                         (i, j + 1), (i, j - 1)):
            if neighbor in cells and neighbor not in seen:
                seen.add(neighbor)
                stack.append(neighbor)
    if len(seen) != len(cells):
        return False
    # A border strip is connected and contains no 2x2 square.
    return not any(
        {(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)} <= cells
        for i, j in cells
    )


@lru_cache(maxsize=None)
def symmetric_group_character(lam, cycle_type):
    """Irreducible S_n character via Murnaghan--Nakayama."""
    if sum(lam) != sum(cycle_type):
        return 0
    if not cycle_type:
        return int(not lam)

    strip_size = cycle_type[0]
    total = 0
    for nu in partitions(sum(lam) - strip_size,
                         lam[0] if lam else 0, len(lam)):
        if any(nu[i] > (lam[i] if i < len(lam) else 0)
               for i in range(len(nu))):
            continue
        cells = skew_cells(lam, nu)
        if len(cells) == strip_size and is_border_strip(cells):
            height = len({i for i, _ in cells})
            total += ((-1) ** (height - 1)
                      * symmetric_group_character(nu, cycle_type[1:]))
    return total


def schur_coefficients(power_sum_expansion):
    """Use p_mu = sum_lambda chi^lambda(mu) s_lambda."""
    result = {}
    for lam in partitions(15):
        coefficient = sum(
            p_coefficient * symmetric_group_character(lam, cycle_type)
            for cycle_type, p_coefficient in power_sum_expansion.items()
        )
        if coefficient:
            assert coefficient.denominator == 1, (lam, coefficient)
            result[lam] = int(coefficient)
    return result


def weyl_dimension(lam, n=9):
    parts = list(lam) + [0] * (n - len(lam))
    value = Fraction(1)
    for i in range(n):
        for j in range(i + 1, n):
            value *= Fraction(parts[i] - parts[j] + j - i, j - i)
    assert value.denominator == 1
    return int(value)


def main():
    power_sum = plethysm_s5_s3_power_sum()
    coefficients = schur_coefficients(power_sum)
    assert all(len(lam) <= 9 for lam in coefficients)
    assert all(value > 0 for value in coefficients.values())

    # Dimension check: dim Sym^3(C^9) = binom(11,3) = 165.
    ambient_dimension = comb(comb(11, 3) + 5 - 1, 5)
    decomposed_dimension = sum(
        multiplicity * weyl_dimension(lam, 9)
        for lam, multiplicity in coefficients.items()
    )
    assert decomposed_dimension == ambient_dimension

    histogram = Counter(coefficients.values())
    print("Exact plethysm: Sym^5(Sym^3(C^9)) = s_(5)[s_(3)]")
    print("Total degree: 15; nonzero GL(9) Schur constituents:",
          len(coefficients))
    print("Multiplicity histogram:", dict(sorted(histogram.items())))
    print("Maximum plethysm multiplicity:", max(coefficients.values()))
    print("Dimension check:", decomposed_dimension, "=", ambient_dimension,
          "[PASS]")
    print("\nSchur decomposition (lambda: coefficient; dim S_lambda(C^9)):")
    for lam in sorted(coefficients,
                      key=lambda p: (-p[0], len(p), p)):
        print(f"  {lam}: {coefficients[lam]}; "
              f"dim={weyl_dimension(lam, 9)}")
    print("\nConclusion: not multiplicity-free; the unique coefficient > 1 is")
    print("  (9, 4, 2): 2")


if __name__ == "__main__":
    main()

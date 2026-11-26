#!/usr/bin/env python3
"""Exact Schur-Weyl projection test for det_3^otimes3.

Uses only Python's standard library.  It computes the squared norm of the
S_9-central-isotypic projection of the normalized tensor representing
(det_3)^{odot 3} in Sym^3(Sym^3(C^9)^*).

A positive projection norm means that the corresponding Schur module occurs
in degree 3 of the coordinate ring of the GL(9)-orbit closure of det_3.
"""
from itertools import permutations, product
from collections import Counter
from functools import lru_cache
from fractions import Fraction
from math import factorial

N = 9
LAMBDAS = [(9,), (7, 2), (6, 3), (5, 2, 2), (4, 4, 1)]


def sign_of_permutation(p):
    inv = sum(p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p)))
    return -1 if inv % 2 else 1


def compose(p, q):
    """Composition p after q, with permutations as tuples of images."""
    return tuple(p[q[i]] for i in range(N))


def cycle_type(p):
    seen = [False] * N
    parts = []
    for i in range(N):
        if not seen[i]:
            j, length = i, 0
            while not seen[j]:
                seen[j] = True
                length += 1
                j = p[j]
            parts.append(length)
    return tuple(sorted(parts, reverse=True))


def cubic_tensor_support(kind):
    """Unnormalized support/signs of the polarized cubic tensor.

    kind="det": coefficient is sign(row-order)*sign(column-order).
    kind="perm": coefficient is +1.
    In either case, the normalized one-block tensor has an additional
    factor 1/6; the normalized 9-tensor therefore has factor 1/216.
    """
    block_terms = []
    for rows in permutations(range(3)):
        for cols in permutations(range(3)):
            cells = tuple(3 * rows[k] + cols[k] for k in range(3))
            coeff = (sign_of_permutation(rows) * sign_of_permutation(cols)
                     if kind == "det" else 1)
            block_terms.append((cells, coeff))

    tensor = {}
    for (a, ca), (b, cb), (c, cc) in product(block_terms, repeat=3):
        tensor[a + b + c] = ca * cb * cc
    assert len(tensor) == 36**3 == 46656
    return tensor


def wreath_generators():
    """Generators for K = S_3 wr S_3 acting on 3 consecutive blocks."""
    gens = []
    # Adjacent transpositions within each of the three blocks.
    for block in range(3):
        for a, b in ((0, 1), (1, 2)):
            p = list(range(N))
            i, j = 3 * block + a, 3 * block + b
            p[i], p[j] = p[j], p[i]
            gens.append(tuple(p))
    # Adjacent swaps of the three blocks.
    for block in (0, 1):
        p = list(range(N))
        for k in range(3):
            i, j = 3 * block + k, 3 * (block + 1) + k
            p[i], p[j] = p[j], p[i]
        gens.append(tuple(p))
    return gens


def double_cosets_and_overlaps(tensor):
    """Enumerate K\S_9/K via left/right multiplication by K generators."""
    gens = wreath_generators()
    unseen = set(permutations(range(N)))
    data = []

    while unseen:
        rep = next(iter(unseen))
        stack = [rep]
        orbit = {rep}
        unseen.remove(rep)
        cycle_counts = Counter()

        while stack:
            g = stack.pop()
            cycle_counts[cycle_type(g)] += 1
            for h in gens:
                for ng in (compose(h, g), compose(g, h)):
                    if ng in unseen:
                        unseen.remove(ng)
                        orbit.add(ng)
                        stack.append(ng)

        # <t, rep.t>; t has coefficients signs/6^3.
        raw_overlap = 0
        for indices, coeff in tensor.items():
            moved = [None] * N
            for i in range(N):
                moved[rep[i]] = indices[i]
            raw_overlap += coeff * tensor.get(tuple(moved), 0)

        data.append((len(orbit), cycle_counts, raw_overlap))

    assert sum(size for size, _, _ in data) == factorial(N)
    assert sorted(size for size, _, _ in data) == [1296, 34992, 46656, 69984, 209952]
    return data


def partitions(n, maxpart=None, maxlen=None):
    if n == 0:
        yield ()
        return
    if maxpart is None or maxpart > n:
        maxpart = n
    if maxlen is not None and maxlen <= 0:
        return
    for first in range(maxpart, 0, -1):
        new_maxlen = None if maxlen is None else maxlen - 1
        for rest in partitions(n - first, first, new_maxlen):
            yield (first,) + rest


def is_subpartition(nu, lam):
    return len(nu) <= len(lam) and all(nu[i] <= lam[i] for i in range(len(nu)))


def skew_cells(lam, nu):
    cells = set()
    for i, row_length in enumerate(lam):
        inner = nu[i] if i < len(nu) else 0
        for j in range(inner, row_length):
            cells.add((i, j))
    return cells


def is_border_strip(cells):
    if not cells:
        return False
    start = next(iter(cells))
    seen = {start}
    stack = [start]
    while stack:
        i, j = stack.pop()
        for neighbor in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if neighbor in cells and neighbor not in seen:
                seen.add(neighbor)
                stack.append(neighbor)
    if len(seen) != len(cells):
        return False
    for i, j in cells:
        square = {(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)}
        if square <= cells:
            return False
    return True


def border_strip_height(cells):
    return len({i for i, _ in cells})


@lru_cache(None)
def symmetric_group_character(lam, cycle_type_mu):
    """Murnaghan-Nakayama character recursion."""
    if sum(lam) != sum(cycle_type_mu):
        return 0
    if not cycle_type_mu:
        return 1 if not lam else 0

    k, rest = cycle_type_mu[0], cycle_type_mu[1:]
    total = 0
    for nu in partitions(sum(lam) - k, maxpart=(lam[0] if lam else 0), maxlen=len(lam)):
        if not is_subpartition(nu, lam):
            continue
        cells = skew_cells(lam, nu)
        if len(cells) == k and is_border_strip(cells):
            total += (-1) ** (border_strip_height(cells) - 1) * symmetric_group_character(nu, rest)
    return total


def central_projection_norms(double_coset_data):
    """Compute ||e_lambda t||^2 for the five occurring Schur modules."""
    results = {}
    for lam in LAMBDAS:
        character_weighted_overlap = 0
        for size, cycle_counts, raw_overlap in double_coset_data:
            character_sum = sum(
                count * symmetric_group_character(lam, ctype)
                for ctype, count in cycle_counts.items()
            )
            character_weighted_overlap += raw_overlap * character_sum

        specht_dimension = symmetric_group_character(lam, (1,) * N)
        # t has an additional factor 1/6^3 = 1/216 in each coefficient.
        norm_sq = Fraction(
            specht_dimension * character_weighted_overlap,
            factorial(N) * 216**2,
        )
        results[lam] = (specht_dimension, character_weighted_overlap, norm_sq)
    return results


def main():
    all_results = {}
    for kind, label in (("perm", "Permanent"), ("det", "Determinant")):
        tensor = cubic_tensor_support(kind)
        dcosets = double_cosets_and_overlaps(tensor)
        print(f"\n{label}: K\\S_9/K double-coset data")
        for size, _, overlap in sorted(dcosets):
            print(f"  size={size:6d}, raw_overlap={overlap:6d}, "
                  f"normalized_overlap={Fraction(overlap, 216**2)}")

        results = central_projection_norms(dcosets)
        all_results[kind] = results
        print(f"{label}: Schur projection results")
        for lam in LAMBDAS:
            specht_dim, weighted_sum, norm_sq = results[lam]
            print(f"  {lam}: dim[lambda]={specht_dim}, "
                  f"weighted_sum={weighted_sum}, ||e_lambda t||^2={norm_sq}")

        total = sum(item[2] for item in results.values())
        assert total == 1
        assert all(item[2] > 0 for item in results.values())
        print(f"  Sum of squared projection norms = {total}")

    print("\nComparison of degree-3 coordinate-ring multiplicities:")
    for lam in LAMBDAS:
        gamma = int(all_results["perm"][lam][2] > 0)
        delta = int(all_results["det"][lam][2] > 0)
        print(f"  {lam}: gamma={gamma}, delta={delta}")
        assert gamma == delta == 1
    print("No multiplicity obstruction occurs among these five candidates.")


if __name__ == "__main__":
    main()

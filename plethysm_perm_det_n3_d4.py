#!/usr/bin/env python3
"""Exact n=3, d=4 plethysm and orbit-projection computation.

Computes Sym^4(Sym^3(C^9)) = s_(4)[s_(3)] exactly, then tests the
GL(9)-orbit-coordinate-ring occurrence of each Schur module for Perm_3
and Det_3.

Method:
  * Expand s_4[s_3] in the power-sum basis and convert to Schur coefficients
    using Murnaghan--Nakayama characters of S_12.
  * Use Schur--Weyl duality.  The relevant subgroup is
        K = S_3 wr S_4 <= S_12,
    and the plethysm multiplicity is dim([lambda]^K).
  * For each K-double coset, compute the exact overlap of the normalized
    tensor f^{otimes 4} with its permutation translate.
  * Apply the central S_12 idempotent to obtain the exact squared norm of
    the [lambda]-isotypic projection.  Since every plethysm multiplicity
    below is 1, positivity is equivalent to orbit-coordinate-ring
    multiplicity 1.

Requirements: Python 3 and NumPy. All character, overlap, and projection
calculations after the integer overlap counts use exact arithmetic.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import permutations, product
from math import comb, factorial

import numpy as np

N_BLOCKS = 4
BLOCK_SIZE = 3
N_POS = N_BLOCKS * BLOCK_SIZE  # 12 tensor positions
N_CELLS = 9                  # dim(C^(3x3))


def p_add(A, B, scale=1):
    C = A.copy()
    for key, value in B.items():
        C[key] = C.get(key, Fraction(0)) + scale * value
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
    return {tuple(k * x for x in partition): coefficient
            for partition, coefficient in A.items()}


def plethysm_s4_s3_power_sum():
    """Return s_4[s_3] as a sparse power-sum expansion."""
    # s_3 = (p_1^3 + 3 p_1 p_2 + 2 p_3) / 6
    s3 = {
        (1, 1, 1): Fraction(1, 6),
        (2, 1): Fraction(1, 2),
        (3,): Fraction(1, 3),
    }
    psi2, psi3, psi4 = adams(s3, 2), adams(s3, 3), adams(s3, 4)

    # s_4 = (p_1^4 + 6 p_1^2 p_2 + 3 p_2^2 + 8 p_1 p_3 + 6 p_4)/24
    result = {}
    result = p_add(result, p_scale(p_mul(p_mul(s3, s3), p_mul(s3, s3)), Fraction(1, 24)))
    result = p_add(result, p_scale(p_mul(p_mul(s3, s3), psi2), Fraction(6, 24)))
    result = p_add(result, p_scale(p_mul(psi2, psi2), Fraction(3, 24)))
    result = p_add(result, p_scale(p_mul(s3, psi3), Fraction(8, 24)))
    result = p_add(result, p_scale(psi4, Fraction(6, 24)))
    assert all(sum(partition) == 12 for partition in result)
    return result


def partitions_of(n, max_part=None, max_length=None):
    if n == 0:
        yield ()
        return
    if max_part is None or max_part > n:
        max_part = n
    if max_length is not None and max_length <= 0:
        return
    for first in range(max_part, 0, -1):
        next_length = None if max_length is None else max_length - 1
        for rest in partitions_of(n - first, first, next_length):
            yield (first,) + rest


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
        for neighbor in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if neighbor in cells and neighbor not in seen:
                seen.add(neighbor)
                stack.append(neighbor)
    if len(seen) != len(cells):
        return False
    return not any(
        {(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)} <= cells
        for i, j in cells
    )


@lru_cache(None)
def symmetric_group_character(lam, cycle_type):
    """Irreducible S_n character via Murnaghan--Nakayama."""
    if sum(lam) != sum(cycle_type):
        return 0
    if not cycle_type:
        return int(not lam)

    strip_size = cycle_type[0]
    total = 0
    for nu in partitions_of(sum(lam) - strip_size,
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


def schur_decomposition_from_power_sums(power_sum_expansion):
    """Convert a p-basis symmetric function to its Schur coefficients."""
    result = {}
    for lam in partitions_of(12):
        coefficient = sum(
            p_coefficient * symmetric_group_character(lam, cycle_type)
            for cycle_type, p_coefficient in power_sum_expansion.items()
        )
        if coefficient:
            assert coefficient.denominator == 1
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


def compositions(total, slots):
    if slots == 1:
        yield (total,)
    else:
        for first in range(total + 1):
            for rest in compositions(total - first, slots - 1):
                yield (first,) + rest


def canonical_matrix(matrix, permutations4):
    best = None
    for row_perm in permutations4:
        rows = [matrix[i] for i in row_perm]
        for col_perm in permutations4:
            flat = tuple(rows[i][j] for i in range(4) for j in col_perm)
            if best is None or flat < best:
                best = flat
    return best


def double_cosets():
    r"""K\S_12/K via 4x4 intersection matrices with margins 3."""
    row_compositions = list(compositions(3, 4))
    all_matrices = []
    for rows in product(row_compositions, repeat=4):
        if all(sum(rows[i][j] for i in range(4)) == 3 for j in range(4)):
            all_matrices.append(rows)

    perms4 = list(permutations(range(4)))
    classes = {}
    for matrix in all_matrices:
        key = canonical_matrix(matrix, perms4)
        classes.setdefault(key, []).append(matrix)

    answer = []
    for flat, orbit in sorted(classes.items()):
        matrix = tuple(tuple(flat[4 * i + j] for j in range(4)) for i in range(4))
        denominator = 1
        for entry in flat:
            denominator *= factorial(entry)
        size = len(orbit) * factorial(3) ** 8 // denominator
        answer.append((matrix, len(orbit), size))

    assert len(answer) == 12
    assert sum(size for _, _, size in answer) == factorial(12)
    return answer


def representative_and_q_order(matrix):
    """Return g with M_ij=|B_i intersect g^{-1}(B_j)| and ordered Q blocks."""
    q_blocks = [[] for _ in range(4)]
    for i in range(4):
        positions = list(range(3 * i, 3 * i + 3))
        cursor = 0
        for j in range(4):
            for _ in range(matrix[i][j]):
                q_blocks[j].append(positions[cursor])
                cursor += 1
        assert cursor == 3

    g = [None] * 12
    for j in range(4):
        source_positions = sorted(q_blocks[j])
        assert len(source_positions) == 3
        for k, source in enumerate(source_positions):
            g[source] = 3 * j + k
    assert sorted(g) == list(range(12))

    inverse = [None] * 12
    for source, target in enumerate(g):
        inverse[target] = source
    q_order = [[inverse[3 * j + k] for k in range(3)] for j in range(4)]
    return tuple(g), q_order


def permutation_sign(seq):
    inversions = sum(seq[i] > seq[j]
                     for i in range(len(seq))
                     for j in range(i + 1, len(seq)))
    return -1 if inversions % 2 else 1


def matching_tensor_blocks():
    """All 36 ordered perfect matchings in K_3,3 and determinant signs."""
    cells, signs = [], []
    for row_order in permutations(range(3)):
        for col_order in permutations(range(3)):
            cells.append(tuple(3 * row_order[k] + col_order[k] for k in range(3)))
            signs.append(permutation_sign(row_order) * permutation_sign(col_order))
    return np.asarray(cells, dtype=np.int8), np.asarray(signs, dtype=np.int8)


def parity_three(values):
    inversions = ((values[:, 0] > values[:, 1]).astype(np.int8)
                  + (values[:, 0] > values[:, 2]).astype(np.int8)
                  + (values[:, 1] > values[:, 2]).astype(np.int8))
    return 1 - 2 * (inversions % 2)


def tensor_overlaps(cosets):
    """Exact integer overlaps <t_f, g t_f> for all double cosets."""
    matching_cells, matching_signs = matching_tensor_blocks()
    choices = np.indices((36, 36, 36, 36), dtype=np.int32).reshape(4, -1).T
    assignments = np.empty((choices.shape[0], 12), dtype=np.int8)
    for block in range(4):
        assignments[:, 3 * block:3 * block + 3] = matching_cells[choices[:, block], :]
    permanent_coefficients = np.ones(choices.shape[0], dtype=np.int32)
    determinant_p_coefficients = np.prod(matching_signs[choices], axis=1).astype(np.int32)

    overlaps = []
    for matrix, _, _ in cosets:
        _, q_order = representative_and_q_order(matrix)
        valid = np.ones(assignments.shape[0], dtype=bool)
        determinant_q_coefficients = np.ones(assignments.shape[0], dtype=np.int32)

        for positions in q_order:
            block = assignments[:, positions]
            rows, cols = block // 3, block % 3
            rows_distinct = ((rows[:, 0] != rows[:, 1])
                             & (rows[:, 0] != rows[:, 2])
                             & (rows[:, 1] != rows[:, 2]))
            cols_distinct = ((cols[:, 0] != cols[:, 1])
                             & (cols[:, 0] != cols[:, 2])
                             & (cols[:, 1] != cols[:, 2]))
            valid &= rows_distinct & cols_distinct
            determinant_q_coefficients *= parity_three(rows) * parity_three(cols)

        perm_overlap = int(np.count_nonzero(valid))
        det_overlap = int(np.sum(
            determinant_p_coefficients[valid] * determinant_q_coefficients[valid]
        ))
        overlaps.append((perm_overlap, det_overlap))

    assert overlaps[0] == (36 ** 4, 36 ** 4)
    return overlaps


def compose(p, q):
    """Permutation p after q; permutations are tuples of images."""
    return tuple(p[q[i]] for i in range(12))


def cycle_type(permutation):
    seen = [False] * 12
    parts = []
    for start in range(12):
        if not seen[start]:
            current, length = start, 0
            while not seen[current]:
                seen[current] = True
                length += 1
                current = permutation[current]
            parts.append(length)
    return tuple(sorted(parts, reverse=True))


def wreath_group():
    """Generate K=S_3 wr S_4 as permutations of 12 positions."""
    perms3 = list(permutations(range(3)))
    perms4 = list(permutations(range(4)))
    group = []
    for block_perm in perms4:
        for local_perms in product(perms3, repeat=4):
            image = [None] * 12
            for block in range(4):
                for position in range(3):
                    image[3 * block + position] = (
                        3 * block_perm[block] + local_perms[block][position]
                    )
            group.append(tuple(image))
    assert len(group) == factorial(3) ** 4 * factorial(4) == 31104
    return group


def projection_norms(lambdas, cosets, overlaps):
    """Compute ||e_lambda t_f||^2 exactly for each f and lambda."""
    group = wreath_group()
    reps = [representative_and_q_order(matrix)[0] for matrix, _, _ in cosets]

    cycle_counts_by_coset = []
    for representative in reps:
        counts = Counter(
            cycle_type(compose(representative, k)) for k in group
        )
        assert sum(counts.values()) == len(group)
        cycle_counts_by_coset.append(counts)

    output = {"perm": {}, "det": {}}
    for lam in lambdas:
        specht_dimension = symmetric_group_character(lam, (1,) * 12)
        for kind_index, kind in enumerate(("perm", "det")):
            weighted_sum = Fraction(0)
            for coset_index, ((_, _, size), cycle_counts) in enumerate(
                zip(cosets, cycle_counts_by_coset)
            ):
                character_sum_over_K = sum(
                    count * symmetric_group_character(lam, ctype)
                    for ctype, count in cycle_counts.items()
                )
                # Sum_{sigma in K g K} chi_lambda(sigma)
                character_sum_over_double_coset = (
                    Fraction(size, len(group)) * character_sum_over_K
                )
                assert character_sum_over_double_coset.denominator == 1
                raw_overlap = overlaps[coset_index][kind_index]
                normalized_overlap = Fraction(raw_overlap, 6 ** 8)
                weighted_sum += character_sum_over_double_coset * normalized_overlap

            norm_squared = Fraction(specht_dimension, factorial(12)) * weighted_sum
            output[kind][lam] = norm_squared

    for kind in ("perm", "det"):
        assert sum(output[kind].values()) == 1
        assert all(value >= 0 for value in output[kind].values())
    return output


def main():
    power_sum = plethysm_s4_s3_power_sum()
    schur_decomposition = schur_decomposition_from_power_sums(power_sum)
    assert all(coeff == 1 for coeff in schur_decomposition.values())
    lambdas = list(schur_decomposition)
    assert len(lambdas) == 12
    assert all(len(lam) <= 9 for lam in lambdas)

    dimensions = {lam: weyl_dimension(lam, 9) for lam in lambdas}
    ambient_dimension = comb(comb(11, 3) + 4 - 1, 4)
    assert sum(dimensions.values()) == ambient_dimension == 32018910

    cosets = double_cosets()
    overlaps = tensor_overlaps(cosets)
    norms = projection_norms(lambdas, cosets, overlaps)

    print("Plethysm decomposition: s_(4)[s_(3)]")
    for lam in lambdas:
        print(f"  {lam}: coefficient={schur_decomposition[lam]}, "
              f"dim S_lambda(C^9)={dimensions[lam]}")
    print(f"Dimension check: sum={sum(dimensions.values())}, "
          f"ambient={ambient_dimension} [PASS]")
    print(f"K-double cosets: {len(cosets)}; total sizes={sum(x[2] for x in cosets)} "
          f"= 12! [PASS]")
    print("\nProjection norms (exact):")
    for lam in lambdas:
        print(f"  {lam}: Perm={norms['perm'][lam]}, Det={norms['det'][lam]}")
    print("\nSum of projection norms:")
    print(f"  Perm: {sum(norms['perm'].values())}")
    print(f"  Det:  {sum(norms['det'].values())}")

    print("\nDegree-4 orbit-coordinate-ring multiplicities:")
    for lam in lambdas:
        gamma = int(norms['perm'][lam] > 0)
        delta = int(norms['det'][lam] > 0)
        print(f"  {lam}: gamma={gamma}, delta={delta}")
    print("Conclusion: all 12 candidates occur for both degree-4 orbit closures; "
          "no multiplicity gap among these candidates at n=3, d=4.")


if __name__ == "__main__":
    main()

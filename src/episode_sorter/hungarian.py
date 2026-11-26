"""Pure-Python Jonker-Volgenant / Kuhn-Munkres linear sum assignment solver.

Solves the rectangular minimum-cost bipartite assignment problem in O(n^2 * m)
without requiring scipy or numpy (~47 MB RAM savings at server startup).
"""

from typing import Sequence


def linear_sum_assignment(cost_matrix: Sequence[Sequence[float]]) -> tuple[list[int], list[int]]:
    """Find minimum-cost 1-to-1 row-to-column assignment for a rectangular matrix.

    Handles both tall (n_rows > n_cols) and wide (n_rows <= n_cols) matrices,
    matching `scipy.optimize.linear_sum_assignment` semantics.

    Returns:
        (row_indices, col_indices) sorted by row_indices.
    """
    n_rows = len(cost_matrix)
    if n_rows == 0:
        return [], []
    n_cols = len(cost_matrix[0])
    if n_cols == 0:
        return [], []

    transposed = False
    if n_rows > n_cols:
        # Transpose so rows <= cols
        transposed = True
        matrix = [[float(cost_matrix[r][c]) for r in range(n_rows)] for c in range(n_cols)]
        n_rows, n_cols = n_cols, n_rows
    else:
        matrix = [[float(cost_matrix[r][c]) for c in range(n_cols)] for r in range(n_rows)]

    # 1-indexed arrays for classic O(n^2 * m) Dijkstra-based Hungarian / JV algorithm
    inf = float("inf")
    u = [0.0] * (n_rows + 1)
    v = [0.0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        row_i = matrix[i - 1]

        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            row_i0 = matrix[i0 - 1]
            u_i0 = u[i0]

            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u_i0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j

            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta

            j0 = j1
            if p[j0] == 0:
                break

        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    # Extract assignments: p[j] = 1-indexed row assigned to 1-indexed col j
    pairs: list[tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            r_idx = p[j] - 1
            c_idx = j - 1
            if transposed:
                pairs.append((c_idx, r_idx))
            else:
                pairs.append((r_idx, c_idx))

    pairs.sort(key=lambda x: x[0])
    return [r for r, _ in pairs], [c for _, c in pairs]

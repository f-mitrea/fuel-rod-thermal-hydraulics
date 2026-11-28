import numpy as np
from numba import njit, prange


@njit(parallel=True)
def build_poisson_matrix(dr, dz, r_f, r_c, nr, nz):
    n = nr * nz
    A = np.zeros((n, n))

    for j in prange(1, nz + 1):
        for i in range(1, nr + 1):

            p = (j - 1) * nr + (i - 1)

            coeff_right = r_f[i] / (r_c[i] * dr**2) if i < nr else 0.0
            coeff_left = r_f[i - 1] / (r_c[i] * dr**2) if i > 1 else 0.0
            coeff_top = 1 / dz**2 if j < nz else 0.0
            coeff_bottom = 1 / dz**2 if j > 1 else 0.0
            coeff_centre = coeff_right + coeff_left + coeff_top + coeff_bottom

            A[p, p] = - coeff_centre
            if i < nr:
                A[p, p + 1] = coeff_right
            if i > 1:
                A[p, p - 1] = coeff_left
            if j < nz:
                A[p, p + nr] = coeff_top
            if j > 1:
                A[p, p - nr] = coeff_bottom

    return A


@njit(parallel=True)
def build_poisson_rhs(div_v, nr, nz):
    B = np.zeros(nr * nz)

    for j in prange(1, nz + 1):
        for i in range(1, nr + 1):
            p = (j - 1) * nr + (i - 1)
            B[p] = - div_v[i, j]

    return B


@njit
def gauss_seidel_sweep(X, A, B, nr, nz):
    max_change = 0.0

    for j in range(1, nz + 1):
        for i in range(1, nr + 1):

            p = (j - 1) * nr + (i - 1)

            sum_neighbours = 0.0
            if i < nr:
                sum_neighbours += A[p, p + 1] * X[p + 1]
            if i > 1:
                sum_neighbours += A[p, p - 1] * X[p - 1]
            if j < nz:
                sum_neighbours += A[p, p + nr] * X[p + nr]
            if j > 1:
                sum_neighbours += A[p, p - nr] * X[p - nr]

            X_new = (B[p] - sum_neighbours) / A[p, p]
            max_change = max(max_change, abs(X_new - X[p]))
            X[p] = X_new

    return X, max_change


@njit
def solve_poisson_gauss_seidel(X, div_v, A, nr, nz, tol, max_iter):
    B = build_poisson_rhs(div_v, nr, nz)
    X = X.copy()
    k = 0

    for k in range(1, max_iter + 1):
        X, max_change = gauss_seidel_sweep(X, A, B, nr, nz)

        if max_change < tol:
            break

    return X, k


@njit(parallel=True)
def vector_to_phi(X, nr, nz):
    phi = np.zeros((nr + 2, nz + 2))

    for j in prange(1, nz + 1):
        for i in range(1, nr + 1):
            p = (j - 1) * nr + (i - 1)
            phi[i, j] = X[p]

    return phi
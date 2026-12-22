"""Numba-compiled power flow kernels.

All kernels expect the internal node order of `fastpf.process_grid` (main
slack first, then additional slacks, then load nodes) and C-contiguous
complex128 arrays. A scenario did not converge if its iteration count is
larger than `max_iters`. Each scenario starts from the solution of the
previous one.
"""

import numba
import numpy as np

_jit = numba.njit(cache=True, nogil=True)


@_jit
def ybusjacobi(Y, U0, S, numslacks, eps_s_VA, max_iters):
    """Y: Y_ident, S: loads with zeros in the first `numslacks` columns."""
    U = U0.copy()
    diagY = np.diag(Y).copy()
    U_all = np.zeros((S.shape[0], U.shape[0]), dtype=np.complex128)
    iters_all = np.zeros(S.shape[0], dtype=np.int64)
    for i in range(S.shape[0]):
        iters = 0
        s = S[i, :]
        while True:
            IR = Y @ U - np.conj(s / U)
            IR[:numslacks] = 0
            if np.max(np.abs(U * np.conj(IR))) < eps_s_VA or iters > max_iters:
                break
            U -= IR / diagY
            iters += 1
        U_all[i, :] = U
        iters_all[i] = iters
        if iters > max_iters:
            U = U0.copy()
    return U_all, iters_all


@_jit
def ybusgaussseidel(Y, U0, S, numslacks, acc_factor, eps_s_VA, max_iters):
    """Y: Y_ident, S: loads with zeros in the first `numslacks` columns."""
    U = U0.copy()
    diagY = np.diag(Y).copy()
    U_all = np.zeros((S.shape[0], U.shape[0]), dtype=np.complex128)
    iters_all = np.zeros(S.shape[0], dtype=np.int64)
    for i in range(S.shape[0]):
        s = S[i, :]
        iters = 0
        while True:
            for j in range(numslacks, Y.shape[0]):
                U[j] -= acc_factor * ((Y[j, :] @ U) - np.conj(s[j] / U[j])) / diagY[j]
            SR = U * np.conj(Y @ U) - s
            SR[:numslacks] = 0
            if np.max(np.abs(SR)) < eps_s_VA or iters > max_iters:
                break
            iters += 1
        U_all[i, :] = U
        iters_all[i] = iters
        if iters > max_iters:
            U = U0.copy()
    return U_all, iters_all


@_jit
def ybusnewton(Y, S_all, U0, m, eps_s_VA, max_iters):
    """Y: full admittance matrix, m: number of additional slacks (rows 1..m)."""
    U = U0.copy()
    n = U.shape[0] - 1

    S_red = S_all[:, 1:]
    U_abs = np.abs(U[1:])
    phi = np.angle(U[1:])

    U_all = np.zeros((S_all.shape[0], U.shape[0]), dtype=np.complex128)
    iters_all = np.zeros(S_all.shape[0], dtype=np.int64)
    J = np.zeros((n * 2, n * 2), dtype=np.float64)
    Yredconj = np.conj(Y[1:, 1:])

    for j in range(S_all.shape[0]):
        iters = 0
        s = S_red[j, :]

        while iters <= max_iters:
            U[1:] = U_abs * np.exp(1j * phi)
            Ibus = Y @ U
            Smismatch = U[1:] * np.conj(Ibus[1:]) - s
            dPQ = np.hstack((Smismatch.real, Smismatch.imag))
            for i in range(m):
                dPQ[i] = 0
                dPQ[i + n] = 0
            if np.max(np.abs(dPQ)) < eps_s_VA:
                break

            diagIconj = np.diag(np.conj(Ibus[1:]))
            diagUred = np.diag(U[1:])
            Jphi = 1j * diagUred @ (diagIconj - np.conj(diagUred) @ Yredconj)
            JU = diagIconj + diagUred @ Yredconj

            J[:n, :n] = np.real(Jphi)
            J[n:, :n] = np.imag(Jphi)
            J[:n, n:] = np.real(JU)
            J[n:, n:] = np.imag(JU)

            for i in range(m):
                J[i, :] = 0
                J[i, i] = 1
                J[i + n, :] = 0
                J[i + n, i + n] = 1

            dx = np.linalg.solve(-J, dPQ)
            phi += dx[:n]
            U_abs += dx[n:]

            iters += 1

        U_all[j] = U
        iters_all[j] = iters
        if iters > max_iters:
            U_abs = np.abs(U0[1:])
            phi = np.angle(U0[1:])

    return U_all, iters_all


@_jit
def zbusjacobi(Zred, S_all, slack_voltage, eps_s_VA, max_iters):
    """Zred: inverse of Yred, S_all: loads without the slack column."""
    number_of_nodes = S_all.shape[1]
    number_of_scenarios = S_all.shape[0]
    iters_all = np.zeros(number_of_scenarios, dtype=np.int64)
    U_all = np.zeros((number_of_scenarios, number_of_nodes + 1), dtype=np.complex128)
    U_all[:, 0] = slack_voltage
    U = np.ones(number_of_nodes, dtype=np.complex128) * slack_voltage

    for i in range(number_of_scenarios):
        s = S_all[i, :]
        iters = 0
        while True:
            Ibus = np.conj(s / U)
            U = Zred @ Ibus + slack_voltage
            iters += 1
            if np.max(np.abs(s - U * np.conj(Ibus))) < eps_s_VA or iters > max_iters:
                break

        U_all[i, 1:] = U
        iters_all[i] = iters
        if iters > max_iters:
            U = np.ones(number_of_nodes, dtype=np.complex128) * slack_voltage

    return U_all, iters_all


@_jit
def zbusjacobi_mslacks(
    Zred, S_all, slack_voltage, U_additional_slacks, eps_s_VA, eps_u_slack_V, max_iters
):
    """Like zbusjacobi, with the additional slacks in the first columns of S_all."""
    m = U_additional_slacks.shape[0]
    number_of_nodes = S_all.shape[1]
    number_of_scenarios = S_all.shape[0]
    iters_all = np.zeros(number_of_scenarios, dtype=np.int64)
    U_all = np.zeros((number_of_scenarios, number_of_nodes + 1), dtype=np.complex128)
    U_all[:, 0] = slack_voltage
    U = np.ones(number_of_nodes, dtype=np.complex128) * slack_voltage
    U[:m] = U_additional_slacks
    Z_slacks = np.ascontiguousarray(Zred[:m, :m])
    Z_slacks_to_loads = np.ascontiguousarray(Zred[:m, m:])

    for i in range(number_of_scenarios):
        s = S_all[i, :].copy()
        iters = 0
        while True:
            Ibus = np.conj(s / U)
            Ibus[:m] = np.linalg.solve(
                Z_slacks,
                U_additional_slacks - slack_voltage - Z_slacks_to_loads @ Ibus[m:],
            )
            U = Zred @ Ibus + slack_voltage
            iters += 1
            s[:m] = U[:m] * np.conj(Ibus[:m])
            if (
                np.max(np.abs(s - U * np.conj(Ibus))) < eps_s_VA
                and np.max(np.abs(U[:m] - U_additional_slacks)) < eps_u_slack_V
            ) or iters > max_iters:
                break
        U_all[i, 1:] = U
        iters_all[i] = iters
        if iters > max_iters:
            U = np.ones(number_of_nodes, dtype=np.complex128) * slack_voltage
            U[:m] = U_additional_slacks

    return U_all, iters_all

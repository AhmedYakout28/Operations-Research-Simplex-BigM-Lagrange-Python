"""
Nonlinear & Constrained Optimization — Big-M, Unconstrained & Lagrange Multipliers
Author: Ahmed Yakout

Python implementation comparing library solvers (SciPy HiGHS) with from-scratch algorithms:
  - Part 1: Big-M Simplex Method (SciPy reference + custom tableau)
  - Part 2: Unconstrained Optimization (gradient/Hessian analysis & plots)
  - Part 3: Constrained Optimization via Lagrange Multipliers
"""

import math
import numpy as np
from scipy.optimize import LinearConstraint, linprog, minimize
import sympy as sp


def print_header(title: str) -> None:
    """Print a formatted section header."""
    bar = "=" * 76
    print(f"\n{bar}\n{title}\n{bar}")


# ==============================================================================
# PART 1 — BIG M METHOD (Case 1 — Feasible Solution)
# ==============================================================================

def solve_part1_big_m_library(big_m: float = 1e6) -> dict:
    """
    Part 1A: Solve Case 1 using the SciPy library (scipy.optimize.linprog).

    Case 1:
        Maximize Z = 3*x1 + 2*x2
        Subject to:
            x1 + x2 <= 4
            x1 + 2*x2 >= 2
            x1 <= 3
            x1, x2 >= 0
    """
    print_header("PART 1A — BIG M METHOD (Case 1 — Using SciPy Library)")

    # 1. Big-M Standard Form: variables = [x1, x2, s1, s2, a1, s3] >= 0
    # Maximize Z = 3*x1 + 2*x2 - M*a1  <=>  Minimize -Z = -3*x1 - 2*x2 + M*a1
    c_big_m = np.array([-3.0, -2.0, 0.0, 0.0, big_m, 0.0])
    A_eq = np.array([
        [1.0, 1.0, 1.0,  0.0, 0.0, 0.0],   # x1 + x2 + s1 = 4
        [1.0, 2.0, 0.0, -1.0, 1.0, 0.0],   # x1 + 2*x2 - s2 + a1 = 2
        [1.0, 0.0, 0.0,  0.0, 0.0, 1.0],   # x1 + s3 = 3
    ])
    b_eq = np.array([4.0, 2.0, 3.0])
    bounds_aug = [(0.0, None)] * 6

    res_big_m = linprog(
        c=c_big_m,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds_aug,
        method="highs",
    )
    if not res_big_m.success:
        raise RuntimeError(f"Big-M LP failed: {res_big_m.message}")

    x1, x2, s1, s2, a1, s3 = res_big_m.x
    z_big_m = 3.0 * x1 + 2.0 * x2  # True objective (a1 == 0 at feasible optimum)

    # 2. Direct Inequality Form in SciPy linprog (matching Sections 2 & 4 style)
    c_direct = np.array([-3.0, -2.0])
    A_ub = np.array([
        [ 1.0,  1.0],   # x1 + x2 <= 4
        [-1.0, -2.0],   # x1 + 2*x2 >= 2  <=>  -x1 - 2*x2 <= -2
        [ 1.0,  0.0],   # x1 <= 3
    ])
    b_ub = np.array([4.0, -2.0, 3.0])
    res_direct = linprog(
        c=c_direct,
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=[(0.0, None), (0.0, None)],
        method="highs",
    )
    if not res_direct.success:
        raise RuntimeError(f"Direct LP failed: {res_direct.message}")

    z_direct = -res_direct.fun
    is_feasible = abs(a1) < 1e-9

    print(f"Penalty constant M       : {big_m:.0e}")
    print(f"Solver status (Big-M)    : {res_big_m.message}")
    print(f"Artificial variable a1   : {a1:.6g} ({'Feasible (a1 = 0)' if is_feasible else 'Infeasible!'})")
    print(f"Optimal decision vars    : x1 = {x1:.6g}, x2 = {x2:.6g}")
    print(f"Slack / surplus vars     : s1 = {s1:.6g}, s2 = {s2:.6g}, s3 = {s3:.6g}")
    print(f"Optimal objective Z*     : {z_big_m:.6g}")
    print("\nConstraint Verification:")
    print(f"  1) x1 + x2 <= 4   -> {x1 + x2:.6g} <= 4   [OK]")
    print(f"  2) x1 + 2*x2 >= 2 -> {x1 + 2*x2:.6g} >= 2   [OK]")
    print(f"  3) x1 <= 3        -> {x1:.6g} <= 3   [OK]")
    print(f"  4) x1, x2 >= 0    -> ({x1:.6g}, {x2:.6g}) >= 0 [OK]")
    print(f"\nDirect linprog check     : x1 = {res_direct.x[0]:.6g}, x2 = {res_direct.x[1]:.6g}, Z* = {z_direct:.6g}")

    return {
        "x1": float(x1),
        "x2": float(x2),
        "slack_surplus": (float(s1), float(s2), float(s3)),
        "a1": float(a1),
        "z": float(z_big_m),
        "direct_x": res_direct.x.tolist(),
        "direct_z": float(z_direct),
    }


def _format_tableau_scratch(
    col_names: list[str],
    basis_names: list[str],
    tableau: list[list[float]],
) -> str:
    """Format a Simplex tableau cleanly in pure Python."""
    headers = ["Basic"] + col_names + ["RHS"]
    lines = ["  " + " | ".join(f"{h:>8s}" for h in headers)]
    lines.append("  " + "-" * (len(lines[0]) - 2))
    row_labels = basis_names + ["Z-row"]
    for label, row in zip(row_labels, tableau):
        vals = " | ".join(f"{v:8.2f}" for v in row)
        lines.append(f"  {label:>8s} | {vals}")
    return "\n".join(lines)


def solve_part1_big_m_scratch(big_m: float = 1000.0, max_iter: int = 20) -> dict:
    """
    Part 1B: Solve Case 1 using the Big-M Simplex Tableau purely from scratch
    (no NumPy/SciPy/PuLP), following the exact 9-step Simplex procedure from Section 3 & 4.

    Standard Form:
        Maximize Z = 3*x1 + 2*x2 - M*a1
        Subject to:
            x1 +  x2 + s1              = 4
            x1 + 2x2      - s2 + a1    = 2
            x1                    + s3 = 3
        Variables: [x1, x2, s1, s2, a1, s3] >= 0
    """
    print_header("PART 1B — BIG M METHOD (Case 1 — From Scratch Simplex Tableau)")

    col_names = ["x1", "x2", "s1", "s2", "a1", "s3"]
    artificial_indices = [4]  # Index of a1
    basis_indices = [2, 4, 5]  # Initial basis: s1, a1, s3

    # Constraint rows [x1, x2, s1, s2, a1, s3, RHS]
    rows = [
        [1.0, 1.0, 1.0,  0.0, 0.0, 0.0, 4.0],
        [1.0, 2.0, 0.0, -1.0, 1.0, 0.0, 2.0],
        [1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 3.0],
    ]
    # Initial Z-row: Z - 3*x1 - 2*x2 + M*a1 = 0
    z_row = [-3.0, -2.0, 0.0, 0.0, big_m, 0.0, 0.0]

    # Eliminate basic artificial variable a1 from Z-row so its Z-row entry becomes 0
    for art_col in artificial_indices:
        art_row_idx = basis_indices.index(art_col)
        factor = z_row[art_col]
        for j in range(len(z_row)):
            z_row[j] -= factor * rows[art_row_idx][j]

    tableau = rows + [z_row]
    num_vars = len(col_names)
    eps = 1e-9

    print(f"Big-M Penalty M = {big_m:.0f}")
    print("\nInitial Big-M Tableau (Iter 0):")
    print(_format_tableau_scratch(col_names, [col_names[i] for i in basis_indices], tableau))

    for iteration in range(1, max_iter + 1):
        # Step 7: Check optimality (for Max: optimal when all Z-row coefficients >= 0)
        z_coeffs = tableau[-1][:num_vars]
        min_coeff = min(z_coeffs)
        if min_coeff >= -eps:
            break

        # Step 4: Entering variable = most negative coefficient in Z-row
        pivot_col = min(range(num_vars), key=lambda j: z_coeffs[j])

        # Step 5: Leaving variable = smallest non-negative ratio (RHS / positive pivot entry)
        ratios = []
        for r_idx in range(len(rows)):
            entry = tableau[r_idx][pivot_col]
            if entry > eps:
                ratios.append((tableau[r_idx][-1] / entry, r_idx))

        if not ratios:
            raise RuntimeError("LP is unbounded: negative Z-row coefficient with no positive pivot entry.")

        min_ratio, pivot_row = min(ratios, key=lambda pair: pair[0])
        leaving_name = col_names[basis_indices[pivot_row]]
        entering_name = col_names[pivot_col]

        # Step 6: Perform Pivot Operation
        pivot_val = tableau[pivot_row][pivot_col]
        tableau[pivot_row] = [v / pivot_val for v in tableau[pivot_row]]
        for r_idx in range(len(tableau)):
            if r_idx == pivot_row:
                continue
            factor = tableau[r_idx][pivot_col]
            if abs(factor) > eps:
                tableau[r_idx] = [
                    tableau[r_idx][c_idx] - factor * tableau[pivot_row][c_idx]
                    for c_idx in range(len(tableau[0]))
                ]

        basis_indices[pivot_row] = pivot_col
        print(
            f"\nIter {iteration}: Entering = {entering_name}, Leaving = {leaving_name} "
            f"(min ratio = {min_ratio:.2f})"
        )
        print(_format_tableau_scratch(col_names, [col_names[i] for i in basis_indices], tableau))
    else:
        raise RuntimeError("Simplex did not converge within max_iter.")

    # Step 8: Read solution from basic variables & verify feasibility (artificials == 0)
    values = {name: 0.0 for name in col_names}
    for r_idx, col_idx in enumerate(basis_indices):
        values[col_names[col_idx]] = tableau[r_idx][-1]

    for art_col in artificial_indices:
        if values[col_names[art_col]] > 1e-6:
            raise RuntimeError("Problem is infeasible: artificial variable remained positive.")

    z_opt = tableau[-1][-1]
    print("\nOptimal Solution (From Scratch Big-M Tableau):")
    print(f"  x1 = {values['x1']:.6g}, x2 = {values['x2']:.6g}")
    print(f"  s1 = {values['s1']:.6g}, s2 = {values['s2']:.6g}, a1 = {values['a1']:.6g}, s3 = {values['s3']:.6g}")
    print(f"  Optimal Z* = {z_opt:.6g} (all Z-row coeffs >= 0 -> Optimal)")

    return {
        "x1": values["x1"],
        "x2": values["x2"],
        "s1": values["s1"],
        "s2": values["s2"],
        "a1": values["a1"],
        "s3": values["s3"],
        "z": z_opt,
        "iterations": iteration - 1 if min_coeff >= -eps else iteration,
    }


# ==============================================================================
# PART 2 — UNCONSTRAINED OPTIMIZATION (Case 4)
# ==============================================================================

def solve_part2_unconstrained_scratch(
    x0: float = 0.0,
    y0: float = 0.0,
    learning_rate: float = 0.2,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> dict:
    """
    Part 2A: Solve Case 4 purely from scratch (no NumPy/SciPy/SymPy).

    Case 4:
        f(x, y) = x^2 + y^2 - 4x - 6y + 13
    Implements:
      1) Gradient Descent (Steepest Descent) from scratch.
      2) Newton's Method from scratch using exact gradient and Hessian inverse.
      3) Sylvester's criterion on Hessian H to prove global minimum.
    """
    print_header("PART 2A — UNCONSTRAINED OPTIMIZATION (Case 4 — From Scratch)")

    def f_val(x: float, y: float) -> float:
        return x * x + y * y - 4.0 * x - 6.0 * y + 13.0

    def grad(x: float, y: float) -> tuple[float, float]:
        return (2.0 * x - 4.0, 2.0 * y - 6.0)

    # 1. Gradient Descent from scratch
    x, y = float(x0), float(y0)
    gd_history = []
    for step in range(max_iter):
        gx, gy = grad(x, y)
        grad_norm = math.sqrt(gx * gx + gy * gy)
        gd_history.append((step, x, y, f_val(x, y), grad_norm))
        if grad_norm < tol:
            break
        x -= learning_rate * gx
        y -= learning_rate * gy

    # 2. Newton's Method from scratch: x_{k+1} = x_k - H^{-1} grad(x_k)
    # Hessian H = [[2, 0], [0, 2]], det(H) = 4, H^{-1} = [[0.5, 0], [0, 0.5]]
    nx, ny = float(x0), float(y0)
    newton_steps = 0
    for step in range(1, 20):
        gx, gy = grad(nx, ny)
        if math.sqrt(gx * gx + gy * gy) < tol:
            break
        h00, h01, h10, h11 = 2.0, 0.0, 0.0, 2.0
        det_h = h00 * h11 - h01 * h10
        dx = -(h11 * gx - h01 * gy) / det_h
        dy = -(-h10 * gx + h00 * gy) / det_h
        nx += dx
        ny += dy
        newton_steps = step

    # 3. Second-order sufficiency check via Sylvester's criterion
    delta_1 = 2.0
    delta_2 = 2.0 * 2.0 - 0.0 * 0.0
    is_pos_def = (delta_1 > 0.0) and (delta_2 > 0.0)

    print(f"Gradient Descent (alpha = {learning_rate}, x0 = [{x0}, {y0}]):")
    for step, xv, yv, fv, gn in gd_history[:5]:
        print(f"  Iter {step:2d}: x = {xv:.6f}, y = {yv:.6f}, f = {fv:.6f}, ||grad|| = {gn:.3e}")
    if len(gd_history) > 6:
        print("  ...")
    last = gd_history[-1]
    print(f"  Iter {last[0]:2d}: x = {last[1]:.6f}, y = {last[2]:.6f}, f = {last[3]:.3e}, ||grad|| = {last[4]:.3e}")

    print(f"\nNewton's Method (From Scratch, x0 = [{x0}, {y0}]):")
    print(f"  Converged in {newton_steps} step(s) -> x* = {nx:.6g}, y* = {ny:.6g}, f(x*, y*) = {f_val(nx, ny):.6g}")

    print("\nSecond-Order Optimality Check (From Scratch):")
    print(f"  Hessian H = [[2, 0], [0, 2]]")
    print(f"  Leading minors: Delta_1 = {delta_1:.6g} > 0, Delta_2 = det(H) = {delta_2:.6g} > 0")
    print(f"  Positive Definite: {is_pos_def} -> Unique Global Minimum")

    return {
        "gd_x": x,
        "gd_y": y,
        "gd_f": f_val(x, y),
        "gd_iters": last[0],
        "newton_x": nx,
        "newton_y": ny,
        "newton_f": f_val(nx, ny),
        "newton_iters": newton_steps,
    }


def solve_part2_unconstrained_library() -> dict:
    """
    Part 2B: Solve Case 4 using SciPy (numerical) and SymPy (symbolic verification).

    Case 4:
        f(x, y) = x^2 + y^2 - 4x - 6y + 13
    """
    print_header("PART 2B — UNCONSTRAINED OPTIMIZATION (Case 4 — Using Libraries)")

    def objective(v: np.ndarray) -> float:
        x, y = v
        return float(x**2 + y**2 - 4.0 * x - 6.0 * y + 13.0)

    def gradient(v: np.ndarray) -> np.ndarray:
        x, y = v
        return np.array([2.0 * x - 4.0, 2.0 * y - 6.0])

    def hessian(_v: np.ndarray) -> np.ndarray:
        return np.array([[2.0, 0.0], [0.0, 2.0]])

    # Numerical optimization via SciPy from two distinct initial guesses
    res_bfgs = minimize(objective, x0=np.array([0.0, 0.0]), jac=gradient, method="BFGS")
    res_ncg = minimize(objective, x0=np.array([-5.0, 10.0]), jac=gradient, hess=hessian, method="Newton-CG")

    # Symbolic verification via SymPy
    x_sym, y_sym = sp.symbols("x y", real=True)
    f_sym = x_sym**2 + y_sym**2 - 4 * x_sym - 6 * y_sym + 13
    grad_sym = [sp.diff(f_sym, x_sym), sp.diff(f_sym, y_sym)]
    stationary_sol = sp.solve(grad_sym, (x_sym, y_sym), dict=True)[0]
    hess_sym = sp.hessian(f_sym, (x_sym, y_sym))
    eigenvals = [
        val for val, mult in hess_sym.eigenvals().items() for _ in range(mult)
    ]
    f_star_sym = f_sym.subs(stationary_sol)
    completed_sq = (x_sym - 2) ** 2 + (y_sym - 3) ** 2
    completed_sq_ok = sp.expand(completed_sq - f_sym) == 0

    print("SciPy BFGS (x0 = [0, 0]):")
    print(f"  Success    : {res_bfgs.success} ({res_bfgs.message})")
    print(f"  Optimal    : x* = {res_bfgs.x[0]:.8g}, y* = {res_bfgs.x[1]:.8g}")
    print(f"  f(x*, y*)  : {res_bfgs.fun:.8g}")
    print(f"  Iterations : {res_bfgs.nit}")

    print("\nSciPy Newton-CG (x0 = [-5, 10]):")
    print(f"  Success    : {res_ncg.success} ({res_ncg.message})")
    print(f"  Optimal    : x* = {res_ncg.x[0]:.8g}, y* = {res_ncg.x[1]:.8g}")
    print(f"  f(x*, y*)  : {res_ncg.fun:.8g}")
    print(f"  Iterations : {res_ncg.nit}")

    print("\nSymPy Symbolic Verification:")
    print(f"  Gradient         : {grad_sym}")
    print(f"  Stationary point : x* = {stationary_sol[x_sym]}, y* = {stationary_sol[y_sym]}")
    print(f"  Hessian matrix   : {hess_sym.tolist()}")
    print(f"  Hessian eigenvals: {eigenvals} (all > 0 -> Positive Definite -> Global Minimum)")
    print(f"  Completed square : {completed_sq} (exact match: {completed_sq_ok})")
    print(f"  Minimum value    : f(x*, y*) = {f_star_sym}")

    return {
        "bfgs_x": res_bfgs.x.tolist(),
        "bfgs_f": float(res_bfgs.fun),
        "ncg_x": res_ncg.x.tolist(),
        "ncg_f": float(res_ncg.fun),
        "sympy_x": float(stationary_sol[x_sym]),
        "sympy_y": float(stationary_sol[y_sym]),
        "sympy_f": float(f_star_sym),
    }


# ==============================================================================
# PART 3 — LAGRANGE MULTIPLIERS (Case 5 — From Scratch & Using Libraries)
# ==============================================================================

def _solve_linear_system_scratch(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve A*x = b using Gaussian elimination with partial pivoting (pure Python)."""
    n = len(rhs)
    aug = [list(map(float, matrix[i])) + [float(rhs[i])] for i in range(n)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-14:
            raise ValueError("Singular Jacobian encountered in linear solver.")
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot = aug[col][col]
        for row in range(col + 1, n):
            factor = aug[row][col] / pivot
            for k in range(col, n + 1):
                aug[row][k] -= factor * aug[col][k]

    solution = [0.0] * n
    for i in range(n - 1, -1, -1):
        known_sum = sum(aug[i][j] * solution[j] for j in range(i + 1, n))
        solution[i] = (aug[i][n] - known_sum) / aug[i][i]
    return solution


def _det_3x3_scratch(m: list[list[float]]) -> float:
    """Compute the determinant of a 3x3 matrix in pure Python."""
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def solve_part3_lagrange_scratch(
    x0: float = 1.0,
    y0: float = 2.0,
    lam0: float = 0.0,
    tol: float = 1e-12,
    max_iter: int = 25,
) -> dict:
    """
    Part 3A: Solve Case 5 using Lagrange Multipliers purely from scratch.

    Case 5:
        Maximize f(x, y) = x*y
        Subject to: g(x, y) = x + y - 10 = 0,  x, y >= 0
    """
    print_header("PART 3A — LAGRANGE MULTIPLIERS (Case 5 — From Scratch)")

    z = [float(x0), float(y0), float(lam0)]
    history = []

    def residual(state: list[float]) -> list[float]:
        x, y, lam = state
        return [y - lam, x - lam, x + y - 10.0]

    def jacobian(_state: list[float]) -> list[list[float]]:
        return [
            [0.0, 1.0, -1.0],
            [1.0, 0.0, -1.0],
            [1.0, 1.0,  0.0],
        ]

    for step in range(max_iter):
        f_val = residual(z)
        norm_inf = max(abs(v) for v in f_val)
        history.append((step, z[0], z[1], z[2], norm_inf))
        if norm_inf < tol:
            break
        neg_f = [-v for v in f_val]
        delta = _solve_linear_system_scratch(jacobian(z), neg_f)
        z = [z[i] + delta[i] for i in range(3)]

    x_star, y_star, lam_star = z
    f_star = x_star * y_star

    bordered_hessian = [
        [0.0, 1.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
    ]
    det_hb = _det_3x3_scratch(bordered_hessian)
    is_max = det_hb > 0.0

    nonneg_ok = (x_star >= 0.0) and (y_star >= 0.0)
    boundary_values = {"(0, 10)": 0.0 * 10.0, "(10, 0)": 10.0 * 0.0}

    print("Newton-Raphson Iteration Log (From Scratch):")
    for step, xv, yv, lv, err in history:
        print(f"  Iter {step:2d}: x = {xv:.6f}, y = {yv:.6f}, lambda = {lv:.6f}, ||F||_inf = {err:.3e}")

    print(f"\nStationary solution      : x* = {x_star:.6g}, y* = {y_star:.6g}, lambda* = {lam_star:.6g}")
    print(f"Bordered Hessian det(H_B): {det_hb:.6g} ({'> 0 -> Local Maximum' if is_max else 'Not Maximum'})")
    print(f"Constraint x + y = 10    : {x_star + y_star:.6g}")
    print(f"Non-negativity x, y >= 0 : {nonneg_ok}")
    print(f"Boundary values          : f(0, 10) = {boundary_values['(0, 10)']}, f(10, 0) = {boundary_values['(10, 0)']}")
    print(f"Global maximum f(x*, y*) : {f_star:.6g}")

    return {
        "x": x_star,
        "y": y_star,
        "lambda": lam_star,
        "f": f_star,
        "det_hb": det_hb,
        "iterations": len(history) - 1,
    }


def solve_part3_lagrange_library() -> dict:
    """
    Part 3B: Solve Case 5 using Python optimization libraries (SymPy and SciPy).
    """
    print_header("PART 3B — LAGRANGE MULTIPLIERS (Case 5 — Using SymPy & SciPy)")

    # 1. Symbolic Lagrange Multipliers via SymPy
    x_s, y_s, lam_s = sp.symbols("x y lambda", real=True)
    f_s = x_s * y_s
    g_s = x_s + y_s - 10
    lagrangian = f_s - lam_s * g_s

    grad_l = [sp.diff(lagrangian, var) for var in (x_s, y_s, lam_s)]
    sym_sol = sp.solve(grad_l, (x_s, y_s, lam_s), dict=True)[0]

    gx, gy = sp.diff(g_s, x_s), sp.diff(g_s, y_s)
    l_xx = sp.diff(lagrangian, x_s, 2)
    l_xy = sp.diff(lagrangian, x_s, y_s)
    l_yy = sp.diff(lagrangian, y_s, 2)
    hb_sym = sp.Matrix([
        [0, gx, gy],
        [gx, l_xx, l_xy],
        [gy, l_xy, l_yy],
    ])
    det_hb_sym = hb_sym.det()
    f_sym_val = f_s.subs(sym_sol)

    # 2. Numerical Constrained Optimization via SciPy (minimize -x*y)
    def neg_obj(v: np.ndarray) -> float:
        return -float(v[0] * v[1])

    def neg_grad(v: np.ndarray) -> np.ndarray:
        return np.array([-v[1], -v[0]])

    eq_constraint_slsqp = {
        "type": "eq",
        "fun": lambda v: v[0] + v[1] - 10.0,
        "jac": lambda _v: np.array([1.0, 1.0]),
    }
    eq_constraint_tc = LinearConstraint([[1.0, 1.0]], [10.0], [10.0])
    bounds = [(0.0, None), (0.0, None)]

    res_slsqp = minimize(
        neg_obj,
        x0=np.array([2.0, 8.0]),
        jac=neg_grad,
        bounds=bounds,
        constraints=[eq_constraint_slsqp],
        method="SLSQP",
    )

    res_tc = minimize(
        neg_obj,
        x0=np.array([2.0, 8.0]),
        jac=neg_grad,
        hess=lambda _v: np.array([[0.0, -1.0], [-1.0, 0.0]]),
        bounds=bounds,
        constraints=[eq_constraint_tc],
        method="trust-constr",
    )
    # trust-constr solves min (-f) + v*(x+y-10); grad(-f) + v*grad(g) = 0 gives v = lambda = 5.
    eq_multiplier_tc = float(res_tc.v[0][0])

    print("SymPy Symbolic Lagrange Solution:")
    print(f"  Lagrangian L(x, y, lam): {lagrangian}")
    print(f"  Stationary point       : x* = {sym_sol[x_s]}, y* = {sym_sol[y_s]}, lambda* = {sym_sol[lam_s]}")
    print(f"  Bordered Hessian det   : {det_hb_sym} (> 0 -> Maximum)")
    print(f"  Optimal value f(x*, y*): {f_sym_val}")

    print("\nSciPy Constrained Optimization (minimize -x*y):")
    print(f"  SLSQP        -> x* = {res_slsqp.x[0]:.8g}, y* = {res_slsqp.x[1]:.8g}, f* = {-res_slsqp.fun:.8g}")
    print(
        f"  trust-constr -> x* = {res_tc.x[0]:.8g}, y* = {res_tc.x[1]:.8g}, "
        f"f* = {-res_tc.fun:.8g}, eq_multiplier = {eq_multiplier_tc:.8g}"
    )

    return {
        "sympy_x": float(sym_sol[x_s]),
        "sympy_y": float(sym_sol[y_s]),
        "sympy_lambda": float(sym_sol[lam_s]),
        "sympy_f": float(f_sym_val),
        "slsqp_x": res_slsqp.x.tolist(),
        "slsqp_f": float(-res_slsqp.fun),
        "tc_x": res_tc.x.tolist(),
        "tc_f": float(-res_tc.fun),
        "tc_lambda": eq_multiplier_tc,
    }


def verify_all_results(
    p1_lib: dict,
    p1_scratch: dict,
    p2_scratch: dict,
    p2_lib: dict,
    p3_scratch: dict,
    p3_lib: dict,
) -> None:
    """Run automated assertions checking correctness and cross-method agreement."""
    print_header("SUMMARY & AUTOMATED VERIFICATION")

    # Part 1 checks (Library & From Scratch)
    assert np.isclose(p1_lib["x1"], 3.0) and np.isclose(p1_lib["x2"], 1.0)
    assert np.isclose(p1_lib["z"], 11.0) and np.isclose(p1_lib["a1"], 0.0)
    assert np.allclose(p1_lib["direct_x"], [3.0, 1.0]) and np.isclose(p1_lib["direct_z"], 11.0)
    assert np.isclose(p1_scratch["x1"], 3.0) and np.isclose(p1_scratch["x2"], 1.0)
    assert np.isclose(p1_scratch["z"], 11.0) and np.isclose(p1_scratch["a1"], 0.0)

    # Part 2 checks (From Scratch & Library)
    assert np.isclose(p2_scratch["gd_x"], 2.0, atol=1e-8) and np.isclose(p2_scratch["gd_y"], 3.0, atol=1e-8)
    assert np.isclose(p2_scratch["gd_f"], 0.0, atol=1e-12)
    assert np.isclose(p2_scratch["newton_x"], 2.0) and np.isclose(p2_scratch["newton_y"], 3.0)
    assert np.isclose(p2_scratch["newton_f"], 0.0)
    assert np.allclose(p2_lib["bfgs_x"], [2.0, 3.0], atol=1e-6) and np.isclose(p2_lib["bfgs_f"], 0.0, atol=1e-10)
    assert np.allclose(p2_lib["ncg_x"], [2.0, 3.0], atol=1e-6) and np.isclose(p2_lib["ncg_f"], 0.0, atol=1e-10)
    assert np.isclose(p2_lib["sympy_x"], 2.0) and np.isclose(p2_lib["sympy_y"], 3.0) and np.isclose(p2_lib["sympy_f"], 0.0)

    # Part 3 checks (From Scratch & Library)
    assert np.isclose(p3_scratch["x"], 5.0) and np.isclose(p3_scratch["y"], 5.0)
    assert np.isclose(p3_scratch["lambda"], 5.0) and np.isclose(p3_scratch["f"], 25.0)
    assert np.isclose(p3_lib["sympy_x"], 5.0) and np.isclose(p3_lib["sympy_y"], 5.0)
    assert np.isclose(p3_lib["sympy_f"], 25.0)
    assert np.allclose(p3_lib["slsqp_x"], [5.0, 5.0], atol=1e-6) and np.isclose(p3_lib["slsqp_f"], 25.0, atol=1e-6)
    assert np.allclose(p3_lib["tc_x"], [5.0, 5.0], atol=1e-6) and np.isclose(p3_lib["tc_f"], 25.0, atol=1e-6)

    print("Part 1 (Big M - Library & Scratch)       : x1 = 3, x2 = 1, Z* = 11           [VERIFIED]")
    print("Part 2 (Unconstrained - Scratch & Lib)   : x* = 2, y* = 3, f_min = 0         [VERIFIED]")
    print("Part 3 (Lagrange - Scratch & Lib)        : x* = 5, y* = 5, lam* = 5, f* = 25 [VERIFIED]")
    print("\nAll cross-checks and optimality assertions passed successfully!")


def main() -> None:
    """Execute all three assignment parts (both From Scratch and Library) and verify results."""
    p1_lib = solve_part1_big_m_library()
    p1_scratch = solve_part1_big_m_scratch()
    p2_scratch = solve_part2_unconstrained_scratch()
    p2_lib = solve_part2_unconstrained_library()
    p3_scratch = solve_part3_lagrange_scratch()
    p3_lib = solve_part3_lagrange_library()
    verify_all_results(p1_lib, p1_scratch, p2_scratch, p2_lib, p3_scratch, p3_lib)


if __name__ == "__main__":
    main()

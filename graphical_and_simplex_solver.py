"""
Operations Research Solvers — Graphical Method & Simplex Method from Scratch
Author: Ahmed Yakout

Pure NumPy & Matplotlib implementations covering:
  - Part 1: Graphical Method (constraint plotting, feasible region shading, corner-point evaluation)
  - Part 2: Primal Simplex Method tableau solver from scratch
"""

import numpy as np
import matplotlib.pyplot as plt


# ==============================================================================
# PART 1 — GRAPHICAL METHOD FROM SCRATCH (2 Decision Variables: x1, x2)
# ==============================================================================

def _solve_2x2_scratch(a1, b1, rhs1, a2, b2, rhs2):
    """
    Solve a 2x2 linear system:
        a1*x1 + b1*x2 = rhs1
        a2*x1 + b2*x2 = rhs2
    Returns (x1, x2) or None if the two lines are parallel.
    """
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-10:
        return None
    x1 = (rhs1 * b2 - rhs2 * b1) / det
    x2 = (a1 * rhs2 - a2 * rhs1) / det
    return (float(x1), float(x2))


def _is_feasible_point(x1, x2, constraints, tol=1e-8):
    """Check whether (x1, x2) satisfies all constraints and x1, x2 >= 0."""
    if x1 < -tol or x2 < -tol:
        return False
    for a1, a2, sign, rhs in constraints:
        lhs = a1 * x1 + a2 * x2
        if sign == "<=" and lhs > rhs + tol:
            return False
        if sign == ">=" and lhs < rhs - tol:
            return False
        if sign == "=" and abs(lhs - rhs) > tol:
            return False
    return True


def _find_feasible_vertices(constraints):
    """
    Find all unique extreme (corner) points of the feasible region by intersecting
    every pair of boundary lines (constraints + non-negativity axes x1=0, x2=0)
    and ordering them counterclockwise around their centroid.
    """
    # Include x1 = 0 and x2 = 0 boundary lines alongside the explicit constraints
    lines = [(a1, a2, rhs) for a1, a2, _sign, rhs in constraints]
    lines.append((1.0, 0.0, 0.0))  # x1 = 0
    lines.append((0.0, 1.0, 0.0))  # x2 = 0

    vertices = []
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            pt = _solve_2x2_scratch(*lines[i], *lines[j])
            if pt is None:
                continue
            x1, x2 = pt
            if _is_feasible_point(x1, x2, constraints):
                # Snap near-zero values cleanly to 0.0
                x1 = 0.0 if abs(x1) < 1e-9 else x1
                x2 = 0.0 if abs(x2) < 1e-9 else x2
                if not any(abs(x1 - vx) < 1e-7 and abs(x2 - vy) < 1e-7 for vx, vy in vertices):
                    vertices.append((x1, x2))

    if len(vertices) >= 3:
        cx = sum(v[0] for v in vertices) / len(vertices)
        cy = sum(v[1] for v in vertices) / len(vertices)
        vertices.sort(key=lambda v: np.arctan2(v[1] - cy, v[0] - cx))

    return vertices


def solve_graphical_method(title, c, constraints, show_plot=True):
    """
    Solve a 2-variable LP maximization problem using the Graphical Method from scratch:
      1) Print intercepts of each constraint (as taught in Section 1 & 2).
      2) Find all feasible corner points and evaluate Z = c1*x1 + c2*x2.
      3) Classify as Unique Optimal, Multiple Optimal, or No Feasible Solution.
      4) Plot constraint lines, shade feasible region (when it exists), and
         highlight the optimal point or optimal line segment.
    """
    print("=" * 72)
    print(f"GRAPHICAL METHOD — {title}")
    print("=" * 72)

    c1, c2 = c

    # Step 1: Print x1- and x2-intercepts for each constraint (Section 1 convention)
    for a1, a2, sign, rhs in constraints:
        print(f"Constraint: {a1:g}x1 + {a2:g}x2 {sign} {rhs:g}")
        x2_at_x1_0 = rhs / a2 if abs(a2) > 1e-10 else None
        x1_at_x2_0 = rhs / a1 if abs(a1) > 1e-10 else None
        print(f"  when x1 = 0 -> x2 = {x2_at_x1_0 if x2_at_x1_0 is not None else 'parallel (vertical line)'}")
        print(f"  when x2 = 0 -> x1 = {x1_at_x2_0 if x1_at_x2_0 is not None else 'parallel (horizontal line)'}")

    # Step 2: Find feasible vertices and evaluate objective Z at every corner
    vertices = _find_feasible_vertices(constraints)

    # Determine clean plotting window bounds
    max_coord = 6.0
    for a1, a2, _s, rhs in constraints:
        if abs(a1) > 1e-10:
            max_coord = max(max_coord, abs(rhs / a1) + 1.5)
        if abs(a2) > 1e-10:
            max_coord = max(max_coord, abs(rhs / a2) + 1.5)
    axis_limit = float(np.ceil(max_coord))

    plt.figure(figsize=(7.5, 6.2))
    x1_grid = np.linspace(0.0, axis_limit, 400)

    # Step 3: Plot every constraint boundary line in the non-negative quadrant
    colors = ["tab:blue", "tab:green", "tab:orange", "tab:purple"]
    for idx, (a1, a2, sign, rhs) in enumerate(constraints):
        col = colors[idx % len(colors)]
        label = f"{a1:g}x1 + {a2:g}x2 {sign} {rhs:g}"
        if abs(a2) > 1e-10:
            x2_line = (rhs - a1 * x1_grid) / a2
            x2_line = np.where(x2_line >= -1e-9, x2_line, np.nan)
            plt.plot(x1_grid, x2_line, color=col, linewidth=2.0, label=label)
        else:
            x1_const = rhs / a1
            plt.axvline(x=x1_const, color=col, linewidth=2.0, label=label)

    # Step 4: Analyze feasible region and optimality type
    if len(vertices) == 0:
        status = "No Feasible Solution"
        optimal_points = []
        z_opt = None
        print("\nResult: Feasible region is empty -> No Feasible Solution.")
        plt.text(
            axis_limit * 0.5,
            axis_limit * 0.5,
            "No Feasible Region\n(Constraints Do Not Overlap)",
            ha="center",
            va="center",
            fontsize=11,
            color="crimson",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFE4E6", edgecolor="crimson"),
        )
    else:
        print("\nFeasible Corner Points:")
        z_values = []
        for vx, vy in vertices:
            zv = c1 * vx + c2 * vy
            z_values.append(zv)
            print(f"  Point ({vx:.4g}, {vy:.4g}) -> Z = {zv:.4g}")

        z_opt = max(z_values)
        optimal_points = [
            pt for pt, zv in zip(vertices, z_values) if abs(zv - z_opt) < 1e-7
        ]

        # Shade the feasible polygon
        poly_x = [v[0] for v in vertices]
        poly_y = [v[1] for v in vertices]
        plt.fill(poly_x, poly_y, color="lightblue", alpha=0.45, label="Feasible Region")

        # Mark all non-optimal feasible corner points
        for vx, vy in vertices:
            plt.scatter(vx, vy, color="navy", s=35, zorder=4)

        if len(optimal_points) == 1:
            status = "Unique Optimal Solution"
            ox, oy = optimal_points[0]
            plt.scatter(
                ox, oy, color="red", s=110, zorder=6,
                label=f"Optimal Point ({ox:g}, {oy:g}), Z* = {z_opt:g}",
            )
            plt.annotate(
                f"Optimal ({ox:g}, {oy:g})\nZ* = {z_opt:g}",
                xy=(ox, oy),
                xytext=(ox + 0.35, oy + 0.35),
                fontsize=9.5,
                color="darkred",
                fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="red"),
            )
            print(f"\nResult: {status} at (x1 = {ox:g}, x2 = {oy:g}), Z* = {z_opt:g}")
        else:
            status = "Multiple Optimal Solutions"
            # Sort endpoints along the optimal edge to draw the optimal line segment
            optimal_points.sort(key=lambda p: (p[0], p[1]))
            p_start, p_end = optimal_points[0], optimal_points[-1]
            plt.plot(
                [p_start[0], p_end[0]],
                [p_start[1], p_end[1]],
                color="red",
                linewidth=3.8,
                zorder=6,
                label=f"Optimal Segment ({p_start[0]:g},{p_start[1]:g}) to ({p_end[0]:g},{p_end[1]:g}), Z*={z_opt:g}",
            )
            for ox, oy in optimal_points:
                plt.scatter(ox, oy, color="darkred", s=95, zorder=7)
                plt.text(
                    ox + 0.18, oy + 0.18, f"({ox:g}, {oy:g})",
                    color="darkred", fontweight="bold", fontsize=9.5,
                )
            print(
                f"\nResult: {status} along line segment "
                f"({p_start[0]:g}, {p_start[1]:g}) to ({p_end[0]:g}, {p_end[1]:g}), Z* = {z_opt:g}"
            )

    plt.xlim(0, axis_limit)
    plt.ylim(0, axis_limit)
    plt.xlabel("x1")
    plt.ylabel("x2")
    short_title = title.split(" (")[0]
    plt.title(f"Graphical Method — {short_title}\nResult: {status}")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    if show_plot:
        plt.show()
    else:
        plt.close()

    return {
        "status": status,
        "vertices": vertices,
        "optimal_points": optimal_points,
        "z_opt": z_opt,
    }


# ==============================================================================
# PART 2 — SIMPLEX METHOD COMPLETELY FROM SCRATCH (NumPy 2D Array Tableaux)
# ==============================================================================

def _display_tableau(tableau, col_names, row_labels, caption):
    """Pretty-print a NumPy 2D Simplex tableau with row/column headers."""
    print(f"\n{caption}")
    header = " | ".join(f"{name:>7s}" for name in ["Basis"] + col_names)
    print("  " + header)
    print("  " + "-" * len(header))
    for label, row in zip(row_labels, tableau):
        vals = " | ".join(f"{val:7.2f}" for val in row)
        print(f"  {label:>7s} | {vals}")


def _build_initial_tableau(c, constraints):
    """
    Step 1 of Pseudocode: Build the initial NumPy 2D tableau using np.hstack() and np.vstack().
      - Adds slack (+1) for <= constraints.
      - Adds surplus (-1) and artificial (+1) for >= constraints.
      - Adds artificial (+1) for = constraints.
    Column order: [Z, x1, ..., xn, s1, ..., sk, a1, ..., ar, RHS]
    """
    n_vars = len(c)
    m_cons = len(constraints)

    # Normalize negative RHS if any exists
    norm_cons = []
    for a1, a2, sign, rhs in constraints:
        coeffs = [float(a1), float(a2)]
        if rhs < 0:
            coeffs = [-v for v in coeffs]
            rhs = -rhs
            if sign == "<=":
                sign = ">="
            elif sign == ">=":
                sign = "<="
        norm_cons.append((coeffs, sign, float(rhs)))

    slack_surplus_names = []
    artificial_names = []
    aux_cols = []
    basis_names = []

    # First pass: assign slack/surplus columns; second pass: artificial columns
    ss_records = []
    art_records = []
    for r_idx, (_coeffs, sign, _rhs) in enumerate(norm_cons):
        if sign == "<=":
            name = f"s{len(slack_surplus_names) + 1}"
            slack_surplus_names.append(name)
            ss_records.append((r_idx, 1.0, name))
            basis_names.append(name)
        elif sign == ">=":
            s_name = f"s{len(slack_surplus_names) + 1}"
            slack_surplus_names.append(s_name)
            ss_records.append((r_idx, -1.0, s_name))
            a_name = f"a{len(artificial_names) + 1}"
            artificial_names.append(a_name)
            art_records.append((r_idx, 1.0, a_name))
            basis_names.append(a_name)
        elif sign == "=":
            a_name = f"a{len(artificial_names) + 1}"
            artificial_names.append(a_name)
            art_records.append((r_idx, 1.0, a_name))
            basis_names.append(a_name)
        else:
            raise ValueError(f"Unsupported constraint sign: {sign}")

    total_ss = len(slack_surplus_names)
    total_art = len(artificial_names)

    A_dec = np.array([row[0] for row in norm_cons], dtype=float)
    S_mat = np.zeros((m_cons, total_ss), dtype=float)
    for col_idx, (r_idx, val, _name) in enumerate(ss_records):
        S_mat[r_idx, col_idx] = val

    Art_mat = np.zeros((m_cons, total_art), dtype=float)
    for col_idx, (r_idx, val, _name) in enumerate(art_records):
        Art_mat[r_idx, col_idx] = val

    b_col = np.array([[row[2]] for row in norm_cons], dtype=float)
    z_col_cons = np.zeros((m_cons, 1), dtype=float)

    # Combine constraint blocks horizontally with np.hstack()
    blocks = [z_col_cons, A_dec]
    if total_ss > 0:
        blocks.append(S_mat)
    if total_art > 0:
        blocks.append(Art_mat)
    blocks.append(b_col)
    constraint_rows = np.hstack(blocks)

    col_names = (
        ["Z"]
        + [f"x{i + 1}" for i in range(n_vars)]
        + slack_surplus_names
        + artificial_names
        + ["RHS"]
    )
    art_col_indices = [col_names.index(name) for name in artificial_names]

    return constraint_rows, col_names, basis_names, art_col_indices


def _pivot_tableau(tableau, basis_names, pivot_row, pivot_col, entering_name):
    """
    Step 4 of Pseudocode: Normalize pivot row and eliminate pivot column in other rows
    using NumPy slicing (:). Modifies tableau and basis_names in place.
    """
    tol = 1e-9
    pivot_element = tableau[pivot_row, pivot_col]
    tableau[pivot_row, :] = tableau[pivot_row, :] / pivot_element

    for r in range(tableau.shape[0]):
        if r != pivot_row:
            factor = tableau[r, pivot_col]
            if abs(factor) > tol:
                tableau[r, :] = tableau[r, :] - factor * tableau[pivot_row, :]

    basis_names[pivot_row - 1] = entering_name


def _run_simplex_phase(tableau, col_names, basis_names, phase_label, max_iter=30):
    """
    Steps 2–5 of Pseudocode: Execute Simplex pivoting loop on a NumPy 2D tableau.
      - Pivot column: most negative entry in row 0, excluding Z col (0) and RHS col (-1).
      - Pivot row   : minimum ratio RHS / positive pivot-column entry.
      - Pivot ops   : NumPy slicing (:) to normalize pivot row and zero other rows.
    Returns (updated_tableau, updated_basis, phase_status).
    """
    row_labels = [phase_label] + basis_names
    _display_tableau(tableau, col_names, row_labels, f"Initial Tableau ({phase_label}):")

    tol = 1e-9
    for iteration in range(1, max_iter + 1):
        # Step 2: Check objective row excluding Z column (index 0) and RHS column (index -1)
        obj_coeffs = tableau[0, 1:-1]
        min_val = np.min(obj_coeffs)
        if min_val >= -tol:
            return tableau, basis_names, "Optimal"

        # Choose most negative coefficient as entering variable
        pivot_col = 1 + int(np.argmin(obj_coeffs))
        entering_name = col_names[pivot_col]

        # Step 3: Minimum ratio test over strictly positive pivot-column entries
        rhs_vals = tableau[1:, -1]
        col_vals = tableau[1:, pivot_col]
        valid_rows = np.where(col_vals > tol)[0]

        if len(valid_rows) == 0:
            return tableau, basis_names, "Unbounded"

        ratios = rhs_vals[valid_rows] / col_vals[valid_rows]
        best_local_idx = int(np.argmin(ratios))
        pivot_row = 1 + int(valid_rows[best_local_idx])
        min_ratio = ratios[best_local_idx]
        leaving_name = basis_names[pivot_row - 1]

        # Step 4: Perform pivot operation
        _pivot_tableau(tableau, basis_names, pivot_row, pivot_col, entering_name)

        row_labels = [phase_label] + basis_names
        _display_tableau(
            tableau,
            col_names,
            row_labels,
            f"Iteration {iteration} ({phase_label}): Entering = {entering_name}, "
            f"Leaving = {leaving_name} (min ratio = {min_ratio:.2f})",
        )

    raise RuntimeError("Simplex exceeded maximum iterations without converging.")


def _extract_solution(tableau, col_names, basis_names, n_vars):
    """Read decision variable values and objective value from the current tableau."""
    values = {name: 0.0 for name in col_names[1:-1]}
    for r_idx, b_name in enumerate(basis_names, start=1):
        values[b_name] = float(tableau[r_idx, -1])
    x_vec = [0.0 if abs(values[f"x{i + 1}"]) < 1e-9 else values[f"x{i + 1}"] for i in range(n_vars)]
    z_val = float(tableau[0, -1])
    z_val = 0.0 if abs(z_val) < 1e-9 else z_val
    return x_vec, z_val, values


def solve_simplex_method(title, c, constraints):
    """
    Solve an LP maximization problem completely from scratch using the Simplex Method.
    Handles:
      - Two-Phase Simplex automatically whenever artificial variables exist.
      - Detection of No Feasible Solution (artificial variable > 0 after Phase 1).
      - Detection of Unique Optimal vs. Multiple Optimal Solutions (non-basic
        variable with reduced cost == 0 and valid positive pivot column entry).
    """
    print("=" * 72)
    print(f"SIMPLEX METHOD (FROM SCRATCH) — {title}")
    print("=" * 72)

    n_vars = len(c)
    constraint_rows, col_names, basis_names, art_cols = _build_initial_tableau(c, constraints)
    tol = 1e-7

    # ------------------------------------------------------------------
    # Phase 1 (Only when artificial variables are present)
    # ------------------------------------------------------------------
    if len(art_cols) > 0:
        # Phase 1 objective: Maximize -sum(a_i)  <=>  Z_p1 + sum(a_i) = 0
        p1_obj = np.zeros((1, len(col_names)), dtype=float)
        p1_obj[0, 0] = 1.0
        for a_col in art_cols:
            p1_obj[0, a_col] = 1.0

        tableau_p1 = np.vstack([p1_obj, constraint_rows])

        # Eliminate basic artificial variables from Phase 1 objective row
        for r_idx, b_name in enumerate(basis_names, start=1):
            if b_name.startswith("a"):
                tableau_p1[0, :] = tableau_p1[0, :] - tableau_p1[r_idx, :]

        tableau_p1, basis_names, p1_status = _run_simplex_phase(
            tableau_p1, col_names, basis_names, phase_label="Z_p1"
        )

        # Check feasibility: sum of artificial variables must be 0
        art_sum = sum(
            float(tableau_p1[r_idx, -1])
            for r_idx, b_name in enumerate(basis_names, start=1)
            if b_name.startswith("a") and tableau_p1[r_idx, -1] > tol
        )
        if p1_status != "Optimal" or art_sum > tol or tableau_p1[0, -1] < -tol:
            print(f"\nPhase 1 stopped with artificial sum = {art_sum:.4g} > 0.")
            print("Result: No Feasible Solution (Problem is Infeasible).")
            return {"status": "No Feasible Solution", "solutions": [], "z_opt": None}

        # Transition to Phase 2: remove artificial columns and restore Z row
        keep_mask = [idx for idx in range(len(col_names)) if idx not in art_cols]
        col_names = [col_names[idx] for idx in keep_mask]
        constraint_rows = tableau_p1[1:, keep_mask]

    # ------------------------------------------------------------------
    # Main Simplex / Phase 2 Optimization
    # ------------------------------------------------------------------
    obj_row = np.zeros((1, len(col_names)), dtype=float)
    obj_row[0, 0] = 1.0
    for i, ci in enumerate(c):
        obj_row[0, 1 + i] = -float(ci)

    tableau = np.vstack([obj_row, constraint_rows])

    # Ensure every current basic variable has 0 in the Z-row (relevant after Phase 1)
    for r_idx, b_name in enumerate(basis_names, start=1):
        b_col = col_names.index(b_name)
        if abs(tableau[0, b_col]) > 1e-9:
            tableau[0, :] = tableau[0, :] - tableau[0, b_col] * tableau[r_idx, :]

    tableau, basis_names, status = _run_simplex_phase(
        tableau, col_names, basis_names, phase_label="Z"
    )

    if status == "Unbounded":
        print("\nResult: Problem is Unbounded.")
        return {"status": "Unbounded", "solutions": [], "z_opt": None}

    x_opt1, z_opt, _vals = _extract_solution(tableau, col_names, basis_names, n_vars)
    solutions = [tuple(x_opt1)]

    # ------------------------------------------------------------------
    # Check for Multiple Optimal Solutions (non-basic reduced cost == 0)
    # ------------------------------------------------------------------
    alt_found = False
    for col_idx in range(1, len(col_names) - 1):
        var_name = col_names[col_idx]
        if var_name in basis_names:
            continue
        if abs(tableau[0, col_idx]) <= tol:
            col_vals = tableau[1:, col_idx]
            valid_rows = np.where(col_vals > tol)[0]
            if len(valid_rows) == 0:
                continue
            rhs_vals = tableau[1:, -1]
            ratios = rhs_vals[valid_rows] / col_vals[valid_rows]
            best_local_idx = int(np.argmin(ratios))
            pivot_row = 1 + int(valid_rows[best_local_idx])
            leaving_name = basis_names[pivot_row - 1]

            # Pivot in the zero-reduced-cost non-basic variable to find alternative optimum
            alt_tab = tableau.copy()
            alt_basis = list(basis_names)
            _pivot_tableau(alt_tab, alt_basis, pivot_row, col_idx, var_name)

            x_opt2, z_opt2, _ = _extract_solution(alt_tab, col_names, alt_basis, n_vars)
            if not all(abs(a - b) < 1e-7 for a, b in zip(x_opt1, x_opt2)):
                alt_found = True
                solutions.append(tuple(x_opt2))
                _display_tableau(
                    alt_tab,
                    col_names,
                    ["Z"] + alt_basis,
                    f"Alternative Optimal Tableau (non-basic {var_name} had Z-row coeff = 0; "
                    f"Entering = {var_name}, Leaving = {leaving_name}):",
                )
                break

    if alt_found:
        final_status = "Multiple Optimal Solutions"
        p1, p2 = solutions[0], solutions[1]
        print(
            f"\nResult: {final_status}!\n"
            f"  Optimal Extreme Point 1: (x1 = {p1[0]:g}, x2 = {p1[1]:g}), Z* = {z_opt:g}\n"
            f"  Optimal Extreme Point 2: (x1 = {p2[0]:g}, x2 = {p2[1]:g}), Z* = {z_opt:g}\n"
            f"  Any convex combination on the segment joining these points gives Z* = {z_opt:g}."
        )
    else:
        final_status = "Unique Optimal Solution"
        print(
            f"\nResult: {final_status}!\n"
            f"  Optimal Point: (x1 = {x_opt1[0]:g}, x2 = {x_opt1[1]:g}), Z* = {z_opt:g}"
        )

    return {"status": final_status, "solutions": solutions, "z_opt": z_opt}


# ==============================================================================
# MAIN — DEFINE, SOLVE, PLOT, AND VERIFY ALL THREE Module 1 PROBLEMS
# ==============================================================================

def main():
    """Run Graphical Method and Simplex Method on all three Module 1 problems."""
    problems = [
        {
            "title": "Case 1 (Unique Optimal Solution)",
            "c": [3.0, 2.0],
            "constraints": [
                (1.0, 1.0, "<=", 4.0),   # x1 + x2 <= 4
                (1.0, 0.0, "<=", 2.0),   # x1 <= 2
                (0.0, 1.0, "<=", 3.0),   # x2 <= 3
            ],
        },
        {
            "title": "Case 2 (Multiple Optimal Solutions)",
            "c": [2.0, 2.0],
            "constraints": [
                (1.0, 1.0, "<=", 4.0),   # x1 + x2 <= 4
                (1.0, 0.0, "<=", 3.0),   # x1 <= 3
                (0.0, 1.0, "<=", 3.0),   # x2 <= 3
            ],
        },
        {
            "title": "Case 3 (No Feasible Solution)",
            "c": [3.0, 2.0],
            "constraints": [
                (1.0, 1.0, "<=", 2.0),   # x1 + x2 <= 2
                (1.0, 1.0, ">=", 5.0),   # x1 + x2 >= 5
            ],
        },
    ]

    summary = []
    for prob in problems:
        g_res = solve_graphical_method(prob["title"], prob["c"], prob["constraints"], show_plot=True)
        s_res = solve_simplex_method(prob["title"], prob["c"], prob["constraints"])

        # Cross-verify that Graphical and Simplex agree on status and Z*
        assert g_res["status"] == s_res["status"], f"Mismatch in status for {prob['title']}"
        if g_res["z_opt"] is not None:
            assert np.isclose(g_res["z_opt"], s_res["z_opt"]), f"Mismatch in Z* for {prob['title']}"

        summary.append((prob["title"], g_res, s_res))

    print("\n" + "=" * 72)
    print("FINAL SUMMARY OF ALL THREE PROBLEMS")
    print("=" * 72)
    for title, g_res, s_res in summary:
        if s_res["z_opt"] is None:
            print(f"- {title}: {s_res['status']} (Verified by both Graphical & Simplex)")
        elif len(s_res["solutions"]) == 1:
            x1, x2 = s_res["solutions"][0]
            print(f"- {title}: {s_res['status']} -> (x1={x1:g}, x2={x2:g}), Z*={s_res['z_opt']:g}")
        else:
            p1, p2 = s_res["solutions"][0], s_res["solutions"][1]
            print(
                f"- {title}: {s_res['status']} -> segment ({p1[0]:g},{p1[1]:g}) to "
                f"({p2[0]:g},{p2[1]:g}), Z*={s_res['z_opt']:g}"
            )


if __name__ == "__main__":
    main()

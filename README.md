# Operations Research & Optimization Solvers (Python)

From-scratch Python solvers for **Linear Programming** and **Nonlinear Optimization**, pairing custom mathematical tableau implementations with `SciPy` verification and `Matplotlib` visualizations.

## Modules
- `graphical_and_simplex_solver.py` — Graphical feasible-region solver and Primal Simplex tableau implemented using only `NumPy` and `Matplotlib`.
- `big_m_and_lagrange_optimization.py` — Big-M Simplex method (from scratch + SciPy `linprog`/`HiGHS` cross-check), unconstrained optimization analysis, and Lagrange multiplier solver.

## Quick Start
```bash
pip install -r requirements.txt
python graphical_and_simplex_solver.py
python big_m_and_lagrange_optimization.py
```

## Author
**Ahmed Yakout**

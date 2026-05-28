"""
Build and save the lookup table for TNFW.log_derivative_inverse.

For a fixed gamma (log_slope_match), the normalized root x* = r_match / rs
depends only on tau = rt / rs. This script precomputes x*(tau) over a
log-spaced grid using brentq and saves the result as a .npz file.

Usage:
    python build_log_derivative_lookup.py
    python build_log_derivative_lookup.py --gamma -1.9 --n 500 --out log_derivative_lookup.npz

The bracket [x_lo, x_hi] = [1e-6, 100] is provably valid for gamma=-1.9:
  - At x=1e-6: g = -gamma - 1 = 0.9 > 0  (independent of tau)
  - At x=100:  g ~ -gamma - 5 = -3.1 < 0  (small positive terms can't overcome this)
"""

import argparse
import numpy as np
from scipy.optimize import brentq


def g(x, tau, gamma):
    return -gamma - 5.0 + 2.0 / (1.0 + x) + 2.0 * tau ** 2 / (tau ** 2 + x ** 2)


def build_table(gamma, n_points, x_lo=1e-6, x_hi=100.0):
    tau_grid = np.logspace(-3, 2, n_points)
    x_star_grid = np.empty(n_points)

    for i, tau in enumerate(tau_grid):
        g_lo = g(x_lo, tau, gamma)
        g_hi = g(x_hi, tau, gamma)
        if g_lo * g_hi >= 0:
            raise ValueError(
                f"Bracket invalid at tau={tau:.6f}: g(x_lo)={g_lo:.4f}, g(x_hi)={g_hi:.4f}. "
                f"Extend x_lo/x_hi or check gamma."
            )
        x_star_grid[i] = brentq(lambda x: g(x, tau, gamma), x_lo, x_hi)

    return tau_grid, x_star_grid


def main():
    parser = argparse.ArgumentParser(description="Build log_derivative_inverse lookup table")
    parser.add_argument('--gamma', type=float, default=-1.9,
                        help="Fixed log_slope_match value (default: -1.9)")
    parser.add_argument('--n', type=int, default=500,
                        help="Number of grid points (default: 500)")
    parser.add_argument('--out', default='log_derivative_lookup.npz',
                        help="Output .npz file (default: log_derivative_lookup.npz)")
    args = parser.parse_args()

    print(f"Building lookup table: gamma={args.gamma}, n={args.n}")
    tau_grid, x_star_grid = build_table(args.gamma, args.n)

    np.savez(args.out,
             gamma=np.array(args.gamma),
             tau_grid=tau_grid,
             x_star_grid=x_star_grid)

    print(f"Saved to {args.out}")
    print(f"  tau range: [{tau_grid.min():.4f}, {tau_grid.max():.4f}]")
    print(f"  x* range:  [{x_star_grid.min():.4f}, {x_star_grid.max():.4f}]")


if __name__ == '__main__':
    main()

"""
Compare lookup table results vs Nelder-Mead for log_derivative_inverse.
Tests across the observed tau range and at edge cases.
"""

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.interpolate import interp1d

LOOKUP_PATH = 'pyHalo/pyHalo/log_derivative_lookup.npz'

def nelder_mead(gamma, tau):
    def _func(x):
        if x < 0:
            return np.inf
        return abs(-gamma - 5 + 2/(1+x) + 2*tau**2/(tau**2 + x**2))
    opt = minimize(_func, x0=2.0, method='Nelder-Mead')
    return float(opt['x'][0])

def load_interp(path):
    data = np.load(path)
    gamma_saved = float(data['gamma'])
    tau_grid = data['tau_grid']
    x_star_grid = data['x_star_grid']
    interp = interp1d(np.log(tau_grid), np.log(x_star_grid), kind='cubic')
    return gamma_saved, tau_grid, interp

def lookup(interp, tau):
    return np.exp(interp(np.log(tau)))

def main():
    gamma = -1.9
    gamma_saved, tau_grid, interp = load_interp(LOOKUP_PATH)
    assert gamma_saved == gamma, f"Table built for gamma={gamma_saved}, expected {gamma}"

    # test points: log-spaced across observed range, plus edge cases
    test_taus = np.concatenate([
        [0.002, 0.022],                        # observed min, p1
        np.logspace(-2, 2, 50),               # broad sweep
        [48.508, 80.756],                      # observed p99, max
    ])
    test_taus = np.unique(test_taus)

    print(f"{'tau':>10}  {'nelder_mead':>14}  {'lookup':>14}  {'rel_err':>12}")
    print("-" * 58)

    rel_errs = []
    for tau in test_taus:
        nm = nelder_mead(gamma, tau)
        lk = lookup(interp, tau)
        rel_err = abs(nm - lk) / max(abs(nm), 1e-30)
        rel_errs.append(rel_err)
        flag = " <--" if rel_err > 1e-3 else ""
        print(f"{tau:10.4f}  {nm:14.8f}  {lk:14.8f}  {rel_err:12.2e}{flag}")

    rel_errs = np.array(rel_errs)
    print()
    print(f"max rel error : {rel_errs.max():.2e}")
    print(f"mean rel error: {rel_errs.mean():.2e}")

if __name__ == '__main__':
    main()

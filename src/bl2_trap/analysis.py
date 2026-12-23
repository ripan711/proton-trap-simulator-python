"""Correct independent rate ratios and fit the length dependence."""

import numpy as np
import pandas as pd
from scipy.stats import chi2

COLUMNS = ["central_electrodes", "ratio", "sigma", "correction_factor", "correction_uncertainty"]


def correct_ratios(
    rows: pd.DataFrame, *, reciprocal: bool = False, max_central: int = 10
) -> pd.DataFrame:
    """Return both the requested orientation and proton/monitor for regression."""
    missing = set(COLUMNS) - set(rows)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    data = rows[COLUMNS].astype(float).copy()
    if data.empty or not np.isfinite(data.to_numpy()).all():
        raise ValueError("All five columns must contain finite numbers.")
    n, r, s, c, u = data.to_numpy().T
    if (
        (n < 1).any()
        or (n > max_central).any()
        or (n != np.floor(n)).any()
        or len(set(n)) != len(n)
    ):
        raise ValueError("Supply one row per distinct, allowed central electrode count.")
    if (r <= 0).any() or (s <= 0).any() or (c <= 0).any() or (u < 0).any():
        raise ValueError(
            "Ratios, factors and measurement errors must be positive. Factor errors may be zero."
        )
    data["central_electrodes"] = n.astype(int)
    data["orientation"] = "monitor/proton" if reciprocal else "proton/monitor"
    data["corrected"] = r / c if reciprocal else r * c
    relative = np.hypot(s / r, u / c)
    data["corrected_sigma"] = data.corrected * relative
    data["proton_ratio"] = 1 / r if reciprocal else r
    data["proton_sigma"] = data.proton_ratio * (s / r)
    data["proton_corrected"] = data.proton_ratio * c
    data["proton_corrected_sigma"] = data.proton_corrected * relative
    if not np.isfinite(data.select_dtypes("number")).all().all():
        raise ValueError("Computed values overflowed. Check units.")
    return data.sort_values("central_electrodes").reset_index(drop=True)


def fit_lengths(data: pd.DataFrame):
    """Weighted least squares with supplied absolute one-sigma errors."""
    result = data.copy()
    n = data.central_electrodes.to_numpy()
    if len(np.unique(n)) < 3:
        raise ValueError("Three lengths are needed for a residual check.")
    X = np.column_stack((np.ones(len(n)), n))
    fits = []
    for series, name in [
        ("proton_ratio", "proton_sigma"),
        ("proton_corrected", "proton_corrected_sigma"),
    ]:
        y = data[series].to_numpy()
        sigma = data[name].to_numpy()
        A = X / sigma[:, None]
        q, r = np.linalg.qr(A, mode="reduced")
        beta = np.linalg.solve(r, q.T @ (y / sigma))
        inv = np.linalg.inv(r)
        cov = inv @ inv.T
        residual = y - X @ beta
        result[series + "_fit"] = X @ beta
        result[series + "_residual"] = residual
        result[series + "_pull"] = residual / sigma
        ss = float(np.sum((residual / sigma) ** 2))
        dof = len(n) - 2
        fits.append(
            dict(
                series=series,
                intercept=beta[0],
                slope=beta[1],
                sigma_intercept=np.sqrt(cov[0, 0]),
                sigma_slope=np.sqrt(cov[1, 1]),
                covariance=cov[0, 1],
                chi_square=ss,
                dof=dof,
                p_value=chi2.sf(ss, dof),
            )
        )
    return result, pd.DataFrame(fits)

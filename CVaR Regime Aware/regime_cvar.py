"""Forecast-input adapter for the existing finite-scenario CVaR MPO solvers.

Expected returns and loss scenarios are separate inputs: changing a mean forecast
never translates or rescales the scenario distribution used to measure CVaR.
"""
from __future__ import annotations"""Regime-aware and regime-switching policies for the CVaR MPO solver.

Expected returns and loss scenarios are separate inputs: changing a mean forecast
never translates or rescales the scenario distribution used to measure CVaR.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'CVaR MPO and Scenarios'))
import cvar_mpo as cvar

POLICIES = ('min_cvar', 'matched_return')
SOURCES = ('HMM', 'DCC GARCH', 'DCC Hybrid')
UPPER = (1., 1., .2)
MAX_SHARPE_ANNUAL_RF = .04


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (Path, pd.Timestamp)):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic checkpoints prevent a failed/interrupted write being reused.
    pending = path.with_suffix(path.suffix+'.tmp')
    pending.write_text(json.dumps(value, default=plain, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    pending.replace(path)


def load_returns(path):
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    if set(frame.columns) != set(cvar.ASSETS):
        raise ValueError(f'{path}: expected Equity, Bond and BTC columns')
    frame = frame.loc[:, list(cvar.ASSETS)].astype(float)
    if (frame.empty or not isinstance(frame.index, pd.DatetimeIndex)
            or frame.index.hasnans or frame.index.has_duplicates
            or not frame.index.is_monotonic_increasing or frame.index.tz is not None
            or not frame.index.equals(frame.index.normalize())
            or not np.isfinite(frame.to_numpy()).all() or (frame <= -1).any().any()):
        raise ValueError(f'{path}: invalid dates or simple returns')
    return frame


def validate_forecast(scenarios, expected_returns, holding_days):
    values = np.asarray(scenarios, float)
    if (values.ndim != 3 or values.shape[0] < 2 or values.shape[1] < 1
            or values.shape[2] != 3 or not np.isfinite(values).all()
            or (values <= -1).any()):
        raise ValueError('Require finite (scenario, period, 3) simple returns greater than -1')
    means = np.asarray(expected_returns, float)
    if (means.shape != values.shape[1:] or not np.isfinite(means).all()
            or (means <= -1).any()):
        raise ValueError('Expected returns must be finite (period, 3) simple returns greater than -1')
    days = np.asarray(holding_days)
    if (days.shape != (values.shape[1],) or not np.issubdtype(days.dtype, np.integer)
            or (days < 1).any()):
        raise ValueError('Provide a positive integer holding-day count per stage')
    return values, means, days


def max_sharpe_reference(scenarios, expected_returns, holding_days, *, upper=UPPER,
                         annual_risk_free=MAX_SHARPE_ANNUAL_RF):
    """Original multistart Sharpe/floor formula, with an explicit mean forecast.

    Covariance comes from each native scenario ensemble. This is the only
    extension of the reference used by cvar_mpo.optimize_matched_cvar, whose
    public wrapper intentionally requires native scenario sample means.
    The effective annual risk-free rate is compounded over each holding period.
    """
    values, means, days = validate_forecast(scenarios, expected_returns, holding_days)

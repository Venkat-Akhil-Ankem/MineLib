"""
src/utils/npv.py
────────────────
Net Present Value (NPV) calculation utilities for mine scheduling.

NPV formula for production scheduling:
    NPV = Σ_{t=1}^{T} Σ_{b ∈ B_t} v_b / (1 + r)^t

Where:
  v_b  = economic value of block b
  r    = discount rate per period
  B_t  = set of blocks extracted in period t
  T    = total number of periods
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


def discount_factor(rate: float, period: int, base: int = 1) -> float:
    """
    Compute the discount factor for a given period.

    Parameters
    ----------
    rate : float
        Discount rate per period (e.g., 0.10 for 10%).
    period : int
        The period number (1-indexed by default).
    base : int
        Period index base (1 = first period is year 1).

    Returns
    -------
    float
        1 / (1 + rate)^(period - base + 1)
    """
    return 1.0 / (1.0 + rate) ** (period - base + 1)


def discount_factors_array(rate: float, n_periods: int) -> np.ndarray:
    """
    Compute discount factors for all periods.

    Parameters
    ----------
    rate : float
        Annual discount rate.
    n_periods : int
        Total number of periods.

    Returns
    -------
    np.ndarray of shape (n_periods,)
        discount_factors[t] = 1 / (1+r)^(t+1)  for t = 0..n_periods-1
    """
    return np.array([1.0 / (1.0 + rate) ** (t + 1) for t in range(n_periods)])


def compute_npv(
    schedule: Dict[int, Dict[int, str]],
    block_values: Dict[int, float],
    discount_rate: float,
    n_periods: int,
) -> float:
    """
    Compute total NPV of a PCPSP schedule.

    Parameters
    ----------
    schedule : Dict[int, Dict[int, str]]
        schedule[block_id][period] = destination
    block_values : Dict[int, float]
        block_id → economic value (for the given destination).
    discount_rate : float
        Discount rate per period.
    n_periods : int
        Total periods (used to validate period indices).

    Returns
    -------
    float
        Total discounted NPV.
    """
    disc = discount_factors_array(discount_rate, n_periods)
    npv = 0.0
    for bid, period_dest in schedule.items():
        for t, dest in period_dest.items():
            if 0 <= t < n_periods:
                val = block_values.get(bid, 0.0)
                npv += val * disc[t]
    return npv


def compute_period_cashflows(
    schedule: Dict[int, Dict[int, str]],
    block_values: Dict[int, float],
    discount_rate: float,
    n_periods: int,
) -> np.ndarray:
    """
    Compute discounted and undiscounted cash flows per period.

    Returns
    -------
    np.ndarray of shape (n_periods, 2)
        Column 0: undiscounted cash flow per period
        Column 1: discounted cash flow per period
    """
    disc = discount_factors_array(discount_rate, n_periods)
    cashflows = np.zeros((n_periods, 2))

    for bid, period_dest in schedule.items():
        for t, dest in period_dest.items():
            if 0 <= t < n_periods:
                val = block_values.get(bid, 0.0)
                cashflows[t, 0] += val              # undiscounted
                cashflows[t, 1] += val * disc[t]    # discounted

    return cashflows


def compute_mining_tonnage_per_period(
    schedule: Dict[int, Dict[int, str]],
    block_tonnages: Dict[int, float],
    n_periods: int,
) -> np.ndarray:
    """
    Compute total mining tonnage per period.

    Returns
    -------
    np.ndarray of shape (n_periods,)
    """
    tonnage = np.zeros(n_periods)
    for bid, period_dest in schedule.items():
        for t, dest in period_dest.items():
            if 0 <= t < n_periods:
                tonnage[t] += block_tonnages.get(bid, 0.0)
    return tonnage

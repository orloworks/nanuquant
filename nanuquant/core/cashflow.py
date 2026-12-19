"""Returns of an account with external cash flows (deposits and withdrawals).

A deposit is not a gain, so the plain return of an account's value misstates
performance whenever money moves in or out. This module provides the standard
measures:

- :func:`twr`: time-weighted return, geometric linking of sub-period returns, which
  removes the effect of the flows (the manager's performance);
- :func:`mwr`: money-weighted return, the internal rate of return of the flows (the
  investor's experience);
- :func:`modified_dietz` and :func:`simple_dietz`: one-period approximations of the
  money-weighted return that need no root finding;
- :func:`annualize`: turn a total return over a number of days into an annual rate.

References
----------
- Dietz, P. O. (1966). *Pension Funds: Measuring Investment Performance*. Free Press.
- CFA Institute (2020). *Global Investment Performance Standards (GIPS)*.
- Press, W. H. et al. (2007). *Numerical Recipes*, 3rd ed., section 9.4 (safeguarded
  Newton-Raphson, ``rtsafe``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, datetime, time

import numpy as np
import numpy.typing as npt
import polars as pl

_SECONDS_PER_YEAR = 365.25 * 86400.0

# Rates at which the NPV is evaluated, from near total loss to +1e8 %; the IRRs searched
# for lie in this range.
_RATE_GRID = (
    -0.999999, -0.99999, -0.9999, -0.999, -0.99, -0.9, -0.75, -0.5, -0.25, 0.0,
    0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0, 1e3, 1e4, 1e6,
)  # fmt: skip
_GUESS = 0.1  # of several IRRs, the one nearest this rate is returned


def _vector(values: npt.ArrayLike | pl.Series, name: str) -> npt.NDArray[np.float64]:
    """A 1-D float array; a missing value (null) becomes NaN."""
    if isinstance(values, pl.Series):
        values = values.cast(pl.Float64).fill_null(float("nan")).to_numpy()
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {v.shape}")
    return v


def _dietz(start_value: float, end_value: float, flows: np.ndarray, weights: np.ndarray) -> float:
    for name, x in (("start_value", start_value), ("end_value", end_value)):
        if not math.isfinite(x):
            raise ValueError(f"{name} must be finite, got {x}")
    if not np.all(np.isfinite(flows)):
        raise ValueError("flows must be finite")
    denominator = start_value + float(weights @ flows)
    # Average capital at or near zero: the return is undefined, not huge.
    scale = abs(start_value) + float(np.abs(flows).sum())
    if denominator <= 1e-12 * scale or denominator <= 0:
        return float("nan")
    return (end_value - start_value - float(flows.sum())) / denominator


def modified_dietz(
    start_value: float,
    end_value: float,
    flows: npt.ArrayLike | pl.Series,
    flow_days: npt.ArrayLike | pl.Series,
    period_days: float,
) -> float:
    """Modified Dietz return of one period with external cash flows.

    ``R = (EMV - BMV - sum(F_i)) / (BMV + sum(w_i F_i))``, with
    ``w_i = (period_days - flow_days_i) / period_days``: the gain over the capital
    invested on average during the period, each flow weighted by the fraction of the
    period it was invested.

    Parameters
    ----------
    start_value, end_value : float
        Account value at the start (BMV) and end (EMV) of the period; the end value
        includes the flows.
    flows : array-like or pl.Series
        External flows into the account: a deposit is positive, a withdrawal negative.
    flow_days : array-like or pl.Series
        Day offset of each flow from the start of the period, in ``[0, period_days]``.
        A flow at day 0 is invested for the whole period (weight 1); at
        ``period_days``, not at all (weight 0).
    period_days : float
        Length of the period in days (any consistent unit works).

    Returns
    -------
    float
        Return of the period as a fraction, not annualised. NaN when the average
        invested capital (the denominator) is zero, negative or negligible
        (``<= 1e-12 * (|BMV| + sum|F_i|)``): the return is undefined there.

    Raises
    ------
    ValueError
        If ``flows`` and ``flow_days`` differ in length, a value is not finite,
        ``period_days <= 0`` or a flow day lies outside ``[0, period_days]``.

    Examples
    --------
    >>> round(modified_dietz(1000.0, 1200.0, [100.0], [15], 30), 10)
    0.0952380952
    >>> modified_dietz(1000.0, 1100.0, [], [], 30)
    0.1
    """
    f = _vector(flows, "flows")
    d = _vector(flow_days, "flow_days")
    if f.shape != d.shape:
        raise ValueError(f"flows and flow_days differ in length: {f.shape[0]} vs {d.shape[0]}")
    if not (math.isfinite(period_days) and period_days > 0):
        raise ValueError(f"period_days must be positive, got {period_days}")
    if not np.all((d >= 0) & (d <= period_days)):
        raise ValueError(f"flow_days must lie in [0, {period_days}]")
    return _dietz(start_value, end_value, f, (period_days - d) / period_days)


def simple_dietz(
    start_value: float,
    end_value: float,
    flows: npt.ArrayLike | pl.Series,
) -> float:
    """Simple (original) Dietz return: every flow is assumed to arrive mid-period.

    ``R = (EMV - BMV - sum(F_i)) / (BMV + 0.5 * sum(F_i))``, the Modified Dietz
    formula with every weight 0.5.

    Parameters
    ----------
    start_value, end_value : float
        Account value at the start and end of the period (the end value includes the
        flows).
    flows : array-like or pl.Series
        External flows: a deposit is positive, a withdrawal negative.

    Returns
    -------
    float
        Return of the period as a fraction, not annualised. NaN when the denominator
        is zero, negative or negligible, as in :func:`modified_dietz`.

    Raises
    ------
    ValueError
        If a value is not finite.

    Examples
    --------
    >>> round(simple_dietz(1000.0, 1200.0, [100.0]), 10)
    0.0952380952
    """
    f = _vector(flows, "flows")
    return _dietz(start_value, end_value, f, np.full(f.shape, 0.5))


def annualize(total_return: float, days: float, days_per_year: float = 365.25) -> float:
    """Annualise a total return earned over ``days`` calendar days.

    ``(1 + R) ** (days_per_year / days) - 1``, computed as
    ``expm1(log1p(R) * days_per_year / days)`` to keep precision for small returns.

    Parameters
    ----------
    total_return : float
        Total (cumulative) return over the period, as a fraction.
    days : float
        Length of the period in days.
    days_per_year : float, default 365.25
        Days in a year, in the same unit as ``days`` (365.25 for calendar days, 252 for
        trading days).

    Returns
    -------
    float
        Annualised return. A total return of -100% or worse gives -1 (total loss stays
        total loss); NaN in gives NaN out; an overflowing rate gives ``inf``.

    Raises
    ------
    ValueError
        If ``days`` or ``days_per_year`` is not positive.

    Notes
    -----
    GIPS advises against annualising the return of a period shorter than a year: it
    extrapolates a short run as if it would repeat. This function does not enforce
    that; a shorter period is annualised like any other.

    Examples
    --------
    >>> round(annualize(0.21, 730.5), 12)
    0.1
    >>> annualize(-1.5, 100)
    -1.0
    """
    if not (days > 0 and days_per_year > 0):
        raise ValueError(f"days and days_per_year must be positive, got {days}, {days_per_year}")
    if total_return <= -1:
        return -1.0
    try:
        return math.expm1(math.log1p(total_return) * days_per_year / days)
    except OverflowError:
        return math.inf


def twr(
    values: npt.ArrayLike | pl.Series,
    transfers: npt.ArrayLike | pl.Series | None = None,
) -> float:
    """Time-weighted return: geometric linking of flow-adjusted sub-period returns.

    ``TWR = prod_t (V_t - F_t) / V_{t-1} - 1``: each period's growth is measured on
    the value before that period's flow, so deposits and withdrawals do not count as
    performance.

    Parameters
    ----------
    values : array-like or pl.Series
        Account value at the end of each day, after that day's flow.
    transfers : array-like or pl.Series, optional
        Flow on each day, same length as ``values``: a deposit is positive, a
        withdrawal negative. None means no flows; a missing transfer (null or NaN)
        is 0.

    Returns
    -------
    float
        Total time-weighted return over the whole span (not annualised). 0.0 when there
        are fewer than two values or the first value is not a positive finite number.
        NaN when a period's growth factor ``(V_t - F_t) / V_{t-1}`` is negative, or an
        account value is negative: the flows do not fit the values.

    Raises
    ------
    ValueError
        If ``transfers`` differs in length from ``values`` or a transfer is infinite.

    Notes
    -----
    A missing value (null, NaN or infinite) is linked across: the period runs from the
    last valid value to the next one, and the flows of the missing days count as
    flows of that period. Flows after the last valid value are ignored.

    A value of 0 (the account emptied) ends the chain's capital: if it was a loss (a
    factor of 0), the result is -1 from then on; periods that start from 0 have no
    capital at risk and are skipped.

    Examples
    --------
    >>> round(twr([10000, 10500, 15200, 14800], [0, 0, 5000, -2000]), 10)
    0.1273684211
    >>> round(twr([100, 200], [0, 100]), 12)  # a deposit alone earns nothing
    0.0
    >>> round(twr([100, float("nan"), 110]), 12)  # linked across the missing day
    0.1
    """
    v = _vector(values, "values")
    if transfers is None:
        f = np.zeros_like(v)
    else:
        f = _vector(transfers, "transfers")
        if f.shape != v.shape:
            raise ValueError(
                f"transfers length ({f.shape[0]}) must match values length ({v.shape[0]})"
            )
        if np.isinf(f).any():
            raise ValueError("transfers must be finite or missing")
        f = np.nan_to_num(f, nan=0.0)
    if len(v) < 2 or not (math.isfinite(v[0]) and v[0] > 0):
        return 0.0

    growth, prev, pending = 1.0, float(v[0]), 0.0
    for curr, flow in zip(v[1:].tolist(), f[1:].tolist(), strict=True):
        pending += flow
        if not math.isfinite(curr):
            continue  # missing: link the last valid value to the next one
        if curr < 0:
            return float("nan")
        if prev > 0:
            factor = (curr - pending) / prev
            if factor < 0:
                return float("nan")
            growth *= factor
        prev, pending = curr, 0.0
    return float(growth - 1.0)


def _as_datetime(d: date | datetime) -> datetime:
    if isinstance(d, datetime):
        return d
    if isinstance(d, date):
        return datetime.combine(d, time())
    raise TypeError(f"dates must be date or datetime values, got {type(d).__name__}")


def _npv(
    rate: float, amounts: npt.NDArray[np.float64], years: npt.NDArray[np.float64]
) -> tuple[float, float]:
    """NPV of the flows at ``rate`` and its derivative with respect to the rate."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        discount = (1.0 + rate) ** -years
        value = float(amounts @ discount)
        slope = float(-(amounts * years) @ discount / (1.0 + rate))
    return value, slope


def _solve_bracketed(
    amounts: npt.NDArray[np.float64],
    years: npt.NDArray[np.float64],
    a: float,
    fa: float,
    b: float,
    max_iterations: int,
    tolerance: float,
) -> float:
    """Newton-Raphson kept inside ``[a, b]``, bisecting when a step leaves or stalls."""
    lo, hi = (a, b) if fa < 0 else (b, a)  # NPV(lo) < 0 < NPV(hi)
    x = 0.1 if min(a, b) < 0.1 < max(a, b) else 0.5 * (a + b)
    step_old = step = abs(b - a)
    f, df = _npv(x, amounts, years)
    for _ in range(max_iterations):
        newton_ok = (
            math.isfinite(f)
            and math.isfinite(df)
            and df != 0
            and ((x - hi) * df - f) * ((x - lo) * df - f) < 0  # Newton stays in bracket
            and abs(2.0 * f) <= abs(step_old * df)  # and converges at least as fast as halving
        )
        step_old = step
        if newton_ok:
            step = f / df
            x -= step
        else:
            step = 0.5 * (hi - lo)
            x = lo + step
        if abs(step) <= tolerance * (1.0 + abs(x)):
            return x
        f, df = _npv(x, amounts, years)
        if f == 0:
            return x
        if f < 0:
            lo = x
        else:
            hi = x
    return x


def _exp_sum(c: npt.NDArray[np.float64], t: npt.NDArray[np.float64], u: float) -> float:
    """``sum_k c_k exp(-t_k u)`` times a positive factor that keeps it finite: same sign
    and same roots."""
    e = -t * u
    return float(c @ np.exp(e - e.max()))


def _bisect(c: npt.NDArray[np.float64], t: npt.NDArray[np.float64], a: float, b: float) -> float:
    fa = _exp_sum(c, t, a)
    for _ in range(200):
        mid = 0.5 * (a + b)
        if not a < mid < b:
            break
        fm = _exp_sum(c, t, mid)
        if fm == 0:
            return mid
        if (fm < 0) == (fa < 0):
            a, fa = mid, fm
        else:
            b = mid
    return 0.5 * (a + b)


def _root_separators(
    c: npt.NDArray[np.float64], t: npt.NDArray[np.float64], lo: float, hi: float
) -> list[float]:
    """Points of ``(lo, hi)`` that leave at most one root of ``h(u) = sum_k c_k exp(-t_k u)``
    between any two consecutive ones (with ``lo`` and ``hi``); ``t`` strictly increasing.

    Descartes' rule for exponential sums: ``h`` has at most ``V`` real roots, ``V`` the
    sign changes of ``c``. With ``tau`` between the two times of a sign change,
    ``d/du [exp(tau u) h(u)] = exp(tau u) sum_k c_k (tau - t_k) exp(-t_k u)``, a sum
    with ``V - 1`` sign changes, and by Rolle it has a root between any two roots of
    ``h``. Its roots, found the same way down to a sum with no sign change (no root),
    are the separators.
    """
    levels = []
    while True:
        flips = np.flatnonzero(np.diff(np.sign(c)) != 0)
        if flips.size < 2:  # at most one root below: the next level has none
            break
        k = int(flips[0])
        c = c * (0.5 * (t[k] + t[k + 1]) - t)
        c = c / np.abs(c).max()  # a positive scale: keeps the coefficients in range
        keep = c != 0
        c, t = c[keep], t[keep]
        levels.append((c, t))

    roots: list[float] = []  # the deepest level has at most one root: no separators
    for c, t in reversed(levels):
        points = [lo, *roots, hi]
        values = [_exp_sum(c, t, u) for u in points]
        roots = [p for p, v in zip(points[1:-1], values[1:-1], strict=True) if v == 0]
        roots += [
            _bisect(c, t, a, b)
            for a, b, fa, fb in zip(points, points[1:], values, values[1:], strict=False)
            if (fa < 0 < fb) or (fb < 0 < fa)
        ]
        roots.sort()
    return roots


def mwr(
    amounts: npt.ArrayLike | pl.Series,
    dates: Sequence[date | datetime] | pl.Series,
    *,
    max_iterations: int = 100,
    tolerance: float = 1e-10,
) -> float:
    """Money-weighted return: the annualised internal rate of return of the flows.

    Finds ``r`` with ``sum_k CF_k (1 + r) ** -t_k = 0``, where ``t_k`` is the time of
    flow ``k`` in years (of 365.25 days) after the earliest flow.

    Parameters
    ----------
    amounts : array-like or pl.Series
        Flows from the investor's side: an investment (deposit) is negative, money
        received (a withdrawal, and the final account value) is positive.
    dates : sequence of date or datetime, or pl.Series
        Date of each flow, same length as ``amounts``; any order.
    max_iterations : int, default 100
        Iteration limit for the root finder.
    tolerance : float, default 1e-10
        Convergence tolerance on the rate, relative to ``1 + |r|``.

    Returns
    -------
    float
        Annualised rate as a fraction. 0.0 for fewer than two flows. When every flow is
        on the same date, the simple ratio ``received / invested - 1`` (0.0 if nothing
        was invested), as there is no time to annualise over. 0.0 when the flows cancel
        on every date, since every rate is then an IRR.

    Raises
    ------
    ValueError
        If ``amounts`` and ``dates`` differ in length or an amount is not finite.

    Notes
    -----
    Every IRR between -99.9999% and +1e8% a year is found, and the one nearest 10% is
    returned (flows that change sign more than once can have several). In
    ``u = log(1 + r)`` the NPV is a sum of exponentials, ``sum_k CF_k exp(-t_k u)``,
    with at most as many roots as its flows have sign changes (Descartes' rule). When
    that is two or more, the extrema that separate the roots are located first, from
    the roots of the derivative (themselves separated the same way, one sign change
    fewer at each level), so two roots close together are never missed. The NPV is
    then evaluated at those points and on a fixed grid of rates, and each interval with
    a sign change is solved by Newton-Raphson with a bracketing safeguard (a step that
    leaves the bracket or shrinks too slowly becomes a bisection; ``rtsafe`` in
    Numerical Recipes).

    The Modified Dietz fallback applies exactly when no sign change is found: the NPV
    has no root in that range (every flow has the same sign, nothing is ever received,
    or the IRR is beyond +1e8%), its only roots are where it touches zero without
    crossing (a double root) and it does not evaluate to exactly 0 there, or its roots
    are at rates where the NPV overflows (near -100% over a long span). The function
    then returns the Modified Dietz return of the flows over their span, annualised
    (-1.0 for a total loss, NaN when the average invested capital is not positive). The
    result does not say which method produced it; check the flows when that matters.

    Examples
    --------
    >>> from datetime import date
    >>> round(mwr([-100.0, 110.0], [date(2023, 1, 1), date(2024, 1, 1)]), 6)  # 365 of 365.25 days
    0.100072
    >>> dates = [date(2023, 1, 1), date(2023, 7, 1), date(2024, 1, 1)]
    >>> round(mwr([-100.0, -50.0, 165.0], dates), 6)
    0.120574
    >>> mwr([-100.0, 0.0], [date(2023, 1, 1), date(2024, 1, 1)])  # no IRR: total loss
    -1.0
    """
    cf = _vector(amounts, "amounts")
    stamps = [_as_datetime(d) for d in (dates.to_list() if isinstance(dates, pl.Series) else dates)]
    if len(stamps) != len(cf):
        raise ValueError(f"dates length ({len(stamps)}) must match amounts length ({len(cf)})")
    if not np.all(np.isfinite(cf)):
        raise ValueError("amounts must be finite")
    if len(cf) < 2:
        return 0.0

    order = sorted(range(len(cf)), key=stamps.__getitem__)
    first = stamps[order[0]]
    cf = cf[order]
    years = np.array([(stamps[i] - first).total_seconds() for i in order]) / _SECONDS_PER_YEAR
    if years[-1] == 0:
        invested = float(-cf[cf < 0].sum())
        return 0.0 if invested == 0 else float(cf[cf > 0].sum()) / invested - 1.0

    # Merge flows on the same date: the root isolation needs distinct times.
    times, at = np.unique(years, return_inverse=True)
    merged = np.bincount(at, weights=cf)
    nonzero = merged != 0
    if not nonzero.any():
        return 0.0  # the flows cancel on every date: every rate is a root
    lo, hi = math.log1p(_RATE_GRID[0]), math.log1p(_RATE_GRID[-1])
    separators = _root_separators(merged[nonzero], times[nonzero], lo, hi)
    rates = sorted({*_RATE_GRID, *(math.expm1(u) for u in separators)})

    npv = [_npv(r, cf, years)[0] for r in rates]
    roots = [r for r, v in zip(rates, npv, strict=True) if v == 0]
    for a, b, fa, fb in zip(rates, rates[1:], npv, npv[1:], strict=False):
        if math.isfinite(fa) and math.isfinite(fb) and ((fa < 0 < fb) or (fb < 0 < fa)):
            roots.append(_solve_bracketed(cf, years, a, fa, b, max_iterations, tolerance))
    if roots:
        return min(roots, key=lambda r: abs(r - _GUESS))

    # No IRR: the money-weighted return of the flows, as Modified Dietz (the account
    # starts and ends at 0; investing is a deposit, so the flows into it are -cf).
    span = float(years[-1]) * 365.25
    total = modified_dietz(0.0, 0.0, -cf, years * 365.25, span)
    return total if math.isnan(total) else annualize(total, span)

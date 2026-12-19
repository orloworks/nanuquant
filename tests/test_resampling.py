"""xoshiro128** and the resampling tests built on it."""

from __future__ import annotations

import math
import time

import numpy as np
import polars as pl
import pytest
from scipy import stats

import nanuquant as nq
from nanuquant._rng import Xoshiro128, Xoshiro128Array, splitmix64
from nanuquant.advanced import resampling
from nanuquant.advanced.resampling import _resample_indices
from nanuquant.exceptions import BenchmarkMismatchError, EmptySeriesError, InsufficientDataError

NAN = float("nan")

# Deterministic inputs: integer arithmetic then one division, so every port builds the same doubles.
R = np.array([((i * 37) % 101 - 48) / 4000.0 for i in range(150)])
B = np.array([((i * 53) % 97 - 46) / 5000.0 for i in range(150)])
AR = np.zeros(300)
for _i in range(1, 300):
    AR[_i] = 0.8 * AR[_i - 1] + ((_i * 61) % 89 - 44) / 3000.0
CANDIDATES = np.stack([R, B, (R + B) / 2 + 0.0004])
# Shifted so the pinned p-values sit mid-range rather than at 0.
MULTI = CANDIDATES - 0.0006


# --- xoshiro128** (vectors from the reference C, compiled) -----------------------------------


def test_xoshiro_core_matches_c():
    g = Xoshiro128(0)
    g._s = [1, 2, 3, 4]
    assert [g.next() for _ in range(8)] == [
        11520,
        0,
        5927040,
        70819200,
        2031721883,
        1637235492,
        1287239034,
        3734860849,
    ]


def test_xoshiro_seeding_chain_matches_c():
    # Stream i: splitmix64(42, i) seeds a splitmix64 stream; two outputs, low word first.
    assert [splitmix64(42, i) for i in range(3)] == [
        -4767286540954276203,
        2949826092126892291,
        5139283748462763858,
    ]
    want = {
        0: ([1695576580, 1474427578, 4273094741, 4104900931], [1552505907, 4113083374]),
        1: ([437952942, 4237892554, 727182973, 1325695655], [1961968943, 694432402]),
        2: ([1483029835, 1615464, 656682557, 3408877240], [715138048, 1651189038]),
    }
    for i, (state, first) in want.items():
        g = Xoshiro128(splitmix64(42, i))
        assert g._s == state
        assert [g.next(), g.next()] == first


def test_xoshiro_draws_match_c():
    seed = splitmix64(42, 0)
    g = Xoshiro128(seed)
    assert [g.next_double() for _ in range(5)] == [
        0.36147095231452464,
        0.9293785172014063,
        0.5228126922545738,
        0.5430975321621496,
        0.19724951029473814,
    ]
    for bound, want in [
        (10, [7, 4, 7, 1, 2]),
        (16, [3, 14, 5, 1, 0]),
        (1000000007, [552505900, 113083346, 991650336, 245463378, 109436487]),
        (1073741825, [478764082, 891857899, 770424882, 97979742, 961952858]),
        # Rejects about half of all draws: two of these five redraw.
        (2**31 + 1, [1965599725, 1844166708, 97979743, 961952859, 185102481]),
    ]:
        g = Xoshiro128(seed)
        assert [g.next_int(bound) for _ in range(5)] == want
    items = list(range(10))
    Xoshiro128(seed).shuffle(items)
    assert items == [8, 0, 1, 6, 3, 4, 2, 5, 9, 7]
    with pytest.raises(ValueError):
        Xoshiro128(seed).next_int(0)
    with pytest.raises(ValueError):
        Xoshiro128Array([1]).next_int(2**32)


def test_xoshiro_vector_streams_match_scalar():
    seeds = [splitmix64(9, s) for s in range(64)] + [0, -1, 2**63 - 1, -(2**63)]
    vec = Xoshiro128Array(seeds)
    scalars = [Xoshiro128(s) for s in seeds]
    per_stream = np.arange(1, len(seeds) + 1, dtype=np.int64) * 7919
    some = np.arange(0, len(seeds), 3)
    for step in range(300):
        if step % 7 == 6:
            got = vec.next_int(2**31 + 1, some)
            want = [scalars[i].next_int(2**31 + 1) for i in some]
        elif step % 5 == 4:
            got = vec.next_int(per_stream)
            want = [g.next_int(int(b)) for g, b in zip(scalars, per_stream, strict=True)]
        elif step % 3 == 2:
            got = vec.next_double()
            want = [g.next_double() for g in scalars]
        else:
            bound = [10, 2**31 + 1, 1000000007, 2**32 - 1][step % 4]
            got = vec.next_int(bound)
            want = [g.next_int(bound) for g in scalars]
        assert got.tolist() == want


# --- resampling schemes ---------------------------------------------------------------------


def _scalar_indices(stream: int, seed: int, length: int, pool: int, method: str, block: float):
    """The documented draw order, one stream at a time: what a port must reproduce."""
    g = Xoshiro128(splitmix64(seed, stream))
    out: list[int] = []
    for t in range(length):
        if method == "iid":
            out.append(g.next_int(pool))
        elif method == "circular":
            out.append(g.next_int(pool) if t % int(block) == 0 else (out[-1] + 1) % pool)
        elif t == 0 or g.next_double() < 1.0 / block:
            out.append(g.next_int(pool))
        else:
            out.append((out[-1] + 1) % pool)
    return out


@pytest.mark.parametrize(
    ("method", "block"), [("iid", 1.0), ("circular", 4.0), ("stationary", 3.7)]
)
def test_resample_indices_follow_documented_draw_order(method, block):
    idx = _resample_indices(20, 37, 11, method, block, seed=5)
    for s in range(20):
        assert idx[s].tolist() == _scalar_indices(s, 5, 37, 11, method, block)


def test_stationary_mean_block_length():
    for size in (3.0, 10.0):
        idx = _resample_indices(200, 1000, 100_000, "stationary", size, seed=1)
        starts = 200 + np.count_nonzero(idx[:, 1:] != (idx[:, :-1] + 1) % 100_000)
        assert idx.size / starts == pytest.approx(size, rel=0.03)


@pytest.mark.parametrize(("method", "block"), [("circular", 7.0), ("stationary", 7.0)])
def test_blocks_wrap_so_every_period_is_drawn_equally(method, block):
    pool = 50
    counts = np.bincount(_resample_indices(4000, pool, pool, method, block, 3).ravel(), None, pool)
    # Without the wrap, the last periods could only be reached by blocks starting near them.
    assert np.abs(counts / 4000 - 1).max() < 0.1


def _naive_block_length(x) -> tuple[float, float]:
    """Politis & White (2004) with the Patton, Politis & White (2009) constants, by loops."""
    x = [float(v) for v in x]
    n = len(x)
    xbar = math.fsum(x) / n
    e = [v - xbar for v in x]

    def gamma(k: int) -> float:
        return math.fsum(e[t] * e[t + abs(k)] for t in range(n - abs(k))) / n

    def flat_top(s: float) -> float:
        s = abs(s)
        return 1.0 if s <= 0.5 else 2.0 * (1.0 - s) if s <= 1.0 else 0.0

    k_n = max(5, math.ceil(math.sqrt(math.log10(n))))
    m_max = math.ceil(math.sqrt(n)) + k_n
    critical = 2.0 * math.sqrt(math.log10(n) / n)
    big_m = m_max
    for m in range(1, m_max - k_n + 1):
        if all(abs(gamma(m + j) / gamma(0)) < critical for j in range(1, k_n + 1)):
            big_m = min(2 * m, m_max)
            break
    lags = range(-big_m, big_m + 1)
    g_big = math.fsum(flat_top(k / big_m) * abs(k) * gamma(k) for k in lags)
    g_0 = math.fsum(flat_top(k / big_m) * gamma(k) for k in lags)
    cap = math.ceil(min(3 * math.sqrt(n), n / 3))
    b_sb = (2 * g_big**2 / (2 * g_0**2)) ** (1 / 3) * n ** (1 / 3)
    b_cb = (2 * g_big**2 / (4 / 3 * g_0**2)) ** (1 / 3) * n ** (1 / 3)
    return min(b_sb, cap), min(b_cb, cap)


def test_optimal_block_length_matches_the_paper():
    rng = np.random.default_rng(2)
    for x in (R, B, AR, rng.normal(0, 1, 1000), rng.normal(0, 1, 40), np.cumsum(R)):
        got = nq.optimal_block_length(pl.Series(x))
        want = _naive_block_length(x)
        assert got.stationary == pytest.approx(want[0], rel=1e-12)
        assert got.circular == pytest.approx(want[1], rel=1e-12)


def test_optimal_block_length_grows_with_persistence():
    rng = np.random.default_rng(11)
    lengths = []
    for phi in (0.0, 0.5, 0.9):
        e = rng.normal(0, 0.01, 2000)
        x = np.empty_like(e)
        x[0] = e[0]
        for t in range(1, x.shape[0]):
            x[t] = phi * x[t - 1] + e[t]
        lengths.append(nq.optimal_block_length(pl.Series(x)).stationary)
    assert lengths[0] < lengths[1] < lengths[2]


def test_optimal_block_length_edges():
    assert nq.optimal_block_length(pl.Series([0.5] * 30)) == (1.0, 1.0)
    assert nq.optimal_block_length(pl.Series([0.0] * 30)) == (1.0, 1.0)
    assert nq.optimal_block_length(pl.Series([NAN, *B, None])) == nq.optimal_block_length(
        pl.Series(B)
    )
    with pytest.raises(InsufficientDataError):
        nq.optimal_block_length(pl.Series(R[:10]))
    nq.optimal_block_length(pl.Series(R[:11]))


# --- mean difference --------------------------------------------------------------------------


def test_bootstrap_mean_difference_pinned():
    res = nq.bootstrap_mean_difference(pl.Series(R), pl.Series(B), n_resamples=500)
    assert res.n == 150
    assert res.mean_difference == pytest.approx(float(np.mean(R - B)), rel=1e-12)
    assert res.annualised_difference == pytest.approx(res.mean_difference * 252, rel=1e-12)
    assert res.block_length == pytest.approx(
        nq.optimal_block_length(pl.Series(R - B)).stationary, rel=1e-12
    )
    assert res.ci_lower < res.mean_difference < res.ci_upper
    assert res == nq.bootstrap_mean_difference(pl.Series(R), pl.Series(B), n_resamples=500)


def test_bootstrap_mean_difference_detects_an_edge():
    rng = np.random.default_rng(3)
    base = rng.normal(0, 0.01, 250)
    better = base + rng.normal(0.002, 0.01, 250)  # mean edge of 0.2 sigma
    res = nq.bootstrap_mean_difference(pl.Series(better), pl.Series(base), n_resamples=999)
    assert res.p_value < 0.05
    assert res.ci_lower > 0


def test_bootstrap_mean_difference_edges():
    s, b = pl.Series(R), pl.Series(B)
    gappy = nq.bootstrap_mean_difference(
        pl.Series([NAN, *R, 0.01]), pl.Series([0.0, *B, None]), n_resamples=50
    )
    assert gappy == nq.bootstrap_mean_difference(s, b, n_resamples=50)
    with pytest.raises(BenchmarkMismatchError):
        nq.bootstrap_mean_difference(s, b[:-1])
    with pytest.raises(InsufficientDataError):
        nq.bootstrap_mean_difference(s[:10], b[:10])  # automatic block needs 11
    assert nq.bootstrap_mean_difference(s[:3], b[:3], block_length=2, n_resamples=9).n == 3
    with pytest.raises(InsufficientDataError):
        nq.bootstrap_mean_difference(s[:1], b[:1], method="iid")
    with pytest.raises(ValueError):
        nq.bootstrap_mean_difference(s, b, method="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        nq.bootstrap_mean_difference(s, b, block_length=0)
    with pytest.raises(ValueError):
        nq.bootstrap_mean_difference(s, b, n_resamples=0)
    with pytest.raises(ValueError):
        nq.bootstrap_mean_difference(s, b, confidence=1.0)
    # A constant positive edge is never lost; a zero edge never shows.
    zero = pl.Series([0.0] * 40)
    sure = nq.bootstrap_mean_difference(pl.Series([0.5] * 40), zero, n_resamples=99)
    assert (sure.p_value, sure.ci_lower, sure.ci_upper) == pytest.approx(
        (0.01, 0.5, 0.5), rel=1e-12
    )
    assert nq.bootstrap_mean_difference(zero, zero, n_resamples=99).p_value == 1.0
    first = nq.bootstrap_mean_difference(s, b, n_resamples=200, seed=1)
    assert first.p_value != nq.bootstrap_mean_difference(s, b, n_resamples=200, seed=2).p_value


# --- slices -----------------------------------------------------------------------------------


def test_slice_growth_bootstrap():
    res = nq.slice_growth_bootstrap([0.10, -0.05, 0.08, 0.12, 0.06], [63] * 5, n_resamples=999)
    logs = np.log1p([0.10, -0.05, 0.08, 0.12, 0.06])
    assert res.growth == pytest.approx(math.expm1(logs.mean()), rel=1e-12)
    assert res.ci_lower < res.growth < res.ci_upper
    good = nq.slice_growth_bootstrap([0.15, 0.12, 0.18, 0.10, 0.2, 0.14] * 2, [63] * 12)
    assert good.p_value < 0.01
    bad = nq.slice_growth_bootstrap([-0.1, 0.05, -0.08, 0.02], [63] * 4)
    assert bad.p_value > 0.5
    # A long slice weighs more than a short one.
    weighted = nq.slice_growth_bootstrap([0.2, -0.1], [200, 10], n_resamples=9)
    assert weighted.growth > 0.15


def test_path_permutation_matches_scalar_shuffles():
    growths = [0.3, -0.2, 0.1, -0.15, 0.25, -0.05, 0.2, 0.0]
    lengths = [60, 40, 63, 63, 50, 63, 70, 21]
    res = nq.path_permutation_drawdown(growths, lengths, n_permutations=300, seed=4)

    def depth(order: list[int]) -> float:
        level = peak = low = 0.0
        for i in order:
            level += math.log1p(growths[i]) * lengths[i] / 252
            peak = max(peak, level)
            low = min(low, level - peak)
        return low

    realised = depth(list(range(8)))
    no_deeper = 0
    for b in range(300):
        order = list(range(8))
        Xoshiro128(splitmix64(4, b)).shuffle(order)
        no_deeper += depth(order) >= realised - 1e-12
    assert res.p_value == (1 + no_deeper) / 301
    assert res.max_drawdown == pytest.approx(math.expm1(realised), rel=1e-12)
    assert res.max_drawdown < 0


def test_path_permutation_flags_a_suspiciously_smooth_order():
    # Alternating gains and losses never draw down far; most orders bunch the losses.
    growths = [0.3, -0.25] * 8
    assert nq.path_permutation_drawdown(growths, [63] * 16).p_value < 0.05
    bunched = [-0.25] * 8 + [0.3] * 8
    assert nq.path_permutation_drawdown(bunched, [63] * 16).p_value == 1.0
    # Without any loss every order ties at zero drawdown.
    flat = nq.path_permutation_drawdown([0.2, 0.1, 0.3], [63] * 3)
    assert (flat.p_value, flat.max_drawdown) == (1.0, 0.0)


def test_slice_function_edges():
    for fn in (nq.slice_growth_bootstrap, nq.path_permutation_drawdown):
        with pytest.raises(InsufficientDataError):
            fn([0.1], [63])
        with pytest.raises(InsufficientDataError):
            fn([], [])
        with pytest.raises(ValueError, match="must match"):
            fn([0.1, 0.2], [63])
        with pytest.raises(ValueError, match="at least 1"):
            fn([0.1, 0.2], [63, 0])
        with pytest.raises(ValueError, match="above -1"):
            fn(pl.Series([0.1, None]), [63, 63])
        with pytest.raises(ValueError, match="above -1"):
            fn([0.1, -1.0], [63, 63])
    with pytest.raises(ValueError):
        nq.slice_growth_bootstrap([0.1, 0.2], [63, 63], n_resamples=0)
    with pytest.raises(ValueError):
        nq.path_permutation_drawdown([0.1, 0.2], [63, 63], n_permutations=0)
    for lengths in ([63.9, 63], pl.Series([63, None]), [63, math.inf]):
        with pytest.raises(ValueError, match="whole number"):
            nq.slice_growth_bootstrap([0.1, 0.2], lengths)
    integral = nq.slice_growth_bootstrap([0.1, 0.2], [63.0, 21.0], n_resamples=9)
    assert integral == nq.slice_growth_bootstrap([0.1, 0.2], [63, 21], n_resamples=9)
    constant = nq.slice_growth_bootstrap([0.5] * 4, [63] * 4, n_resamples=99)
    assert (constant.p_value, constant.ci_lower, constant.ci_upper) == pytest.approx(
        (0.01, 0.5, 0.5), rel=1e-12
    )
    g, n = [0.1, -0.2, 0.15, -0.05, 0.3], [63] * 5
    once = nq.slice_growth_bootstrap(g, n, seed=1)
    assert once == nq.slice_growth_bootstrap(g, n, seed=1)
    assert once.p_value != nq.slice_growth_bootstrap(g, n, seed=2).p_value


# --- Reality Check, SPA, Romano-Wolf -----------------------------------------------------------


def _hansen_omega(row: list[float], block: float) -> float:
    """sqrt(gamma_0 + 2 sum_i kappa(n, i) gamma_i): Hansen's (2005) stationary-bootstrap
    long-run standard deviation of sqrt(n) * mean, by loops."""
    n, q = len(row), 1.0 / block
    m = math.fsum(row) / n
    e = [v - m for v in row]
    gam = [math.fsum(e[j] * e[j + i] for j in range(n - i)) / n for i in range(n)]
    kappa = [(n - i) / n * (1 - q) ** i + i / n * (1 - q) ** (n - i) for i in range(n)]
    return math.sqrt(gam[0] + 2 * math.fsum(kappa[i] * gam[i] for i in range(1, n)))


def _naive_multiple(x, n_resamples: int, block: float, seed: int):
    """White's RC, Hansen's SPA and the Romano-Wolf StepM written out from the papers, on the
    same stationary bootstrap indices the library draws."""
    x = [[float(v) for v in row] for row in x]
    k, n = len(x), len(x[0])
    idx = _resample_indices(n_resamples, n, n, "stationary", block, seed).tolist()
    means = [math.fsum(row) / n for row in x]
    omega = [_hansen_omega(row, block) for row in x]
    star = [[math.fsum(x[j][i] for i in idx[b]) / n for j in range(k)] for b in range(n_resamples)]
    root_n = math.sqrt(n)

    def p_of(count: int) -> float:
        return (1 + count) / (n_resamples + 1)

    # White (2000): V = max sqrt(n) mean, V* = max sqrt(n) (mean* - mean).
    v = max(root_n * m for m in means)
    rc = p_of(
        sum(
            max(root_n * (star[b][j] - means[j]) for j in range(k)) >= v for b in range(n_resamples)
        )
    )

    # Hansen (2005): fixed omega, floored statistic, three centrings.
    t_obs = max(max(root_n * means[j] / omega[j] for j in range(k)), 0.0)
    threshold = [-math.sqrt(omega[j] ** 2 / n * 2 * math.log(math.log(n))) for j in range(k)]
    centres = {
        "lower": [max(m, 0.0) for m in means],
        "consistent": [m if m >= threshold[j] else 0.0 for j, m in enumerate(means)],
        "upper": means,
    }
    spa = {}
    for name, g in centres.items():
        count = 0
        for b in range(n_resamples):
            t_star = max(max(root_n * (star[b][j] - g[j]) / omega[j] for j in range(k)), 0.0)
            count += t_star >= t_obs
        spa[name] = p_of(count)

    # Romano & Wolf (2005) StepM with the adjusted p-values of Romano & Wolf (2016).
    stats = [root_n * means[j] / omega[j] for j in range(k)]
    theta = [
        [root_n * (star[b][j] - means[j]) / omega[j] for j in range(k)] for b in range(n_resamples)
    ]
    order = sorted(range(k), key=lambda j: -stats[j])
    adjusted = [0.0] * k
    running = 0.0
    for step, j in enumerate(order):
        remaining = order[step:]
        count = sum(max(theta[b][i] for i in remaining) >= stats[j] for b in range(n_resamples))
        running = max(running, p_of(count))
        adjusted[j] = running
    return rc, v, spa, t_obs, adjusted, stats


@pytest.mark.parametrize(
    ("x", "block", "seed"),
    [
        (MULTI, 5.0, 42),
        (CANDIDATES, None, 7),
        (
            np.random.default_rng(4).normal(0.0, 1.0, (5, 120)) + [[0.3], [0], [-0.2], [0.1], [-1]],
            2.5,
            3,
        ),
    ],
    ids=["shifted", "auto-block", "mixed"],
)
def test_multiple_testing_matches_the_papers(x, block, seed):
    rc = nq.reality_check(x, n_resamples=300, block_length=block, seed=seed)
    spa = nq.spa_test(x, n_resamples=300, block_length=block, seed=seed)
    rw = nq.romano_wolf(x, n_resamples=300, block_length=block, seed=seed)
    if block is None:
        want_block = math.fsum(_naive_block_length(row)[0] for row in x) / len(x)
        assert rc.block_length == pytest.approx(want_block, rel=1e-12)
    assert rc.block_length == spa.block_length == rw.block_length
    p_rc, v, p_spa, t_obs, adjusted, stats = _naive_multiple(x, 300, rc.block_length, seed)
    assert rc.statistic == pytest.approx(v, rel=1e-12)
    assert rc.p_value == pytest.approx(p_rc, rel=1e-12)
    assert spa.statistic == pytest.approx(t_obs, rel=1e-12, abs=1e-15)
    assert (spa.p_lower, spa.p_value, spa.p_upper) == pytest.approx(
        (p_spa["lower"], p_spa["consistent"], p_spa["upper"]), rel=1e-12
    )
    np.testing.assert_allclose(rw.statistics.to_numpy(), stats, rtol=1e-12)
    np.testing.assert_allclose(rw.p_values.to_numpy(), adjusted, rtol=1e-12)
    assert rc.n_resamples == 300
    assert spa.p_lower <= spa.p_value <= spa.p_upper
    # The best candidate's step compares it with the maximum over all: SPA's upper p-value.
    if max(stats) > 0:
        assert rw.p_values.min() == spa.p_upper


def _null_rejections(test, reps: int, n: int, k: int) -> tuple[int, int]:
    """Rejections at 5% and p-values below 0.5 over seeded replications under a true null."""
    at_5 = below_half = 0
    for rep in range(reps):
        x = np.random.default_rng(1000 + rep).normal(0.0, 1.0, (k, n))
        p = test(x, seed=rep)
        at_5 += p <= 0.05
        below_half += p <= 0.5
    return at_5, below_half


@pytest.mark.parametrize(
    "test",
    [
        lambda x, seed: nq.reality_check(x, n_resamples=199, block_length=1, seed=seed).p_value,
        lambda x, seed: nq.spa_test(x, n_resamples=199, block_length=1, seed=seed).p_value,
        # Familywise error: some candidate rejected iff the smallest adjusted p-value is.
        lambda x, seed: nq.romano_wolf(
            x, n_resamples=199, block_length=1, seed=seed
        ).p_values.min(),
        lambda x, seed: nq.bootstrap_mean_difference(
            pl.Series(x[0]), pl.Series(x[1]), n_resamples=199, block_length=1, seed=seed
        ).p_value,
    ],
    ids=["reality_check", "spa", "romano_wolf_fwer", "mean_difference"],
)
def test_size_under_the_null(test):
    # i.i.d. N(0, 1) excess returns: no candidate has an edge, and every mean is exactly at the
    # boundary of the null, where these tests are sized. Over 200 replications the number of
    # 5% rejections is Binomial(200, 0.05) (mean 10); [2, 21] holds it with 99.9% probability.
    at_5, below_half = _null_rejections(test, reps=200, n=120, k=4)
    assert 2 <= at_5 <= 21
    # p-values roughly uniform: Binomial(200, 0.5) is within [76, 124] with 99.9% probability.
    assert 76 <= below_half <= 124


def test_power_against_a_clear_alternative():
    rng = np.random.default_rng(8)
    x = rng.normal(0.0, 1.0, (5, 1000))
    x[2] += 0.2  # one candidate with a 0.2 sigma edge: about 6 standard errors over 1000 periods
    assert nq.reality_check(x).p_value < 0.05
    spa = nq.spa_test(x)
    assert spa.p_value < 0.05
    rw = nq.romano_wolf(x).p_values.to_list()
    assert rw[2] < 0.05
    assert min(p for i, p in enumerate(rw) if i != 2) > 0.05


def test_spa_ignores_poor_candidates_that_inflate_the_reality_check():
    # Hansen's point: many clearly bad candidates drag the upper (RC-style) p-value up, while
    # the consistent SPA p-value recentres them out of the way.
    rng = np.random.default_rng(21)
    x = rng.normal(0.0, 1.0, (30, 300))
    x[0] += 0.17
    x[1:] -= 0.5
    spa = nq.spa_test(x, n_resamples=499)
    assert spa.p_value < 0.1
    assert spa.p_upper > 0.9
    assert nq.reality_check(x, n_resamples=499).p_value > 0.9
    # Same draws for the good candidate alone and with 29 bad ones: the consistent p-value
    # barely moves, while the Reality Check's goes from borderline to hopeless.
    alone = nq.spa_test(x[[0]], n_resamples=499, block_length=2)
    crowded = nq.spa_test(x, n_resamples=499, block_length=2)
    assert abs(crowded.p_value - alone.p_value) <= 0.01
    assert nq.reality_check(x[[0]], n_resamples=499, block_length=2).p_value <= 0.15
    assert nq.reality_check(x, n_resamples=499, block_length=2).p_value > 0.9
    # With every mean below zero the floored statistic is 0 and nothing is significant.
    assert nq.spa_test(x[1:], n_resamples=99).p_value == 1.0


def test_multiple_testing_edges():
    gappy = CANDIDATES.copy()
    gappy[1, 7] = NAN
    kept = np.delete(CANDIDATES, 7, axis=1)
    for fn in (nq.reality_check, nq.spa_test, nq.romano_wolf):
        got = fn(gappy, n_resamples=50)
        assert str(got) == str(fn(kept, n_resamples=50))
        series = [pl.Series(row) for row in CANDIDATES]
        assert str(fn(series, n_resamples=50)) == str(fn(CANDIDATES, n_resamples=50))
        with pytest.raises(ValueError, match="same length"):
            fn([R, B[:-1]])
        with pytest.raises(ValueError, match="2-D"):
            fn(R)
        with pytest.raises(InsufficientDataError):
            fn(CANDIDATES[:, :10])  # automatic block needs 11 periods
        with pytest.raises(InsufficientDataError):
            fn(CANDIDATES[:, :2], block_length=1)
        with pytest.raises(ValueError):
            fn(CANDIDATES, n_resamples=0)
        with pytest.raises(ValueError, match="finite"):
            fn(np.where(CANDIDATES > 0.01, np.inf, CANDIDATES))
        once = fn(MULTI, n_resamples=100, seed=1)
        assert str(once) == str(fn(MULTI, n_resamples=100, seed=1))
        assert str(once) != str(fn(MULTI, n_resamples=100, seed=2))
    with_constant = np.vstack([CANDIDATES, np.full(150, 0.5)])
    for fn in (nq.spa_test, nq.romano_wolf):
        with pytest.raises(ValueError, match="constant"):
            fn(with_constant)
    # Unstudentised, a constant positive excess return is a sure edge: the smallest p-value
    # B resamples can give. A zero excess return ties every resample: no evidence at all.
    assert nq.reality_check(with_constant, n_resamples=99).p_value == pytest.approx(0.01)
    assert nq.reality_check(np.zeros((2, 50)), n_resamples=99).p_value == 1.0
    # Too few periods once missing ones are dropped: say why.
    sparse = CANDIDATES[:, :12].copy()
    sparse[0, ::2] = NAN
    sparse[1, 1::2] = NAN
    empty = CANDIDATES[:, :12].copy()
    empty[2] = NAN
    for fn in (nq.reality_check, nq.spa_test, nq.romano_wolf):
        with pytest.raises(InsufficientDataError, match="after dropping 12 periods"):
            fn(sparse, block_length=1)
        with pytest.raises(InsufficientDataError, match=r"candidates \[2\] have no values"):
            fn(empty, block_length=1)


# --- Monte Carlo ------------------------------------------------------------------------------


def test_monte_carlo_bands_and_centre():
    rng = np.random.default_rng(5)
    x = rng.normal(0.0005, 0.01, 500)
    res = nq.monte_carlo(pl.Series(x), n_sims=4000, horizon=252, method="iid")
    bands = res.bands.drop("day").to_numpy()
    assert (np.diff(bands, axis=1) >= 0).all()
    assert (bands[0] == 0).all()
    final = res.final_returns.to_numpy()
    # Mean wealth is unbiased for (1 + mean)^h; the median sits at exp(h E[log(1 + r)]).
    se = final.std() / math.sqrt(final.shape[0])
    assert final.mean() == pytest.approx((1 + x.mean()) ** 252 - 1, abs=4 * se)
    assert np.median(final) == pytest.approx(math.expm1(252 * np.log1p(x).mean()), abs=6 * se)
    assert res.bands["p50"][-1] == pytest.approx(np.median(final), rel=1e-12)


def test_monte_carlo_paths_and_statistics():
    x = pl.Series(R)
    res = nq.monte_carlo(x, n_sims=50, horizon=40, return_paths=True, method="circular")
    idx = _resample_indices(50, 40, 150, "circular", res.block_length, 42)
    wealth = np.cumprod(1 + R[idx], axis=1)
    assert res.paths is not None
    np.testing.assert_allclose(res.paths[:, 1:], wealth - 1, rtol=1e-12)
    np.testing.assert_allclose(res.final_returns.to_numpy(), wealth[:, -1] - 1, rtol=1e-12)
    peak = np.maximum.accumulate(np.hstack([np.ones((50, 1)), wealth]), axis=1)[:, 1:]
    np.testing.assert_allclose(res.max_drawdowns.to_numpy(), (wealth / peak - 1).min(axis=1))
    durations = res.max_drawdown_durations.to_numpy()
    assert ((durations >= 0) & (durations <= 40)).all()
    assert res.block_length == float(math.floor(nq.optimal_block_length(x).circular + 0.5))

    up = nq.monte_carlo(pl.Series([0.01, 0.02, 0.005] * 5), n_sims=20, method="iid")
    assert up.max_drawdowns.to_list() == [0.0] * 20
    assert up.max_drawdown_durations.to_list() == [0] * 20
    down = nq.monte_carlo(pl.Series([-0.01, -0.02] * 5), n_sims=20, method="iid")
    np.testing.assert_allclose(down.max_drawdowns.to_numpy(), down.final_returns.to_numpy())
    assert down.max_drawdown_durations.to_list() == [10] * 20
    assert (down.return_to_vol.to_numpy() < 0).all()


def test_monte_carlo_edges():
    x = pl.Series(R)
    with pytest.raises(ValueError):
        nq.monte_carlo(x, method="sign")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        nq.monte_carlo(x, n_sims=0)
    with pytest.raises(ValueError):
        nq.monte_carlo(x, horizon=0)
    with pytest.raises(EmptySeriesError):
        nq.monte_carlo(pl.Series([], dtype=pl.Float64))
    with pytest.raises(InsufficientDataError):
        nq.monte_carlo(pl.Series(R[:10]))  # automatic block needs 11
    assert nq.monte_carlo(pl.Series(R[:3]), n_sims=5, method="iid").block_length == 1.0
    gappy = nq.monte_carlo(pl.Series([NAN, *R, None]), n_sims=10)
    assert gappy.final_returns.to_list() == nq.monte_carlo(x, n_sims=10).final_returns.to_list()
    same = nq.monte_carlo(x, n_sims=10, seed=5).final_returns
    assert same.to_list() == nq.monte_carlo(x, n_sims=10, seed=5).final_returns.to_list()
    assert same.to_list() != nq.monte_carlo(x, n_sims=10, seed=6).final_returns.to_list()
    one_day = nq.monte_carlo(x, n_sims=5, horizon=1, method="iid")
    assert one_day.return_to_vol.to_list() == [0.0] * 5
    for value in (0.5, 0.0):
        flat = nq.monte_carlo(pl.Series([value] * 20), n_sims=5, horizon=4)
        assert flat.block_length == 1.0
        assert flat.final_returns.to_list() == [(1 + value) ** 4 - 1] * 5
        assert flat.return_to_vol.to_list() == [0.0] * 5
    assert nq.monte_carlo(x, n_sims=4, percentiles=(0, 100)).bands.columns == ["day", "p0", "p100"]
    for bad in ((5, 101), (-1,), (NAN,)):
        with pytest.raises(ValueError, match=r"within \[0, 100\]"):
            nq.monte_carlo(x, n_sims=4, percentiles=bad)
    for horizon in (2.5, True, "10"):
        with pytest.raises(TypeError, match="horizon must be an int"):
            nq.monte_carlo(x, n_sims=4, horizon=horizon)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="n_sims must be an int"):
        nq.monte_carlo(x, n_sims=4.0)  # type: ignore[arg-type]
    assert nq.monte_carlo(x, n_sims=np.int64(3), horizon=np.int32(5)).paths is None


def test_monte_carlo_ruin_is_absorbing():
    # A -150% period is ruin: wealth floors at 0 and the path stays at -1 after it.
    x = pl.Series([0.05, 0.02, -1.5, 0.03, 0.04, -0.01])
    res = nq.monte_carlo(x, n_sims=200, horizon=12, method="iid", return_paths=True)
    assert res.paths is not None
    idx = _resample_indices(200, 12, 6, "iid", 1.0, 42)
    hit = (idx == 2).cumsum(axis=1) > 0
    assert hit.any() and (~hit[:, -1]).any()
    np.testing.assert_array_equal(res.paths[:, 1:][hit], -1.0)
    assert (res.paths > -1.0)[:, 1:][~hit].all()
    np.testing.assert_array_equal(res.max_drawdowns.to_numpy()[hit[:, -1]], -1.0)
    np.testing.assert_array_equal(res.final_returns.to_numpy()[hit[:, -1]], -1.0)


# --- Monte Carlo calibration ------------------------------------------------------------------


def test_monte_carlo_calibration_matches_monte_carlo_per_window():
    res = nq.monte_carlo_calibration(pl.Series(AR), train=60, test=20, step=10, n_sims=200)
    assert res.windows == nq.walk_forward_windows(300, train=60, test=20, step=10)
    in50, in90 = [], []
    for w, (a, b, c, d) in enumerate(res.windows):
        sim = nq.monte_carlo(pl.Series(AR[a:b]), n_sims=200, horizon=d - c, seed=splitmix64(42, w))
        finals = sim.final_returns.to_numpy()
        realized = math.prod(1 + AR[c:d]) - 1
        assert res.realized[w] == pytest.approx(realized, rel=1e-12)
        pit = (np.sum(finals < res.realized[w]) + 0.5 * np.sum(finals == res.realized[w])) / 200
        assert res.pit[w] == pit
        assert res.simulated_median[w] == sim.bands["p50"][-1]
        assert res.block_lengths[w] == sim.block_length
        q = np.quantile(finals, [0.05, 0.25, 0.75, 0.95])
        in50.append(q[1] <= res.realized[w] <= q[2])
        in90.append(q[0] <= res.realized[w] <= q[3])
    assert res.coverage_50 == np.mean(in50)
    assert res.coverage_90 == np.mean(in90)
    assert res.mean_pit == pytest.approx(res.pit.mean(), rel=1e-12)
    ks = stats.kstest(res.pit.to_numpy(), "uniform").statistic
    assert res.ks_statistic == pytest.approx(ks, rel=1e-12)


def test_monte_carlo_calibration_calibrated_and_miscalibrated():
    rng = np.random.default_rng(11)
    iid = pl.Series(rng.normal(0.0004, 0.01, 1000))
    # A long train slice keeps the bands' missing estimation error small.
    good = nq.monte_carlo_calibration(iid, train=250, test=10, n_sims=500, method="iid")
    assert len(good.windows) == 75
    assert 0.75 <= good.coverage_90 <= 1.0
    assert 0.4 <= good.mean_pit <= 0.6
    # Each 80-period block: 60 rising periods to train on, then 20 falling ones to test.
    drift = np.tile(np.r_[np.full(60, 0.003), np.full(20, -0.003)], 10)
    regimes = pl.Series(drift + rng.normal(0.0, 0.005, 800))
    bad = nq.monte_carlo_calibration(regimes, train=60, test=20, step=80, n_sims=500)
    assert len(bad.windows) == 10
    assert bad.mean_pit < 0.2
    assert bad.coverage_90 < 0.5


def _plain(res):
    return [v.to_list() if isinstance(v, pl.Series) else v for v in res]


def test_monte_carlo_calibration_edges():
    x = pl.Series(R)
    # Ruin in a test slice: wealth floors at 0.
    ruined = R.copy()
    ruined[35] = -1.5
    res = nq.monte_carlo_calibration(pl.Series(ruined), train=30, test=10, method="iid", n_sims=50)
    assert res.realized[0] == -1.0
    # A flat series: every simulated final ties the realised return, a mid-rank PIT of 0.5.
    flat = nq.monte_carlo_calibration(pl.Series([0.01] * 60), train=20, test=10, n_sims=20)
    assert flat.pit.to_list() == [0.5] * 4
    assert flat.coverage_50 == flat.coverage_90 == 1.0
    # Missing values are dropped; windows are positions in what remains.
    gappy = pl.Series([NAN, *R[:70], None, *R[70:], NAN])
    a = nq.monte_carlo_calibration(gappy, train=50, test=25, n_sims=50)
    b = nq.monte_carlo_calibration(x, train=50, test=25, n_sims=50)
    assert _plain(a) == _plain(b)
    assert a.windows[-1] == (75, 125, 125, 150)
    # Same seed, same result; another seed moves the PIT values.
    seven = [nq.monte_carlo_calibration(x, train=50, test=25, n_sims=50, seed=7) for _ in "ab"]
    assert _plain(seven[0]) == _plain(seven[1])
    other = nq.monte_carlo_calibration(x, train=50, test=25, n_sims=50, seed=8)
    assert other.pit.to_list() != b.pit.to_list()
    # Expanding windows train from the start.
    grow = nq.monte_carlo_calibration(x, train=50, test=25, mode="expanding", n_sims=50)
    assert [w[0] for w in grow.windows] == [0, 0, 0, 0]
    assert [w[1] for w in grow.windows] == [50, 75, 100, 125]
    with pytest.raises(InsufficientDataError, match="no walk-forward window fits"):
        nq.monte_carlo_calibration(x, train=100, test=40, embargo=20)
    for bad in ({"train": 0}, {"step": 0}, {"mode": "anchored"}):
        with pytest.raises(ValueError):
            nq.monte_carlo_calibration(x, **{"train": 50, "test": 25, **bad})
    with pytest.raises(InsufficientDataError):
        nq.monte_carlo_calibration(x, train=10, test=5)  # automatic block needs 11
    with pytest.raises(ValueError, match="must be finite"):
        nq.monte_carlo_calibration(x.clone().scatter(3, math.inf), train=50, test=25)


def test_chunking_does_not_change_results(monkeypatch):
    def run():
        x = pl.Series(R)
        mc = nq.monte_carlo(x, n_sims=50, horizon=40, return_paths=True, seed=9)
        bmd = nq.bootstrap_mean_difference(x, pl.Series(B), n_resamples=60, seed=9)
        spa = nq.spa_test(CANDIDATES, n_resamples=60, block_length=4, seed=9)
        rw = nq.romano_wolf(CANDIDATES, n_resamples=60, block_length=4, seed=9)
        sl = nq.slice_growth_bootstrap(
            [0.1, -0.05, 0.2, 0.03, 0.07], [63, 63, 126, 63, 63], n_resamples=60, seed=9
        )
        return mc, bmd, spa, rw, sl

    whole = run()
    # 100 elements: 1-2 paths or resamples and 2 days of bands per chunk.
    monkeypatch.setattr(resampling, "_CHUNK_ELEMENTS", 100)
    chunked = run()
    for got, want in zip(chunked[0], whole[0], strict=True):
        if isinstance(want, pl.DataFrame):
            assert got.equals(want)
        elif isinstance(want, pl.Series):
            assert got.to_list() == want.to_list()
        elif isinstance(want, np.ndarray):
            np.testing.assert_array_equal(got, want)
        else:
            assert got == want
    assert chunked[1:3] == whole[1:3]
    assert chunked[3].p_values.to_list() == whole[3].p_values.to_list()
    assert chunked[4] == whole[4]


def test_flat_path_has_zero_volatility():
    # numpy's std of 252 copies of 0.1 is 1.4e-17, not 0.
    res = nq.monte_carlo(pl.Series([0.1] * 252), n_sims=20, seed=9)
    assert res.return_to_vol.to_list() == [0.0] * 20


def test_zero_statistic_does_not_flip_the_p_value():
    # log1p(0.2) + log1p(-1/6) is 0 exactly but may round either side of it.
    g, lens = [0.2, -1 / 6, 0.2, -1 / 6], [63] * 4
    p = nq.slice_growth_bootstrap(g, lens, n_resamples=300).p_value
    shifted = [(1 + v) * (1 + 1e-14) - 1 for v in g]
    assert p == nq.slice_growth_bootstrap(shifted, lens, n_resamples=300).p_value
    assert p > 0.5


def test_seed_must_be_an_int_and_wraps_modulo_2_64():
    x = pl.Series(R)
    for fn in (
        lambda seed: nq.bootstrap_mean_difference(x, pl.Series(B), n_resamples=20, seed=seed),
        lambda seed: nq.slice_growth_bootstrap([0.1, -0.2, 0.3], [63] * 3, seed=seed),
        lambda seed: nq.path_permutation_drawdown([0.1, -0.2, 0.3], [63] * 3, seed=seed),
        lambda seed: nq.reality_check(CANDIDATES, n_resamples=20, seed=seed),
        lambda seed: nq.spa_test(CANDIDATES, n_resamples=20, seed=seed),
        lambda seed: str(nq.romano_wolf(CANDIDATES, n_resamples=20, seed=seed)),
        lambda seed: nq.monte_carlo(x, n_sims=5, seed=seed).final_returns.to_list(),
        lambda seed: nq.monte_carlo_calibration(
            x, train=100, test=25, n_sims=5, seed=seed
        ).pit.to_list(),
    ):
        for bad in (1.0, True, "3", None):
            with pytest.raises(TypeError, match="seed must be an int"):
                fn(bad)
        assert fn(-1) == fn(2**64 - 1)
        assert fn(2**64 + 5) == fn(5) == fn(np.int64(5))


def test_single_series_inputs_are_validated():
    x = pl.Series(np.random.default_rng(2).normal(0.0005, 0.01, 60))
    bad = x.clone().scatter(5, math.inf)
    for call in (
        lambda: nq.optimal_block_length(bad),
        lambda: nq.monte_carlo(bad, n_sims=10),
        lambda: nq.bootstrap_mean_difference(bad, x, n_resamples=10),
    ):
        with pytest.raises(ValueError, match="must be finite"):
            call()
    with pytest.raises(ValueError, match="distinct"):
        nq.monte_carlo(x, n_sims=10, percentiles=(5, 5.0, 50))
    with pytest.raises(TypeError, match="bool"):
        nq.monte_carlo(x, n_sims=10, block_length=True)
    with pytest.raises(ValueError, match="periods_per_year"):
        nq.monte_carlo(x, n_sims=10, periods_per_year=0)
    with pytest.raises(ValueError, match="periods_per_year"):
        nq.bootstrap_mean_difference(x, x, n_resamples=10, periods_per_year=0)
    with pytest.raises(ValueError, match="periods_per_year"):
        nq.path_permutation_drawdown([0.01, -0.02, 0.03], [21, 21, 21], periods_per_year=0)


@pytest.mark.benchmark
def test_monte_carlo_speed():
    # A loose ceiling (about 0.5 s on a laptop) so a slow runner cannot flake it; excluded
    # from the gate with the other benchmarks.
    x = pl.Series(np.random.default_rng(1).normal(0.0005, 0.01, 252))
    start = time.perf_counter()
    nq.monte_carlo(x, n_sims=10_000, horizon=252)
    assert time.perf_counter() - start < 10.0

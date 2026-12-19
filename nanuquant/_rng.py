"""Portable, seeded random numbers, so a seed gives the same draws in every port.

The resampling functions draw from this generator rather than numpy's so that a seed gives
the same draws, and so the same p-values, in this library and its TypeScript port.

- :class:`Xoshiro128` is xoshiro128** 1.1 by David Blackman and Sebastiano Vigna (2018),
  public domain (CC0), https://prng.di.unimi.it/xoshiro128starstar.c. Only its ``next()``
  core is ported. It is all 32-bit arithmetic, so it ports exactly to JavaScript.
- :func:`splitmix64` is Sebastiano Vigna's splitmix64 (2015), public domain,
  https://prng.di.unimi.it/splitmix64.c. It derives one seed per resample or path and fills
  each xoshiro state.

:class:`Xoshiro128` is the readable scalar reference; :class:`Xoshiro128Array` advances many
independent streams in lockstep with numpy and is tested to match it draw for draw.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

_MASK32 = 0xFFFFFFFF
_MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_DOUBLE_UNIT = 2.0**-53


def splitmix64(base: int, index: int) -> int:
    """Output ``index`` (from 0) of a splitmix64 stream whose state starts at ``base``.

    ``z = base + (index + 1) * 0x9E3779B97F4A7C15``, then two xor-shift-multiply rounds,
    all mod 2^64 with logical shifts. Returned as a signed 64-bit integer.
    """
    z = (base + (index + 1) * _GAMMA) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    z ^= z >> 31
    return z - (1 << 64) if z >> 63 else z


def _rotl(x: int, k: int) -> int:
    return ((x << k) | (x >> (32 - k))) & _MASK32


def _check_bound(bound: int) -> None:
    if not 0 < bound <= _MASK32:
        raise ValueError("bound must be in [1, 2^32)")


class Xoshiro128:
    """xoshiro128** 1.1: ``next``, ``next_int``, ``next_double`` and ``shuffle``.

    The 128-bit state comes from ``seed``: two outputs ``a``, ``b`` of a splitmix64 stream
    started at ``seed`` (``splitmix64(seed, 0)``, ``splitmix64(seed, 1)``), split low word
    first into ``[a_lo, a_hi, b_lo, b_hi]``. Two consecutive splitmix64 outputs are never
    both zero (its output is a bijection of its state), so the state never is either.
    """

    def __init__(self, seed: int) -> None:
        a, b = splitmix64(seed, 0) & _MASK64, splitmix64(seed, 1) & _MASK64
        self._s = [a & _MASK32, a >> 32, b & _MASK32, b >> 32]

    def next(self) -> int:
        """The next 32-bit output, as an unsigned int."""
        s = self._s
        result = (_rotl((s[1] * 5) & _MASK32, 7) * 9) & _MASK32
        t = (s[1] << 9) & _MASK32
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = _rotl(s[3], 11)
        return result

    def next_int(self, bound: int) -> int:
        """Uniform integer in ``[0, bound)``, unbiased by rejection.

        Draws ``r`` until ``r >= (2^32 - bound) % bound``, then returns ``r % bound``.
        """
        _check_bound(bound)
        threshold = (1 << 32) % bound
        while True:
            r = self.next()
            if r >= threshold:
                return r % bound

    def next_double(self) -> float:
        """Uniform double in ``[0, 1)``: ``((a >> 5) * 2^26 + (b >> 6)) * 2^-53``."""
        a = self.next()
        return ((a >> 5) * 67108864 + (self.next() >> 6)) * _DOUBLE_UNIT

    def shuffle(self, items: list[int]) -> None:
        """In-place Fisher-Yates: swap ``i`` with ``next_int(i + 1)`` for ``i`` from the end."""
        for i in range(len(items) - 1, 0, -1):
            j = self.next_int(i + 1)
            items[i], items[j] = items[j], items[i]


def _mix64(z: npt.NDArray[np.uint64]) -> npt.NDArray[np.uint64]:
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def _rotl32(x: npt.NDArray[np.uint32], k: int) -> npt.NDArray[np.uint32]:
    return (x << np.uint32(k)) | (x >> np.uint32(32 - k))


class Xoshiro128Array:
    """Many :class:`Xoshiro128` streams, one per seed, stepped together.

    ``next`` and ``next_int`` draw from every stream, or only from the streams in ``where``.
    """

    def __init__(self, seeds: npt.ArrayLike) -> None:
        z = np.asarray(seeds, dtype=np.int64).view(np.uint64)
        with np.errstate(over="ignore"):
            a = _mix64(z + np.uint64(_GAMMA))
            b = _mix64(z + np.uint64(2 * _GAMMA & _MASK64))
        lo, hi = np.uint64(_MASK32), np.uint64(32)
        self._s = np.stack([a & lo, a >> hi, b & lo, b >> hi]).astype(np.uint32)

    @property
    def size(self) -> int:
        """Number of streams."""
        return int(self._s.shape[1])

    def next(self, where: npt.NDArray[np.intp] | None = None) -> npt.NDArray[np.int64]:
        """The next output of every stream (or only those in ``where``), as int64."""
        s0, s1, s2, s3 = self._s if where is None else self._s[:, where]
        result = _rotl32(s1 * np.uint32(5), 7) * np.uint32(9)
        t = s1 << np.uint32(9)
        s2 = s2 ^ s0
        s3 = s3 ^ s1
        s1 = s1 ^ s2
        s0 = s0 ^ s3
        new = np.stack([s0, s1, s2 ^ t, _rotl32(s3, 11)])
        if where is None:
            self._s = new
        else:
            self._s[:, where] = new
        return result.astype(np.int64)

    def next_int(
        self, bound: npt.ArrayLike, where: npt.NDArray[np.intp] | None = None
    ) -> npt.NDArray[np.int64]:
        """``next_int`` on every stream (or those in ``where``); ``bound`` may vary by stream."""
        n = self.size if where is None else len(where)
        b = np.broadcast_to(np.asarray(bound, dtype=np.int64), (n,))
        if ((b <= 0) | (b > _MASK32)).any():
            raise ValueError("bound must be in [1, 2^32)")
        threshold = (1 << 32) % b
        r = self.next(where)
        retry = np.flatnonzero(r < threshold)
        while retry.size:
            r[retry] = self.next(retry if where is None else where[retry])
            retry = retry[r[retry] < threshold[retry]]
        return r % b

    def next_double(self) -> npt.NDArray[np.float64]:
        """``next_double`` on every stream."""
        a = self.next()
        return ((a >> 5) * 67108864 + (self.next() >> 6)).astype(np.float64) * _DOUBLE_UNIT

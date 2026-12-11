#!/usr/bin/env python3
"""Fast exact 0/1 knapsack solver — Python 3.13, stdlib only.

I/O: batch read from /input/<id>.in (MAKEFUN_INPUT_DIR first, then
/input), answers to /output/<id>.out; stdin->stdout only if no input
file exists. Input: T, then per case N W and N weight/value pairs.
Output: one exact max value per case.

Methods (all exact): SWAR big-int lane DP for capacity DP (lanes of
B bits in one int, C-level ops replace Python loops), value DP,
meet-in-the-middle, Pareto-frontier sparse DP. Preprocessing takes
zero-weight positives, drops overweight / non-positive items, and
returns early when everything fits. Pairwise dominated-item removal
is NOT used (unsafe for 0/1 knapsack); Pareto pruning of achievable
subsets is safe and is kept.
"""
import gc
import os
import sys
from bisect import bisect_right

gc.disable()


def _swar_dp(items, W, sum_v):
    """Max value via SWAR lane DP. Lane w of one big int holds the max
    value achievable with weight exactly w. Requires every lane value
    to stay < 2**(B-1) (sum_v < 2**(B-1) is checked by the caller)."""
    if sum_v < (1 << 15):
        B = 16
    elif sum_v < (1 << 31):
        B = 32
    else:
        B = 64
    lanes = W + 1
    ALL = (1 << (lanes * B)) - 1
    lane_all = (1 << B) - 1
    rep = ALL // lane_all  # every lane == 1
    hi = rep << (B - 1)  # top bit of every lane
    dp = 0
    for wi, vi in items:
        if wi == 0:
            continue
        shifted = (dp << (wi * B)) & ALL
        # cand lane w = dp[w-wi] + vi for w >= wi (lanes below wi get 0,
        # not vi: values are < 2**(B-1) so no carry crosses a lane).
        cand = shifted + (vi * rep & (ALL ^ ((1 << (wi * B)) - 1)))
        # per-lane max(dp, cand): ge has a lane's top bit set iff cand>=dp
        ge = ((cand | hi) - dp) & hi
        sel = ((ge >> (B - 1)) * lane_all) & ALL
        dp = dp ^ ((dp ^ cand) & sel)
    # max over lanes, extracted via bytes (B/8 bytes per lane)
    raw = dp.to_bytes((lanes * B + 7) // 8, "little")
    step = B // 8
    best = 0
    for i in range(0, len(raw), step):
        v = int.from_bytes(raw[i:i + step], "little")
        if v > best:
            best = v
    return best


def _swar_bits(W, sum_v):
    """Bit length of the SWAR int, or None if a lane cannot hold sum_v."""
    if sum_v < (1 << 15):
        B = 16
    elif sum_v < (1 << 31):
        B = 32
    elif sum_v < (1 << 63):
        B = 64
    else:
        return None
    return (W + 1) * B


def _capacity_dp(items, W):
    """Max value for capacity W. items: list[(w, v)]. List-comp DP."""
    dp = [0] * (W + 1)
    for wi, vi in items:
        if wi == 0:
            continue
        dp[wi:] = [a if a >= b else b
                   for a, b in zip(dp[wi:], (x + vi for x in dp[:W + 1 - wi]))]
    return dp[W]


def _value_dp(items, W, sum_v):
    """Min weight to achieve each value; answer = largest v with weight <= W."""
    INF = W + 1
    dp = [INF] * (sum_v + 1)
    dp[0] = 0
    for wi, vi in items:
        lo = vi
        dp[lo:] = [a if a <= b else b
                   for a, b in zip(dp[lo:], (x + wi for x in dp[:sum_v + 1 - vi]))]
    for v in range(sum_v, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def _pareto(items, W, cap_cost, swar_ok=False, frontier=None,
            return_frontier=False):
    """Sparse Pareto frontier DP. frontier: list[(weight, value)]
    sorted by weight asc, value strictly increasing. Returns max
    value, or None if the frontier exploded and a fallback exists."""
    if frontier is None:
        frontier = [(0, 0)]
    for wi, vi in items:
        shifted = [(w + wi, v + vi) for (w, v) in frontier if w + wi <= W]
        if not shifted:
            continue
        merged = []
        i = j = 0
        n_old = len(frontier)
        n_new = len(shifted)
        best_v = -1
        while i < n_old or j < n_new:
            if j >= n_new or (i < n_old and frontier[i][0] < shifted[j][0]):
                w, v = frontier[i]
                i += 1
            elif i >= n_old or shifted[j][0] < frontier[i][0]:
                w, v = shifted[j]
                j += 1
            else:
                w = frontier[i][0]
                v = frontier[i][1] if frontier[i][1] >= shifted[j][1] else shifted[j][1]
                i += 1
                j += 1
            if v > best_v:
                best_v = v
                merged.append((w, v))
        frontier = merged
        if len(frontier) > 30000 and (swar_ok or cap_cost <= 200_000_000):
            return None
    if return_frontier:
        return frontier
    return frontier[-1][1] if frontier else 0


def _mitm(items, W):
    """Meet-in-the-middle, N <= ~34."""
    n = len(items)
    half = n // 2
    left = items[:half]
    right = items[half:]

    def enum(part):
        subs = [(0, 0)]
        for wi, vi in part:
            subs += [(w + wi, v + vi) for (w, v) in subs if w + wi <= W]
        subs.sort(key=lambda p: (p[0], -p[1]))
        pruned = []
        best_v = -1
        for w, v in subs:
            if v > best_v:
                best_v = v
                pruned.append((w, v))
        return pruned

    L = enum(left)
    R = enum(right)
    r_weights = [w for (w, _) in R]
    r_values = [v for (_, v) in R]
    best = 0
    for w, v in L:
        rem = W - w
        idx = bisect_right(r_weights, rem) - 1
        if idx >= 0:
            total = v + r_values[idx]
            if total > best:
                best = total
    return best


def solve_one(n, W, items):
    # ---- preprocess -------------------------------------------------
    base = 0
    kept = []
    total_w = 0
    sum_v = 0
    for w, v in items:
        if w == 0:
            if v > 0:
                base += v
            continue
        if w < 0 or v <= 0 or w > W:
            continue
        kept.append((w, v))
        total_w += w
        sum_v += v
    if not kept:
        return base
    if total_w <= W:
        return base + sum_v

    n = len(kept)
    if n == 1:
        return base + kept[0][1]

    # ---- cost model (microseconds, rough) ---------------------------
    # list DP element ~0.28us; SWAR item ~40us + 0.002us per bit;
    # MITM subset ~0.5us.
    bits = _swar_bits(W, sum_v)
    swar_ok = bits is not None and bits <= 64_000_000
    swar_us = n * (40 + bits * 0.002) if swar_ok else float("inf")
    cap_us = n * (W + 1) * 0.28
    val_us = n * (sum_v + 1) * 0.28

    def cheapest_dp():
        # cheapest of SWAR / capacity DP / value DP
        if swar_us <= cap_us and swar_us <= val_us:
            return _swar_dp(kept, W, sum_v)
        if cap_us <= val_us:
            return _capacity_dp(kept, W)
        return _value_dp(kept, W, sum_v)

    # ---- choose method ----------------------------------------------
    if W <= 3000:
        # SWAR bits are tiny here (<= ~192k); list DP only if no lane fits.
        return base + (_swar_dp(kept, W, sum_v) if swar_ok
                       else _capacity_dp(kept, W))
    if sum_v <= 3000:
        return base + _value_dp(kept, W, sum_v)
    if n <= 34:
        mitm_us = (1 << (n // 2)) * 0.5
        if mitm_us < min(swar_us, val_us, cap_us):
            return base + _mitm(kept, W)
        return base + cheapest_dp()
    # Large N, large W: Pareto frontier (usually far sparser than W),
    # but it explodes on dense small-weight/value data. Probe it on
    # the first 100 items: a frontier already >1000 points there means
    # dense data — switch to the cheapest DP if one is bounded.
    if min(swar_us, cap_us, val_us) <= 1_400_000:
        return base + cheapest_dp()
    probe_n = min(n, 100)
    frontier = _pareto(kept[:probe_n], W, n * (W + 1), swar_ok,
                       return_frontier=True)
    if frontier is not None and len(frontier) > 1000:
        return base + cheapest_dp()
    if frontier is None:
        return base + cheapest_dp()
    result = _pareto(kept[probe_n:], W, n * (W + 1), swar_ok,
                     frontier=frontier)
    if result is not None:
        return base + result
    return base + cheapest_dp()


def _solve_data(data):
    """Parse one batch (list of ints) and return the answer lines."""
    if not data:
        return []
    t = data[0]
    pos = 1
    out = []
    for _ in range(t):
        if pos + 1 >= len(data):
            break
        n = data[pos]
        W = data[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            if pos + 1 >= len(data):
                break
            items.append((data[pos], data[pos + 1]))
            pos += 2
        out.append(str(solve_one(n, W, items)))
    return out


def main():
    # Server mode: <input>/<id>.in -> <output>/<id>.out. The server
    # mounts exactly one .in file; the Docker sandbox mounts them at
    # /input and /output, while the process driver names the same
    # mounts through MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, so check
    # the env vars first and the absolute paths second.
    in_dir = None
    out_dir = None
    for cand_in, cand_out in (
        (os.environ.get("MAKEFUN_INPUT_DIR"),
         os.environ.get("MAKEFUN_OUTPUT_DIR")),
        ("/input", "/output"),
    ):
        if not cand_in:
            continue
        try:
            if os.path.isdir(cand_in) and any(
                f.endswith(".in") for f in os.listdir(cand_in)
            ):
                in_dir, out_dir = cand_in, cand_out
                break
        except OSError:
            continue
    if in_dir is not None:
        in_files = sorted(
            f for f in os.listdir(in_dir) if f.endswith(".in")
        )
        name = in_files[0]
        stem = name[:-3]  # strip ".in"
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = list(map(int, fh.read().split()))
        out = _solve_data(data)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, stem + ".out"), "w") as fh:
            if out:
                fh.write("\n".join(out))
                fh.write("\n")
        sys.stdout.flush()
        os._exit(0)

    # Local fallback: stdin -> stdout (no /input file present).
    data = list(map(int, sys.stdin.buffer.read().split()))
    out = _solve_data(data)
    sys.stdout.write("\n".join(out))
    if out:
        sys.stdout.write("\n")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fast exact 0/1 knapsack solver — pure Python 3.13, stdlib only.

I/O contract (make.fun server): the batch is read from a file and the
answers are written to a file, NOT stdin/stdout. For each test the
server mounts the batch as /input/<id>.in (the only file in /input)
and expects the answers in /output/<id>.out; stdin is closed and
stdout is not read, so a program that only prints its answers writes
none. Under the kit's process driver (grade-local --driver process)
the same mounts are exposed through the MAKEFUN_INPUT_DIR and
MAKEFUN_OUTPUT_DIR environment variables instead of /input and
/output, so those are checked first. If no input file is found
anywhere (local testing), fall back to stdin -> stdout.

Input (one batch):
    T
    for each case: N W, then N lines of weight value
Output: one line per case, the maximum total value with total weight <= W.

Hybrid exact strategy (all exact, no approximation):
  1. Preprocess: zero-weight positives are always taken; overweight /
     non-positive-value items are dropped; if total weight <= W the
     answer is the sum of all values.
     NOTE: pairwise "dominated item" removal is NOT used — it is unsafe
     for 0/1 knapsack. E.g. items (5,26) and (7,11) with W=32: the
     second is weight/value-dominated by the first, yet the optimum
     takes both (26+11+...). Dropping it loses value. (The Pareto
     frontier pruning below is different and safe: it drops dominated
     *achievable subsets*, where any extension of the dominated subset
     can be applied to the dominating one instead.)
  2. Per case, pick the cheapest exact method by estimated cost:
       - capacity DP (list-comprehension, O(N*W)) when W is small;
       - value DP (O(N*sumV)) when sumV is small;
       - meet-in-the-middle (O(2^(N/2))) when N <= ~34 and W / sumV are large;
       - Pareto-frontier sparse DP otherwise (frontier size is usually
         far below W / sumV on random data; it aborts to capacity DP if
         the frontier ever explodes past a bound and capacity DP is
         bounded).
"""
import sys
from bisect import bisect_right


def _capacity_dp(items, W):
    """Max value for capacity W. items: list[(w, v)]. List-comp DP."""
    dp = [0] * (W + 1)
    for wi, vi in items:
        if wi == 0:  # cannot happen after preprocessing (v>0 taken, v<=0 dropped)
            continue
        # dp[w] = max(dp[w], dp[w-wi] + vi) for w >= wi.
        # RHS slices are evaluated (copied) before assignment, so this is
        # a correct 0/1 update, not unbounded.
        dp[wi:] = [a if a >= b else b
                   for a, b in zip(dp[wi:], (x + vi for x in dp[:W + 1 - wi]))]
    return dp[W]


def _value_dp(items, W, sum_v):
    """Min weight to achieve each value; answer = largest v with weight <= W."""
    INF = W + 1  # any weight > W is infeasible; weights are >= 0
    dp = [INF] * (sum_v + 1)
    dp[0] = 0
    for wi, vi in items:
        # descending-value 0/1 update, list-comp over the affected range.
        # dp[v] = min(dp[v], dp[v-vi] + wi)
        lo = vi
        dp[lo:] = [a if a <= b else b
                   for a, b in zip(dp[lo:], (x + wi for x in dp[:sum_v + 1 - vi]))]
    # largest feasible value
    for v in range(sum_v, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def _pareto(items, W, cap_cost, frontier=None, return_frontier=False):
    """Sparse Pareto frontier DP.

    frontier: list[(weight, value)] sorted by weight asc, value strictly
    increasing (no point dominated by another). Returns max value, or
    None if the frontier exploded and capacity DP is the safer fallback.
    If `frontier` is given, processing resumes from it (used for the
    probe in solve_one); with return_frontier=True it returns the
    frontier list (or None on explosion) instead of the max value.
    """
    if frontier is None:
        frontier = [(0, 0)]
    for wi, vi in items:
        # shifted frontier, still sorted by weight
        shifted = [(w + wi, v + vi) for (w, v) in frontier if w + wi <= W]
        if not shifted:
            continue
        # merge two weight-sorted lists, pruning dominated points on the fly
        merged = []
        i = j = 0
        n_old = len(frontier)
        n_new = len(shifted)
        best_v = -1
        # merged in weight order; for equal weights keep the larger value
        # (shifted values for a given weight are >= old ones only if ...,
        #  so handle ties explicitly by taking max per weight below)
        while i < n_old or j < n_new:
            if j >= n_new or (i < n_old and frontier[i][0] < shifted[j][0]):
                w, v = frontier[i]
                i += 1
            elif i >= n_old or shifted[j][0] < frontier[i][0]:
                w, v = shifted[j]
                j += 1
            else:  # equal weight: keep max value
                w = frontier[i][0]
                v = frontier[i][1] if frontier[i][1] >= shifted[j][1] else shifted[j][1]
                i += 1
                j += 1
            if v > best_v:
                best_v = v
                merged.append((w, v))
        frontier = merged
        if len(frontier) > 30000 and cap_cost <= 200_000_000:
            return None  # caller falls back to capacity DP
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
        # prune to Pareto frontier: sort by weight asc, value desc, keep
        # strictly increasing values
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

    cap_cost = n * (W + 1)
    val_cost = n * (sum_v + 1)

    # ---- choose method ----------------------------------------------
    # Small capacity: capacity DP (list-comp) is predictable and fast.
    if W <= 3000:
        return base + _capacity_dp(kept, W)
    # Small total value: value DP.
    if sum_v <= 3000:
        return base + _value_dp(kept, W, sum_v)
    # Small N, large W / sumV: meet-in-the-middle.
    if n <= 34:
        # MITM cost ~2^(n/2); only use it when it beats both DPs.
        if (1 << (n // 2)) < min(cap_cost, val_cost):
            return base + _mitm(kept, W)
        # otherwise fall through to the cheaper DP
        if cap_cost <= val_cost:
            return base + _capacity_dp(kept, W)
        return base + _value_dp(kept, W, sum_v)
    # Large N, large W: Pareto frontier (usually far sparser than W),
    # but it explodes on dense small-weight/value data, where capacity
    # DP is faster. Probe it on the first 100 items: a frontier already
    # >1000 points there means dense data — switch to the cheaper DP
    # if that DP is bounded (<= ~20M ops, ~2 s of list-comp DP).
    # (After 40 items the frontier is still small even on dense data —
    # ~265 points — so a 40-item probe does not discriminate.)
    if cap_cost <= 5_000_000:
        # DP is cheap enough that it is the safe choice.
        return base + _capacity_dp(kept, W)
    probe_n = min(n, 100)
    frontier = _pareto(kept[:probe_n], W, cap_cost, return_frontier=True)
    if frontier is not None and len(frontier) > 1000 and min(cap_cost, val_cost) <= 20_000_000:
        if cap_cost <= val_cost:
            return base + _capacity_dp(kept, W)
        return base + _value_dp(kept, W, sum_v)
    if frontier is None:
        # probe itself exploded (only possible when a DP is bounded):
        # fall back to the cheaper DP.
        if cap_cost <= val_cost:
            return base + _capacity_dp(kept, W)
        return base + _value_dp(kept, W, sum_v)
    result = _pareto(kept[probe_n:], W, cap_cost, frontier=frontier)
    if result is not None:
        return base + result
    # Frontier exploded mid-run: fall back to the cheaper DP.
    if cap_cost <= val_cost:
        return base + _capacity_dp(kept, W)
    return base + _value_dp(kept, W, sum_v)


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
    import os

    # Server mode: <input>/<id>.in -> <output>/<id>.out (stdin is
    # closed, stdout is not read). The server mounts exactly one
    # .in file. Where the input/output live depends on the runner:
    # the Docker sandbox mounts them at /input and /output, while
    # the process driver names the same mounts through
    # MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, so check the env vars
    # first and the absolute paths second.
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
        return

    # Local fallback: stdin -> stdout (no /input file present).
    data = list(map(int, sys.stdin.buffer.read().split()))
    out = _solve_data(data)
    sys.stdout.write("\n".join(out))
    if out:
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()

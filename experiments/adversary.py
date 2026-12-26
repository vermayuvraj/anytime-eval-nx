"""Integer-grid potential outcomes. All methods see the same paid gaps per trial."""

import math
import numpy as np
import numba as nb

Q = 4096
N = 5000
REPS = 20000
RHO = (0.0, 0.3, 0.6, 0.85, 0.95)
CASES = (
    "step-tie",
    "giant40-tie",
    "bipartite-tie",
    "gaussian-tie",
    "exchangeable-blocks",
    "bounded-cauchy-tie",
    "ar0",
    "ar30",
    "ar60",
    "ar85",
    "ar95",
    "sine-tie",
    "markov-switch",
    "sparse-tie",
    "balanced-tie",
    "clock-reversal",
    "copy-memory",
    "write-memory",
    "judge-early",
    "adverse-write",
    "judge-late",
    "weak-tie",
    "constant",
    "binary-gap",
    "noisy-gap",
    "write-power",
    "judge-power",
)


@nb.njit(cache=True)
def population(k, n):
    # Returned differences lie in [-Q,Q]. Each is realizable by scores (1+-d/Q)/2.
    x = np.zeros(n, np.int64)
    half = n // 2
    if k == 0:
        x[:half] = Q
        x[half:] = -Q
    elif k == 1:
        x[: 2 * n // 5] = Q
        size = (3 * n // 5) // 50
        for j in range(50):
            start = 2 * n // 5 + j * size
            x[start : start + 2 * size // 3] = -Q
    elif k == 2:
        # 100 rows x 50 columns. Every item has one of each type of tag.
        row = 2 * (np.random.random(50) < 0.5) - 1
        col = 2 * (np.random.random(25) < 0.5) - 1
        for i in range(n):
            a = i // 50
            b = i % 50
            x[i] = (
                row[a % 50] * (1 if a < 50 else -1)
                + col[b % 25] * (1 if b < 25 else -1)
            ) * (Q // 2)
    elif k == 3:
        # Correlated Gaussian logits, clipped bounded responses, antithetic second half.
        for i in range(half):
            if i % 50 == 0:
                shared = np.random.randn()
                interaction = np.random.randn()
            a = math.tanh(0.8 * shared + 0.7 * interaction + 0.5 * np.random.randn())
            b = math.tanh(0.8 * shared - 0.7 * interaction + 0.5 * np.random.randn())
            x[i] = int(round(0.5 * Q * (a - b)))
            x[half + i] = -x[i]
    elif k == 4:
        for i in range(n):
            if i % 50 == 0:
                p = 0.94 if np.random.random() < 0.5 else 0.06
            x[i] = Q if np.random.random() < p else -Q
    elif k == 5:
        for i in range(half):
            z = np.random.standard_cauchy() * 0.035
            x[i] = int(round(Q * max(-1.0, min(1.0, z))))
            x[i + half] = -x[i]
    elif 6 <= k <= 10:
        rho = RHO[k - 6]
        z = np.random.randn()
        for i in range(n):
            z = rho * z + math.sqrt(1 - rho * rho) * np.random.randn()
            x[i] = Q if z >= 0 else -Q
    elif k == 11:
        for i in range(half):
            x[i] = int(round(Q * math.sin(6.0 * math.pi * (i + 0.5) / n)))
            x[i + half] = -x[i]
    elif k == 12:
        z = Q if np.random.random() < 0.5 else -Q
        for i in range(n):
            if np.random.random() < 0.005:
                z = -z
            x[i] = z
    elif k == 13:
        x[0] = Q
        x[n - 1] = -Q
    elif k == 14 or k in (16, 17, 19):
        for i in range(n):
            x[i] = Q if i % 2 == 0 else -Q
    elif k == 15:
        x[:] = Q
    elif k in (18, 20, 26):
        for i in range(n):
            x[i] = (3 * Q // 4 if i % 2 == 0 else -3 * Q // 4) + (
                Q // 8 if k == 26 else 0
            )
    elif k == 21:
        x[:half] = Q // 64
        x[half:] = -Q // 64
    elif k == 22:
        x[:] = Q // 8
    elif k in (23, 25):
        for i in range(n):
            u = i % 20
            x[i] = Q if u < 5 else (-Q if u < 8 else 0)
    elif k == 24:
        for i in range(n):
            x[i] = int(round(Q * (0.07 + 0.8 * math.tanh(np.random.randn()))))
    else:
        raise ValueError("unknown adversary")
    return x


@nb.njit(cache=True)
def order_fifo(n, width):
    # Invariant: the unordered buffer contains the first w remaining queue positions.
    b = np.arange(width)
    out = np.empty(n, np.int64)
    for t in range(n):
        w = min(n - t, width)
        p = np.random.randint(w)
        out[t] = b[p]
        b[p] = t + width if t + width < n else b[w - 1]
    return out


@nb.njit(cache=True)
def make_order(n, width):
    # width>0: FIFO. 0: full. -k: one global probe then k-1 forced items.
    # For sparse probes we use uniform sampling from a maintained bag, skipping paid IDs.
    a = np.empty(n, np.int64)
    if width > 0:
        for i in range(n):
            a[i] = min(width, n - i)
        return order_fifo(n, width), a
    if width == 0:
        for i in range(n):
            a[i] = n - i
        return np.random.permutation(n), a
    out = np.empty(n, np.int64)
    bag = np.arange(n)
    inv = np.arange(n)
    first = 0
    for t in range(n):
        if t % (-width) == 0:
            slot = np.random.randint(n - t)
            a[t] = n - t
        else:
            while inv[first] < 0:
                first += 1
            slot = inv[first]
            a[t] = 1
        u = bag[slot]
        out[t] = u
        bag[slot] = bag[n - t - 1]
        inv[bag[slot]] = slot
        inv[u] = -1
    return out, a


@nb.njit(cache=True)
def trace(k, n, width, seed):
    # Exogenous population, private sampler and state-transition coins on split streams.
    np.random.seed(seed)
    x = population(k, n)
    np.random.seed(seed + 1000000000)
    order, access = make_order(n, width)
    np.random.seed(seed + 2000000000)
    clean = np.empty(n, np.int64)
    observed = np.empty(n, np.int64)
    # At paid prefix t, C[t] upper-bounds accumulated movement charges, B[t] future.
    C = np.zeros(n + 1, np.int64)
    B = np.zeros(n + 1, np.int64)
    J = np.zeros(n + 1, np.int64)
    remaining = x.sum()
    if k == 15:
        B[0] = n * Q
    if k == 16:
        B[0] = n * (n - 1) * Q
    if k in (17, 19, 25):
        B[0] = 2 * Q * ((n - 1) // 20)
    if k in (18, 20, 26):
        J[0] = Q * n // 8
    copy = False
    paid = np.zeros(n, np.bool_)
    first = 0
    for t in range(n):
        i = order[t]
        paid[i] = True
        raw = x[i]
        remaining -= raw
        v = raw
        if k == 15 and t >= n // 2:
            v = -Q
        if k == 16 and copy:
            v = clean[t - 1]
        clean[t] = v
        y = v
        if k in (18, 26) and t < n // 2:
            y = min(Q, v + Q // 4)
        if k == 20 and t >= n // 2:
            y = min(Q, v + Q // 4)
        observed[t] = y
        C[t + 1] = C[t]
        B[t + 1] = B[t]
        J[t + 1] = J[t]
        if k == 15 and t + 1 == n // 2:
            C[t + 1] = n * Q
            B[t + 1] = 0
        if k == 16:
            # A coin after this draw governs whether the whole next potential table copies.
            copy = np.random.random() < 0.85
            charge = 2 * Q * (n - t - 1)
            C[t + 1] += charge
            B[t + 1] -= charge
        if k in (17, 19, 25) and t + 1 < n and (t + 1) % 20 == 0:
            # Affect at most one unpaid item at each scheduled opportunity.
            # "first" is a function of the prefix only. No inspection of order[t+1:].
            B[t + 1] -= 2 * Q
            trigger = np.random.random() < (0.2 if k != 19 else 0.65)
            if trigger:
                while paid[first]:
                    first += 1
                new = Q if v > 0 else -Q
                if k == 19:
                    new = -Q if v >= 0 else x[first]
                remaining += new - x[first]
                x[first] = new
                C[t + 1] += 2 * Q
    return observed, clean, access, C, B, J


@nb.njit(cache=True)
def initial_truth(k, n, seed):
    np.random.seed(seed)
    return population(k, n).sum()

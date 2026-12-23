"""The two optimization problems of ML-CO (Greif et al., arXiv 2402.04463) without Gurobi.

CPCTSP   choose customers and a tour: max sum of prizes - tour length, load <= capacity   (their src/pctsp.jl)
         Exact up to 20 customers: the shortest tour of every subset is tabulated once per instance (Held-Karp),
         a solve is then a scan over the subsets of the customers with a positive prize.
         Above that: insertion, removal, exchange, 2-opt and Or-opt with random restarts.
IRP      the deliveries of the next H periods for known demands, order-up-to policy       (their src/sirp_solver.jl)
         A customer has 2^H delivery plans whose stock cost and loads do not depend on the other customers; what
         couples them is the load of the vehicle and the tour of each period.  Large neighbourhood search: take a few
         customers out, put each back with its best plan.  Tours are kept as sequences.

Customers are numbered from 1 in `dist` (0 is the depot) and from 0 in every other array.
"""
import numpy as np
from numba import njit

BIG = 1e18


@njit(cache=False)
def rnd(seed):
    """xorshift64*: a number in [0, 1); seed is an array of one uint64."""
    x = seed[0]
    x ^= x >> np.uint64(12)
    x ^= x << np.uint64(25)
    x ^= x >> np.uint64(27)
    seed[0] = x
    return float((x * np.uint64(2685821657736338717)) >> np.uint64(11)) / 9007199254740992.0


# --------------------------------------------------------------------------- exact, up to 20 customers
@njit(cache=False)
def tour_table(dist):
    """Length of the shortest tour through every subset of the customers."""
    n = len(dist) - 1
    full = 1 << n
    path = np.full((full, n), np.float32(1e30), np.float32)
    out = np.zeros(full, np.float32)
    for i in range(n):
        path[1 << i, i] = dist[0, i + 1]
    for s in range(1, full):
        best = np.float32(1e30)
        for j in range(n):
            if not s >> j & 1:
                continue
            here = path[s, j]
            if s & (s - 1):                                # more than one customer: extend from the smaller set
                rest, here = s ^ (1 << j), np.float32(1e30)
                for k in range(n):
                    if rest >> k & 1:
                        v = path[rest, k] + np.float32(dist[k + 1, j + 1])
                        if v < here:
                            here = v
                path[s, j] = here
            v = here + np.float32(dist[j + 1, 0])
            if v < best:
                best = v
        out[s] = best
    return out


@njit(cache=False)
def cpctsp_exact(theta, load, cap, table, value, weight):
    """Best subset as a bit mask.  value and weight are work arrays with one place per subset."""
    ids, m = np.zeros(len(theta), np.int64), 0
    for i in range(len(theta)):                            # a customer without a prize only lengthens the tour
        if theta[i] > 0 and load[i] <= cap + 1e-9:
            ids[m] = i
            m += 1
    masks = value[1]
    val = value[0]
    val[0] = weight[0] = 0.0
    masks[0] = 0.0
    best, arg = 0.0, 0
    size = 1
    for b in range(m):
        i = ids[b]
        bit = float(1 << i)
        for s in range(size):
            v, w = val[s] + theta[i], weight[s] + load[i]
            mask = masks[s] + bit
            val[size + s], weight[size + s], masks[size + s] = v, w, mask
            if w <= cap + 1e-9 and v > best:
                net = v - table[int(mask)]
                if net > best:
                    best, arg = net, int(mask)
        size *= 2
    return arg, best


# --------------------------------------------------------------------------- tours as sequences
@njit(cache=False)
def two_opt(p, k, dist):
    """2-opt and Or-opt (segments of 1-3, either direction) on the closed tour p[0..k+1], p[0] = p[k+1] = 0; returns the saving."""
    saved, again = 0.0, True
    while again:
        again = False
        for i in range(1, k):
            for j in range(i + 1, k + 1):
                d = dist[p[i - 1], p[j]] + dist[p[i], p[j + 1]] - dist[p[i - 1], p[i]] - dist[p[j], p[j + 1]]
                if d < -1e-9:
                    a, b = i, j
                    while a < b:
                        p[a], p[b] = p[b], p[a]
                        a += 1
                        b -= 1
                    saved -= d
                    again = True
        for size in range(1, 4):
            i = 1
            while i + size - 1 <= k:
                a, b, before, after = p[i], p[i + size - 1], p[i - 1], p[i + size]
                off = dist[before, a] + dist[b, after] - dist[before, after]
                best, at, flip = -1e-9, -1, False
                if off > 1e-9:
                    for j in range(0, k + 1):
                        if i - 1 <= j <= i + size - 1:
                            continue
                        u, v = p[j], p[j + 1]
                        d = dist[u, a] + dist[b, v] - dist[u, v] - off
                        if d < best:
                            best, at, flip = d, j, False
                        d = dist[u, b] + dist[a, v] - dist[u, v] - off
                        if d < best:
                            best, at, flip = d, j, True
                if at >= 0:
                    seg = p[i:i + size].copy()
                    if flip:
                        seg = seg[::-1].copy()
                    if at < i:
                        for q in range(i - 1, at, -1):
                            p[q + size] = p[q]
                        p[at + 1:at + 1 + size] = seg
                    else:
                        for q in range(i + size, at + 1):
                            p[q - size] = p[q]
                        p[at - size + 1:at + 1] = seg
                    saved -= best
                    again = True
                i += 1
    return saved


@njit(cache=False)
def place(p, k, u, dist):
    """Cheapest place for u in the tour p with k stops: extra length and position."""
    best, at = BIG, 1
    for j in range(1, k + 2):
        d = dist[p[j - 1], u] + dist[u, p[j]] - dist[p[j - 1], p[j]]
        if d < best:
            best, at = d, j
    return best, at


@njit(cache=False)
def put(p, k, u, at):
    for j in range(k + 1, at - 1, -1):
        p[j + 1] = p[j]
    p[at] = u


@njit(cache=False)
def take(p, k, at):
    for j in range(at, k + 1):
        p[j] = p[j + 1]


# --------------------------------------------------------------------------- CPCTSP, any size
@njit(cache=False)
def cp_local(p, k, inside, room, theta, load, dist, ids, m):
    """Improve one CPCTSP solution until no insertion, removal or exchange helps."""
    while True:
        two_opt(p, k, dist)
        best, move, x, y = 1e-9, 0, 0, 0
        for a in range(m):                                 # insert
            i = ids[a]
            if not inside[i] and load[i] <= room:
                d, at = place(p, k, i + 1, dist)
                if theta[i] - d > best:
                    best, move, x, y = theta[i] - d, 1, i, at
        for j in range(1, k + 1):                          # remove
            i = p[j] - 1
            d = dist[p[j - 1], p[j]] + dist[p[j], p[j + 1]] - dist[p[j - 1], p[j + 1]] - theta[i]
            if d > best:
                best, move, x, y = d, 2, i, j
        if not move:                                       # exchange one inside for one outside
            for j in range(1, k + 1):
                out = p[j] - 1
                off = dist[p[j - 1], p[j]] + dist[p[j], p[j + 1]] - dist[p[j - 1], p[j + 1]]
                for a in range(m):
                    i = ids[a]
                    if inside[i] or load[i] > room + load[out]:
                        continue
                    gain = theta[i] - theta[out] + off
                    if gain <= best:
                        continue
                    d = dist[p[j - 1], i + 1] + dist[i + 1, p[j + 1]] - dist[p[j - 1], p[j + 1]]
                    for q in range(1, k + 2):
                        if q == j or q == j + 1:
                            continue
                        e = dist[p[q - 1], i + 1] + dist[i + 1, p[q]] - dist[p[q - 1], p[q]]
                        if e < d:
                            d = e
                    if gain - d > best:
                        best, move, x, y = gain - d, 3, i, j
        if not move:
            break
        if move == 1:
            put(p, k, x + 1, y)
            k += 1
            inside[x] = True
            room -= load[x]
        elif move == 2:
            take(p, k, y)
            k -= 1
            inside[x] = False
            room += load[x]
        else:
            out = p[y] - 1
            take(p, k, y)
            k -= 1
            inside[out] = False
            room += load[out]
            d, at = place(p, k, x + 1, dist)
            put(p, k, x + 1, at)
            k += 1
            inside[x] = True
            room -= load[x]
    value = 0.0
    for j in range(1, k + 2):
        value -= dist[p[j - 1], p[j]]
        if j <= k:
            value += theta[p[j] - 1]
    return value, k, room


@njit(cache=False)
def cpctsp_search(theta, load, cap, dist, kicks, seed):
    """Selected customers (bool) and the value of a good CPCTSP solution."""
    n = len(theta)
    ids, m = np.zeros(n, np.int64), 0
    for i in range(n):
        if theta[i] > 0 and load[i] <= cap + 1e-9:
            ids[m] = i
            m += 1
    best_in, best = np.zeros(n, np.bool_), 0.0
    if m == 0:
        return best_in, best
    p, inside = np.zeros(n + 3, np.int64), np.zeros(n, np.bool_)
    q, keep = np.zeros(n + 3, np.int64), np.zeros(n, np.bool_)
    order = np.argsort(-theta[ids[:m]])
    k, room = 0, cap + 1e-9
    for a in order:                                        # start with everything of value that fits, best prize first
        i = ids[a]
        if load[i] <= room:
            d, at = place(p, k, i + 1, dist)
            put(p, k, i + 1, at)
            k += 1
            inside[i] = True
            room -= load[i]
    value, k, room = cp_local(p, k, inside, room, theta, load, dist, ids, m)
    q[:], keep[:], qk, qroom, here = p, inside, k, room, value
    if value > best:
        best, best_in[:] = value, inside
    for _ in range(kicks):
        p[:], inside[:], k, room = q, keep, qk, qroom
        for _ in range(1 + int(rnd(seed) * max(2, min(5, k // 3)))):   # drop a few, add a few at random
            if k and rnd(seed) < 0.6:
                at = 1 + int(rnd(seed) * k)
                i = p[at] - 1
                take(p, k, at)
                k -= 1
                inside[i] = False
                room += load[i]
            else:
                i = ids[int(rnd(seed) * m)]
                if not inside[i] and load[i] <= room:
                    d, at = place(p, k, i + 1, dist)
                    put(p, k, i + 1, at)
                    k += 1
                    inside[i] = True
                    room -= load[i]
        value, k, room = cp_local(p, k, inside, room, theta, load, dist, ids, m)
        if value > here - 1e-9:
            q[:], keep[:], qk, qroom, here = p, inside, k, room, value
        if value > best:
            best, best_in[:] = value, inside
    return best_in, best


@njit(cache=False)
def cpctsp_batch(thetas, loads, cap, dist, table, kicks, seed):
    """One CPCTSP per row of thetas; row r belongs to the state loads[r]."""
    rows, n = thetas.shape
    out = np.zeros((rows, n), np.bool_)
    if len(table) > 1:
        value, weight = np.zeros((2, len(table))), np.zeros(len(table))
        for r in range(rows):
            mask, _ = cpctsp_exact(thetas[r], loads[r], cap, table, value, weight)
            for i in range(n):
                out[r, i] = mask >> i & 1
    else:
        for r in range(rows):
            out[r], _ = cpctsp_search(thetas[r], loads[r], cap, dist, kicks, seed)
    return out


# --------------------------------------------------------------------------- IRP with known demands
@njit(cache=False)
def irp(inv, top, demand, hold, pen, cap, dist, rounds, seed):
    """Delivery plan [n, H] for known demands [n, H] and its cost."""
    n, H = demand.shape
    plans = 1 << H
    stock, qty = np.zeros((n, plans)), np.zeros((n, plans, H))
    for i in range(n):                                     # cost and loads of every plan of every customer
        for a in range(plans):
            s, c = inv[i], 0.0
            for t in range(H):
                if a >> t & 1:
                    qty[i, a, t] = top[i] - s
                    s = top[i]
                s -= demand[i, t]
                if s < 0:
                    c -= s * pen[i]
                    s = 0.0
                c += s * hold[i]
            stock[i, a] = c
    P, K = np.zeros((H, n + 3), np.int64), np.zeros(H, np.int64)
    room, plan = np.full(H, cap + 1e-6), np.full(n, -1, np.int64)
    detour, spot, price = np.zeros(H), np.zeros(H, np.int64), np.ones(H)

    length = np.zeros(H)
    order = np.arange(n)
    for a in range(n - 1, 0, -1):
        b = int(rnd(seed) * (a + 1))
        order[a], order[b] = order[b], order[a]
    for i in order:
        best_plan(i, n, H, plans, P, K, room, plan, stock, qty, length, detour, spot, dist, price)
    for t in range(H):
        length[t] -= two_opt(P[t], K[t], dist)
    cost = length.sum()
    for i in range(n):
        cost += stock[i, plan[i]]
    bP, bK, broom, bplan, blength, bcost = P.copy(), K.copy(), room.copy(), plan.copy(), length.copy(), cost
    cP, cK, croom, cplan, clength, ccost = P.copy(), K.copy(), room.copy(), plan.copy(), length.copy(), cost
    gone = np.zeros(n, np.int64)
    temp = 0.01 * cost + 1e-9
    cool = 0.01 ** (1.0 / max(1, rounds))
    for _ in range(rounds):
        most = max(2, min(n, 2 + int(rnd(seed) * min(10, max(2, n // 2)))))
        first = int(rnd(seed) * n)                         # the customers near one customer, or any
        near = rnd(seed) < 0.6
        m = 0
        if near:
            idx = np.argsort(dist[first + 1, 1:])
            for i in idx:
                if m >= most:
                    break
                if rnd(seed) < 0.7:
                    gone[m] = i
                    m += 1
        else:
            while m < most:
                i, new = int(rnd(seed) * n), True
                for a in range(m):
                    if gone[a] == i:
                        new = False
                if new:
                    gone[m] = i
                    m += 1
        for a in range(m):
            i = gone[a]
            for t in range(H):
                if plan[i] >> t & 1:
                    at = 1
                    while P[t, at] != i + 1:
                        at += 1
                    length[t] -= dist[P[t, at - 1], i + 1] + dist[i + 1, P[t, at + 1]] - dist[P[t, at - 1], P[t, at + 1]]
                    take(P[t], K[t], at)
                    K[t] -= 1
                    room[t] += qty[i, plan[i], t]
            plan[i] = -1
        price[:] = 1.0                                     # one customer alone never pays for a new tour: make some days cheap, others dear
        if rnd(seed) < 0.7:
            for t in range(H):
                if rnd(seed) < 0.5:
                    price[t] = 1.6 * rnd(seed)
        for a in range(m - 1, 0, -1):
            b = int(rnd(seed) * (a + 1))
            gone[a], gone[b] = gone[b], gone[a]
        for a in range(m):
            best_plan(gone[a], n, H, plans, P, K, room, plan, stock, qty, length, detour, spot, dist, price)
        for t in range(H):
            length[t] -= two_opt(P[t], K[t], dist)
        cost = length.sum()
        for i in range(n):
            cost += stock[i, plan[i]]
        temp *= cool
        if cost < ccost - temp * np.log(rnd(seed) + 1e-300):
            cP[:], cK[:], croom[:], cplan[:], clength[:], ccost = P, K, room, plan, length, cost
            if cost < bcost - 1e-9:
                bP[:], bK[:], broom[:], bplan[:], blength[:], bcost = P, K, room, plan, length, cost
        else:
            P[:], K[:], room[:], plan[:], length[:] = cP, cK, croom, cplan, clength
    out = np.zeros((n, H), np.bool_)
    for i in range(n):
        for t in range(H):
            out[i, t] = bplan[i] >> t & 1
    return out, bcost


@njit(cache=False)
def best_plan(i, n, H, plans, P, K, room, plan, stock, qty, length, detour, spot, dist, price):
    """Give customer i the plan that adds the least cost, tours extended by cheapest insertion."""
    for t in range(H):
        detour[t], spot[t] = place(P[t], K[t], i + 1, dist)
    best, arg = BIG, 0
    for a in range(plans):
        c = stock[i, a]
        if c >= best:
            continue
        for t in range(H):
            if a >> t & 1:
                c += detour[t] * price[t]
                if qty[i, a, t] > room[t]:
                    c = BIG
                    break
        if c < best:
            best, arg = c, a
    plan[i] = arg
    for t in range(H):
        if arg >> t & 1:
            put(P[t], K[t], i + 1, spot[t])
            K[t] += 1
            room[t] -= qty[i, arg, t]
            length[t] += detour[t]
    return best


def irp_cost(plan, inv, top, demand, hold, pen, cap, tour):
    """Cost of a plan, computed the slow way (for the checks)."""
    inv, total = inv.astype(float).copy(), 0.0
    for t in range(plan.shape[1]):
        q = (top - inv) * plan[:, t]
        assert q.sum() <= cap + 1e-6
        after = inv + q - demand[:, t]
        inv = np.maximum(after, 0)
        total += float(inv @ hold + np.maximum(-after, 0) @ pen) + tour(np.flatnonzero(plan[:, t]))
    return total

"""Better routes for DDWP: the insertion heuristic of wave_task.py, improved by ruin and recreate.

insert() has the arguments and the result of wave_task.insert.  It starts from the routes of that heuristic and then
repeats: take short strings of neighbouring stops out of a few nearby routes, put them back one by one at their
cheapest feasible place, keep the result with the acceptance rule of simulated annealing.  This is SISR (Christiaens
and Vanden Berghe, Transportation Science 2020) without its fleet-size part.  The random numbers come from a small
generator with a fixed seed, so the same wave always gets the same routes, on every machine.

    install(steps)   makes wave_task (and everything that calls wave_task.insert) use it
"""
import numpy as np
from numba import njit

STEPS = 15                                                # steps per request of the wave, so that large waves are not routed worse than small ones


@njit(cache=False)
def _uniform(seed):
    """xorshift64*: a number in [0, 1); seed is an array of one uint64."""
    x = seed[0]
    x ^= x >> np.uint64(12)
    x ^= x << np.uint64(25)
    x ^= x >> np.uint64(27)
    seed[0] = x
    return float((x * np.uint64(2685821657736338717)) >> np.uint64(11)) / 9007199254740992.0


@njit(cache=False)
def _times(R, r, size, early, late, mat, tw, service):
    """Earliest and latest start of service of every stop of route r."""
    clock, prev = tw[0, 0] + service[0], 0
    for i in range(1, size + 1):
        v = R[r, i]
        clock = max(clock + mat[prev, v], tw[v, 0])
        early[v] = clock
        clock += service[v]
        prev = v
    nxt, at = 0, tw[0, 1]
    for i in range(size, 0, -1):
        v = R[r, i]
        at = min(tw[v, 1], at - mat[v, nxt] - service[v])
        late[v] = at
        nxt = v


@njit(cache=False)
def improve(R, S, count, mat, tw, demand, capacity, service, steps, seed0):
    """Ruin and recreate on routes R (row r: 0, stops, 0) with S[r] stops; returns the best routes, sizes, their number and cost."""
    n = mat.shape[0] - 1
    seed = np.array([seed0], dtype=np.uint64)
    rows = n + 1
    A = np.zeros((rows, n + 2), np.int64)
    A[:count] = R[:count]
    size, load = np.zeros(rows, np.int64), np.zeros(rows, np.int64)
    size[:count] = S[:count]
    where, early, late = np.zeros(n + 1, np.int64), np.zeros(n + 1, np.int64), np.zeros(n + 1, np.int64)
    cost = 0
    for r in range(count):
        prev = 0
        for i in range(1, size[r] + 1):
            v = A[r, i]
            where[v] = r
            load[r] += demand[v]
            cost += mat[prev, v]
            prev = v
        cost += mat[prev, 0]
        _times(A, r, size[r], early, late, mat, tw, service)
    near = min(n, 60)
    adj = np.zeros((n + 1, near), np.int64)
    for v in range(1, n + 1):
        adj[v] = 1 + np.argsort(mat[v, 1:] + mat[1:, v])[:near]
    best, best_cost, best_size, best_count = A[:count].copy(), cost, size[:count].copy(), count
    # what a step may have to undo
    B, bsize, bload, saved, order = np.zeros((rows, n + 2), np.int64), np.zeros(rows, np.int64), np.zeros(rows, np.int64), np.zeros(rows, np.int64), np.zeros(n, np.int64)
    hot = max(1.0, 0.05 * cost / max(1, n + count))
    cool = 0.02 ** (1.0 / max(1, steps))
    ruined, out, key = np.zeros(rows, np.bool_), np.zeros(n + 1, np.int64), np.zeros(n + 1)
    for step in range(steps):
        old_count, old_cost, touched = count, cost, 0
        # ---- ruin
        longest = max(1, min(10, n // max(1, count)))
        most = 4.0 * 10.0 / (1.0 + longest) - 1.0
        strings = int(1 + _uniform(seed) * max(1.0, most))
        start = 1 + int(_uniform(seed) * n)
        m = 0
        for a in range(near):
            if touched >= strings:
                break
            c = adj[start, a] if a > 0 else start
            r = where[c]
            if r < 0 or ruined[r]:
                continue
            ruined[r] = True
            B[r, :size[r] + 2], bsize[r], bload[r] = A[r, :size[r] + 2], size[r], load[r]
            saved[touched] = r
            touched += 1
            length = 1 + int(_uniform(seed) * min(size[r], longest))
            pos = 1
            while A[r, pos] != c:
                pos += 1
            keep = 0
            if length > 1 and length < size[r] and _uniform(seed) < 0.5:       # keep a few stops in the middle of the string
                while length + keep < size[r] and _uniform(seed) < 0.99 and keep < 3:
                    keep += 1
            span = length + keep
            lo, hi = max(1, pos - span + 1), min(pos, size[r] - span + 1)
            first = lo + int(_uniform(seed) * (hi - lo + 1))
            skip = first + int(_uniform(seed) * (length + 1)) if keep else first + span
            w = 1
            for i in range(1, size[r] + 1):
                v = A[r, i]
                if first <= i < first + span and not (skip <= i < skip + keep):
                    out[m] = v
                    m += 1
                    where[v] = -1
                    load[r] -= demand[v]
                else:
                    A[r, w] = v
                    w += 1
            A[r, w:size[r] + 2] = 0
            prev = 0
            for i in range(1, bsize[r] + 1):
                cost -= mat[prev, B[r, i]]
                prev = B[r, i]
            cost -= mat[prev, 0]
            size[r] = w - 1
            prev = 0
            for i in range(1, size[r] + 1):
                cost += mat[prev, A[r, i]]
                prev = A[r, i]
            if size[r]:
                cost += mat[prev, 0]
            _times(A, r, size[r], early, late, mat, tw, service)
        # ---- recreate
        pick = _uniform(seed)
        for i in range(m):
            v = out[i]
            if pick < 0.25:
                key[i] = _uniform(seed)
            elif pick < 0.45:
                key[i] = -demand[v]
            elif pick < 0.55:
                key[i] = -mat[0, v]
            elif pick < 0.65:
                key[i] = mat[0, v]
            elif pick < 0.75:
                key[i] = tw[v, 1] - tw[v, 0]
            elif pick < 0.87:
                key[i] = tw[v, 0]
            else:
                key[i] = tw[v, 1]
        order[:m] = np.argsort(key[:m], kind='mergesort')
        for i in range(m):
            u = out[order[i]]
            gain, rbest, pos = mat[0, u] + mat[u, 0], count, 1
            for r in range(count):
                if load[r] + demand[u] > capacity or not size[r]:
                    continue
                for j in range(1, size[r] + 2):
                    a, b = A[r, j - 1], A[r, j]
                    delta = mat[a, u] + mat[u, b] - mat[a, b]
                    if delta >= gain:
                        continue
                    ready = (early[a] + service[a] if a else tw[0, 0] + service[0]) + mat[a, u]
                    if ready > tw[u, 1]:
                        break                                                   # later places are later still
                    ready = max(ready, tw[u, 0]) + service[u] + mat[u, b]
                    if ready > (late[b] if b else tw[0, 1]):
                        continue
                    if _uniform(seed) < 0.01:
                        continue
                    gain, rbest, pos = delta, r, j
            if rbest == count:
                for r in range(count):                                           # a route that was emptied is used again
                    if not size[r]:
                        rbest = r
                        break
                else:
                    count += 1
                    size[rbest] = load[rbest] = 0
                    A[rbest, :2] = 0
            r = rbest
            if r < old_count and not ruined[r]:
                ruined[r] = True
                B[r, :size[r] + 2], bsize[r], bload[r] = A[r, :size[r] + 2], size[r], load[r]
                saved[touched] = r
                touched += 1
            for j in range(size[r] + 1, pos - 1, -1):
                A[r, j + 1] = A[r, j]
            A[r, pos] = u
            size[r] += 1
            load[r] += demand[u]
            where[u] = r
            cost += gain
            _times(A, r, size[r], early, late, mat, tw, service)
        # ---- keep or undo
        hot *= cool
        if cost < old_cost - hot * np.log(_uniform(seed) + 1e-300):
            for r in range(count - 1, -1, -1):                                   # drop empty routes
                if not size[r]:
                    count -= 1
                    if r != count:
                        A[r, :size[count] + 2], size[r], load[r] = A[count, :size[count] + 2], size[count], load[count]
                        for i in range(1, size[r] + 1):
                            where[A[r, i]] = r
                    size[count] = load[count] = 0
            if cost < best_cost:
                best, best_cost, best_size, best_count = A[:count].copy(), cost, size[:count].copy(), count
        else:
            for t in range(touched):
                r = saved[t]
                A[r, :bsize[r] + 2], size[r], load[r] = B[r, :bsize[r] + 2], bsize[r], bload[r]
                for i in range(1, size[r] + 1):
                    where[A[r, i]] = r
                _times(A, r, size[r], early, late, mat, tw, service)
            count, cost = old_count, old_cost
        ruined[:] = False
    for r in range(best_count):                                                 # nothing behind the last stop, as wave_task.insert
        best[r, best_size[r] + 1:] = 0
    return best, best_size, best_count, best_cost


def make(plain, steps=STEPS):
    """The improved version of wave_task.insert (`plain`)."""
    def insert(order, mat, tw, demand, capacity, service, release):
        order = np.asarray(order, np.int64)
        routes, sizes = plain(order, mat, tw, demand, capacity, service, release)
        if len(order) < 2 or steps <= 0 or (np.asarray(release)[order] > tw[0, 0]).any():
            return routes, sizes                          # requests that are not there yet: only the old heuristic knows them
        ids = np.concatenate((np.zeros(1, np.int64), order))
        local = np.zeros(len(mat), np.int64)
        local[ids] = np.arange(len(ids))
        R = np.zeros((len(routes), len(ids) + 1), np.int64)
        R[:] = local[routes[:, :len(ids) + 1]]
        i64 = lambda a: np.ascontiguousarray(a, np.int64)
        best, size, count, _ = improve(R, i64(sizes), len(R), i64(np.asarray(mat)[np.ix_(ids, ids)]), i64(np.asarray(tw)[ids]), i64(np.asarray(demand)[ids]),
                                       int(capacity), i64(np.asarray(service)[ids]), max(100, int(steps * len(order))), 88172645463325252)
        out = np.zeros((count, len(ids) + 1), np.int64)
        out[:] = ids[best]
        return out, size
    insert.steps = steps
    return insert


def install(steps=STEPS):
    """wave_task.route looks insert up in its module, so replacing it there changes the environment of every method."""
    import wave_task
    if not hasattr(wave_task, 'plain_insert'):
        wave_task.plain_insert = wave_task.insert
    wave_task.insert = make(wave_task.plain_insert, steps)
    return wave_task.insert

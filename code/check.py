#!/usr/bin/env python3
"""Numerical checks of inequalities used in the proof, on small regular graphs.

Standard library only.  Run:  python3 code/check.py
These are sanity checks on small instances; they are not part of the proof.
The tail bound for many walks is not tested: it says something only for very
large parameters.
"""
import math
from collections import defaultdict
from fractions import Fraction as Fr


def graph(n, edges):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    d = len(adj[0])
    assert all(len(a) == d == len(set(a)) and i not in a for i, a in enumerate(adj))
    return adj


def cycle(n):
    return graph(n, [(i, (i + 1) % n) for i in range(n)])


def complete(n):
    return graph(n, [(i, j) for i in range(n) for j in range(i + 1, n)])


def bipartite(h):
    return graph(2 * h, [(i, h + j) for i in range(h) for j in range(h)])


def cube(dim):
    return graph(1 << dim, [(i, i | 1 << b) for i in range(1 << dim)
                            for b in range(dim) if not i >> b & 1])


def petersen():
    return graph(10, [e for i in range(5) for e in
                      ((i, (i + 1) % 5), (5 + i, 5 + (i + 2) % 5), (i, 5 + i))])


def clique_ring(blocks, size):
    """Copies of K_size minus one edge, joined in a ring ((size-1)-regular)."""
    edges = []
    for c in range(blocks):
        base = c * size
        edges += [(base + i, base + j) for i in range(size)
                  for j in range(i + 1, size) if (i, j) != (0, 1)]
        edges.append((base + 1, (c + 1) % blocks * size))
    return graph(blocks * size, edges)


def solve(matrix, rhs):
    """Gauss-Jordan over the rationals: return X with matrix * X = rhs."""
    n = len(matrix)
    w = [list(matrix[i]) + list(rhs[i]) for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if w[r][c] != 0)
        w[c], w[p] = w[p], w[c]
        piv = w[c][c]
        w[c] = [x / piv for x in w[c]]
        for r in range(n):
            if r != c and w[r][c] != 0:
                f = w[r][c]
                w[r] = [a - f * b for a, b in zip(w[r], w[c])]
    return [row[n:] for row in w]


def setup(adj):
    """A = I - P, the resistance D, and graph distances, all exact."""
    n, d = len(adj), len(adj[0])
    a = [[Fr(1, 2) if i == j else Fr(-1, 2 * d) if j in adj[i] else Fr(0)
          for j in range(n)] for i in range(n)]
    inv = solve([[a[i][j] + Fr(1, n) for j in range(n)] for i in range(n)],
                [[Fr(int(i == j)) for j in range(n)] for i in range(n)])
    res = [[inv[x][x] + inv[y][y] - 2 * inv[x][y] for y in range(n)] for x in range(n)]
    dist = []
    for s in range(n):
        row, frontier = {s: 0}, [s]
        for x in frontier:
            for y in adj[x]:
                if y not in row:
                    row[y] = row[x] + 1
                    frontier.append(y)
        assert len(row) == n, "graph is not connected"
        dist.append([row[y] for y in range(n)])
    return a, res, dist


def is_psd(m):
    """Exact test that a symmetric rational matrix is positive semidefinite."""
    m = [list(row) for row in m]
    n = len(m)
    for c in range(n):
        piv = m[c][c]
        if piv < 0:
            return False
        if piv == 0:
            if any(m[c][j] != 0 for j in range(c + 1, n)):
                return False
            continue
        for i in range(c + 1, n):
            f = m[i][c] / piv
            if f:
                for j in range(c + 1, n):
                    m[i][j] -= f * m[c][j]
    return True


def averaging_holds(a, mu, y, big_r):
    """sum mu(x) (f(x)-f(y))^2 <= R E(f) for all f (take f(y) = 0)."""
    idx = [x for x in range(len(a)) if x != y]
    return is_psd([[big_r * a[i][j] - (mu.get(i, 0) if i == j else 0)
                    for j in idx] for i in idx])


def check_geometry(adj):
    n, d = len(adj), len(adj[0])
    a, res, dist = setup(adj)
    # path bounds, Foster's identity (over oriented edges), ball growth
    for x in range(n):
        for y in range(n):
            if x != y:
                assert 2 <= res[x][y] <= 2 * d * dist[x][y] <= 6 * n
    assert sum(res[x][y] for x in range(n) for y in adj[x]) == 4 * d * (n - 1)
    for y in range(n):
        for h in range(1, n):
            assert 3 * sum(dist[y][x] <= h for x in range(n)) >= min(3 * n, h * d)
    # averaging sets
    for r in {Fr(1), Fr(3, 2), Fr(2 * d - 1, 2), Fr(d), Fr(2 * d + 1, 2),
              Fr(2 * d), Fr(n, 2), Fr(n)}:
        if not 1 <= r <= n:
            continue
        for y in range(n):
            s_set = ([x for x in range(n) if dist[y][x] <= r // d]
                     if r >= d else adj[y])
            assert 6 * len(s_set) >= r
            assert averaging_holds(a, {x: Fr(1, len(s_set)) for x in s_set}, y, 2 * r)
    # resistance nets
    for s in {Fr(1, 2), Fr(1), Fr(2), Fr(4), Fr(8), Fr(32 * d - 1, 2),
              Fr(16 * d), Fr(n, 2), Fr(n)}:
        if not 0 < s <= n:
            continue
        net = []
        for x in range(n):
            if all(res[x][z] > s for z in net):
                net.append(x)
        assert len(net) * s <= 128 * n
        assert all(min(res[x][z] for z in net) <= s for x in range(n))
        assert s > 1 or len(net) == n
        owned = [x for z in net for x in range(n) if res[x][z] < s / 4]
        assert len(owned) == len(set(owned))        # the sets U_y are disjoint
        if s < 16 * d:
            heavy = [z for z in net
                     if 2 * sum(res[x][z] >= s / 4 for x in adj[z]) >= d]
            assert len(heavy) * s < 32 * n
            assert (len(net) - len(heavy)) * d <= 2 * n
        else:
            h = s // (16 * d)
            for z in net:
                assert all(res[x][z] < s / 4 for x in range(n) if dist[z][x] <= h)
                assert 96 * sum(res[x][z] < s / 4 for x in range(n)) >= s
    # commute-time identity and hitting-time bound (second single-walk proof)
    hit = [[Fr(0)] * n for _ in range(n)]           # hit[x][y] = E_x[H_y]
    for y in range(n):
        idx = [x for x in range(n) if x != y]
        sol = solve([[a[i][j] for j in idx] for i in idx], [[Fr(1)] for _ in idx])
        for x, row in zip(idx, sol):
            hit[x][y] = row[0]
    for x in range(n):
        for y in range(n):
            assert hit[x][y] + hit[y][x] == n * res[x][y]
            assert hit[x][y] <= 6 * n * n


def lazy_cover_times(adj):
    """Exact E_x[cover time] of one lazy walk, for every start x."""
    n, d = len(adj), len(adj[0])
    full = (1 << n) - 1
    value = {(x, full): Fr(0) for x in range(n)}
    for mask in sorted(range(1, full), key=lambda s: -bin(s).count("1")):
        inside = [x for x in range(n) if mask >> x & 1]
        pos = {x: i for i, x in enumerate(inside)}
        mat = [[Fr(int(i == j)) for j in range(len(inside))] for i in range(len(inside))]
        rhs = [[Fr(2)] for _ in inside]             # E = 2 + average over neighbours
        for i, x in enumerate(inside):
            for y in adj[x]:
                if y in pos:
                    mat[i][pos[y]] -= Fr(1, d)
                else:
                    rhs[i][0] += value[y, mask | 1 << y] / d
        for x, row in zip(inside, solve(mat, rhs)):
            value[x, mask] = row[0]
    return [value[x, 1 << x] for x in range(n)]


def occupation_law(adj, k, t):
    """Exact law of 2L (a tuple of integers) for k walks from uniform starts."""
    n, d = len(adj), len(adj[0])
    state = defaultdict(Fr)                          # (position, 2L) -> probability
    for x in range(n):
        state[x, tuple(int(z == x) for z in range(n))] += Fr(1, n)
    for time in range(1, t + 1):
        weight = 1 if time == t else 2               # half weight at the end
        new = defaultdict(Fr)
        for (x, occ), p in state.items():
            for z, step in [(x, Fr(1, 2))] + [(z, Fr(1, 2 * d)) for z in adj[x]]:
                occ2 = list(occ)
                occ2[z] += weight
                new[z, tuple(occ2)] += p * step
        state = new
    single = defaultdict(Fr)
    for (_, occ), p in state.items():
        single[occ] += p
    total = {(0,) * n: Fr(1)}
    for _ in range(k):
        new = defaultdict(Fr)
        for left, p in total.items():
            for right, q in single.items():
                new[tuple(i + j for i, j in zip(left, right))] += p * q
        total = new
    assert sum(total.values()) == 1
    assert all(sum(occ) == 2 * k * t for occ in total)
    return total


def check_comparison(adj, k, t):
    """The occupation comparison lemma and its exponential moment, at y = 0."""
    n, y = len(adj), 0
    a, res, _ = setup(adj)
    law = occupation_law(adj, k, t)
    measures = [{x: Fr(1)} for x in range(1, n)]
    measures.append({x: Fr(1, len(adj[y])) for x in adj[y]})
    measures.append({x: Fr(1, n) for x in range(n)})
    for mu in measures:
        big_r = sum(p * res[x][y] for x, p in mu.items())
        assert averaging_holds(a, mu, y, big_r)
        joint = defaultdict(Fr)                      # (<mu,L>, L(y)) -> probability
        for occ, p in law.items():
            joint[sum(w * occ[x] for x, w in mu.items()) / 2, Fr(occ[y], 2)] += p
        for u2 in {i for i, _ in joint}:
            for v2 in {j for _, j in joint} | {Fr(1, 100)}:
                if 0 < v2 < u2:
                    prob = sum(p for (i, j), p in joint.items() if i >= u2 and j <= v2)
                    gap = math.sqrt(u2) - math.sqrt(v2)
                    assert float(prob) <= math.exp(-gap ** 2 / float(big_r)) + 1e-12
        for u, v in ((1.0, 0.5), (2.0, 1.0)):
            q, scale = v / u, float(big_r)
            f = [(1 - q) / scale * (float(mu.get(x, 0)) - (x == y) / q) for x in range(n)]
            moment = sum(float(p) * math.exp(sum(f[x] * occ[x] / 2 for x in range(n)))
                         for occ, p in law.items())
            assert moment <= 1 + 1e-12


def check_constants():
    assert 0.5 - math.exp(-1) > 1 / 8
    assert (1 / math.sqrt(2) - 0.5) ** 2 / 2 > 1 / 64 and 23 ** 2 > 512
    assert 16 * math.exp(-6) < 0.5 and 128 * (2 + 32) == 4352
    for lam in (2.0, 5.0, 16.0):
        series = sum(16 ** j * math.exp(-lam * 4 ** (j - 1)) for j in range(1, 12))
        assert series <= 32 * math.exp(-lam)
    assert 4352 * math.exp(-16) < 0.5
    assert all(4352 * k ** 3 <= (k + 1) ** 16 for k in range(1, 20001))
    assert next(k for k in range(1, 20000) if 1024 * math.log(k + 1) < k) == 9365
    assert 2 * 1024 ** 2 + 2060 / math.log(2) ** 2 < 2060 * 1024 ** 2
    for n in (2, 3, 10, 100):                        # the case r < 1, in logarithms
        k = 2
        while k <= 1024 * n * math.log(k + 1):
            k *= 2
        assert k > n
        assert k * math.log1p(-1 / n) <= -k / n <= -1024 * math.log(k + 1)
        a = n * math.log(k + 1) / k
        assert 3 * math.log(n) - 1024 * math.log(k + 1) <= 2 * math.log(a)


def main():
    check_constants()
    print("constants: ok")
    for name, adj in [("K_2", complete(2)), ("C_5", cycle(5)), ("C_12", cycle(12)),
                      ("C_36", cycle(36)), ("K_6", complete(6)),
                      ("K_4,4", bipartite(4)), ("Q_3", cube(3)), ("Q_4", cube(4)),
                      ("Petersen", petersen()), ("ring 4 x (K_4-e)", clique_ring(4, 4)),
                      ("ring 3 x (K_5-e)", clique_ring(3, 5))]:
        check_geometry(adj)
        print("geometry and hitting times:", name, "ok")
    for name, adj in [("C_5", cycle(5)), ("C_8", cycle(8)), ("K_6", complete(6)),
                      ("Q_3", cube(3)), ("Petersen", petersen())]:
        n = len(adj)
        times = lazy_cover_times(adj)
        assert max(times) <= 4 * n * n
        if name.startswith("C_"):
            assert all(v == n * (n - 1) for v in times)   # known value on the cycle
        print("single walk:", name, "max expected cover time", float(max(times)))
    for name, adj in [("C_5", cycle(5)), ("C_6", cycle(6)), ("K_4", complete(4)),
                      ("K_3,3", bipartite(3))]:
        for k in (1, 2):
            for t in (1, 2, 3):
                check_comparison(adj, k, t)
        print("occupation comparison:", name, "ok")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()

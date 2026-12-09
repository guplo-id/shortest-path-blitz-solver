"""Exact single-source shortest path solver for make.fun's Shortest Path Blitz.

Reads one case from a file (the only file in /input, or the path in
$SP_INPUT for local runs) and writes one answer line per query to the
matching file in /output (or $SP_OUTPUT). Standard input is never read
and standard output is never used.

Per distinct query source the solver runs Dijkstra's algorithm with a
binary heap (heapq) over exact Python integers -- never floats, so
answers past 2**53 stay exact. The search for a source stops as soon as
every target asked from that source is settled, and repeated (source,
target) pairs are answered from a per-source cache. Distances are kept
in one list shared by all sources, with a stamp array marking which
entries belong to the current run, so a new source costs no O(N)
re-initialisation (this matters for the many-sources test).

The graph is stored in CSR form -- one flat neighbour array, one flat
weight array and one offsets array -- so the relaxation loop walks two
plain lists of ints instead of unpacking (node, weight) tuples, which
is measurably faster in CPython and decides the timing heat.

No edge is dropped and no node is pruned: parallel edges, zero-weight
edges and zero-weight cycles are all handled by Dijkstra as written
(the lightest parallel edge wins naturally; a zero-weight edge is
relaxed like any other). A query with s == t answers 0 without a
search; an unreached target answers -1.
"""

import os
from heapq import heappop, heappush

INF = 1 << 62


def _paths():
    inp = os.environ.get("SP_INPUT")
    outp = os.environ.get("SP_OUTPUT")
    if inp is None:
        name = sorted(os.listdir("/input"))[0]
        inp = "/input/" + name
        outp = "/output/" + (name[:-3] + ".out" if name.endswith(".in")
                             else name + ".out")
    if outp is None:
        base = os.path.basename(inp)
        outp = "/output/" + (base[:-3] + ".out" if base.endswith(".in")
                             else base + ".out")
    return inp, outp


def main():
    inp, outp = _paths()
    with open(inp, "rb") as f:
        it = map(int, f.read().split())
    n = next(it)
    m = next(it)
    q = next(it)

    # Build the CSR adjacency: count out-degrees, prefix-sum into
    # offsets, then fill the flat neighbour/weight arrays in one pass.
    # Parallel edges are all kept, in input order.
    deg = [0] * n
    raw = [0] * (3 * m)
    for i in range(m):
        u = next(it)
        v = next(it)
        w = next(it)
        raw[3 * i] = u
        raw[3 * i + 1] = v
        raw[3 * i + 2] = w
        deg[u] += 1
    off = [0] * (n + 1)
    for u in range(n):
        off[u + 1] = off[u] + deg[u]
    nbr = [0] * m
    wgt = [0] * m
    cursor = off[:-1]
    for i in range(m):
        u = raw[3 * i]
        pos = cursor[u]
        nbr[pos] = raw[3 * i + 1]
        wgt[pos] = raw[3 * i + 2]
        cursor[u] = pos + 1
    del raw, deg, cursor

    # Group queries by source; per source, target -> query indexes.
    by_src = {}
    for qi in range(q):
        s = next(it)
        t = next(it)
        by_src.setdefault(s, {}).setdefault(t, []).append(qi)

    ans = [-1] * q
    dist = [0] * n
    stamp = [0] * n
    run = 0
    heappush_local = heappush
    heappop_local = heappop

    for s, targets in by_src.items():
        # s == t answers 0 with no search.
        if s in targets:
            for qi in targets.pop(s):
                ans[qi] = 0
        if not targets:
            continue
        run += 1
        dist[s] = 0
        stamp[s] = run
        heap = [(0, s)]
        remaining = len(targets)
        while heap and remaining:
            d, u = heappop_local(heap)
            if stamp[u] != run or d != dist[u]:
                continue
            pending = targets.get(u)
            if pending is not None:
                del targets[u]
                for qi in pending:
                    ans[qi] = d
                remaining -= 1
                if remaining == 0:
                    break
            for pos in range(off[u], off[u + 1]):
                v = nbr[pos]
                nd = d + wgt[pos]
                if stamp[v] != run or nd < dist[v]:
                    stamp[v] = run
                    dist[v] = nd
                    heappush_local(heap, (nd, v))

    os.makedirs(os.path.dirname(outp) or ".", exist_ok=True)
    with open(outp, "w") as f:
        f.write("\n".join(map(str, ans)))
        f.write("\n")


if __name__ == "__main__":
    main()

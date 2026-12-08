"""Exact coefficient counts for the proposed directional spherical estimator.
Orbits of index tuples under Z5 (absolute orientation), optional parity (g -> -g),
and the exact exchange identities of each statistic. Bins: 4 (10 unordered, 16 ordered)."""
import itertools, sys
G = 5
def orbits(tuples, gens):
    tuples = list(tuples); par = {t: t for t in tuples}
    def find(t):
        while par[t] != t: par[t] = par[par[t]]; t = par[t]
        return t
    for t in tuples:
        for g in gens:
            u = g(t)
            if u in par: par[find(t)] = find(u)
    return len({find(t) for t in tuples})
def rot(idx):   # shift all orientation slots by +1
    return lambda t: tuple((x + 1) % G if i in idx else x for i, x in enumerate(t))
def par_(idx):
    return lambda t: tuple((-x) % G if i in idx else x for i, x in enumerate(t))
def count(nj, parity):
    J = range(nj); R = range(G); out = {}
    # P00(j,g) symmetric in a<->b
    o = orbits([(j, g) for j in J for g in R], [rot({1})] + ([par_({1})] if parity else []))
    out['P00'] = (o, o, 10 * o)
    o = o  # S1 same orbit structure, per bin
    out['S1'] = (o, None, 4 * o)
    # D01(jl,gl ; jm,gm), jl <= jm (jm finer or equal), ordered pairs, no exchange identity
    T = [(jl, gl, jm, gm) for jl in J for jm in J if jl <= jm for gl in R for gm in R]
    gens = [rot({1, 3})] + ([par_({1, 3})] if parity else [])
    o = orbits(T, gens); out['D01'] = (o, o, 16 * o)
    # D11(j,g ; j',g'): cross unordered pair: all ordered (j,j'); auto: exchange; drop raw-redundant (j,g,j,g)
    T = [(j, g, k, h) for j in J for k in J for g in R for h in R]
    gens = [rot({1, 3})] + ([par_({1, 3})] if parity else [])
    oc = orbits(T, gens)
    Ta = [t for t in T if not (t[0] == t[2] and t[1] == t[3])]
    oa = orbits(Ta, gens + [lambda t: (t[2], t[3], t[0], t[1])])
    out['D11'] = (oa, oc, 4 * oa + 6 * oc)
    # C01(j1<j2 ; g1, g2), ordered pairs
    T = [(j1, g1, j2, g2) for j1 in J for j2 in J if j1 < j2 for g1 in R for g2 in R]
    o = orbits(T, gens); out['C01'] = (o, o, 16 * o)
    # C11(j1,g1 ; j2,g2 ; j2',g2'), j2,j2' > j1; cross: all ordered; auto: exchange
    T = [(j1, g1, j2, g2, k, h) for j1 in J for j2 in J for k in J if j2 > j1 and k > j1
         for g1 in R for g2 in R for h in R]
    gens = [rot({1, 3, 5})] + ([par_({1, 3, 5})] if parity else [])
    oc = orbits(T, gens)
    oa = orbits(T, gens + [lambda t: (t[0], t[1], t[4], t[5], t[2], t[3])])
    out['C11'] = (oa, oc, 4 * oa + 6 * oc)
    return out
for nj in [int(x) for x in sys.argv[1:]] or [5, 6]:
    for parity in (False, True):
        c = count(nj, parity); tot = sum(v[2] for v in c.values())
        print(f"n_j={nj} parity_avg={parity}: " + ", ".join(f"{k} auto/cross/total={v[0]}/{v[1]}/{v[2]}" for k, v in c.items()) + f" | TOTAL {tot}")

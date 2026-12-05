#!/usr/bin/env python3
"""Choose the calibration and coverage simulations from finished mock directories.

  calibration: the N simulations nearest to a fiducial cosmology (distance in Omega_m, S8, w0, wa, each scaled by its
               spread over the candidates; parameters that do not vary are ignored), all IA models, baryon draws
               and rotations of each -> measure_mocks.py --stats reference -> build_reference.py
  coverage:    M further simulations spanning the parameter space (the extremes of every parameter, then
               farthest-point sampling) -> production statistics with the new products -> coverage_report.py

Cosmology from each simulation's control.par (dOmega0, dSigma8, w0, wa; expressions evaluated with math only).
A simulation is a candidate only if every mock file of the requested models, baryon draws, rotations and samples
exists.

usage: select_sims.py OUT_PREFIX SIM_DIR [SIM_DIR ...] [--n-calib 16] [--n-coverage 40]
                      [--fiducial Omega_m=0.3 S8=0.8 w0=-1 wa=0]
  SIM_DIR may also be a text file with one simulation directory per line.
Writes OUT_PREFIX_calibration.txt, OUT_PREFIX_coverage.txt (one directory per line) and OUT_PREFIX.json.
"""
import argparse
import ast
import json
import math
import operator
import sys
from pathlib import Path

import numpy as np

SAMPLES = ('DESY6', 'BFD', 'SGC', 'NGC')
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_eval(expr):
    """Numbers, + - * / **, and math.<function>(...) only."""
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.operand))
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                and n.func.value.id == 'math' and not n.keywords):
            return getattr(math, n.func.attr)(*[ev(a) for a in n.args])
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == 'math':
            return getattr(math, n.attr)
        raise ValueError(f'unsupported expression {ast.dump(n)}')
    return float(ev(ast.parse(expr, mode='eval').body))


def control_par(sim):
    out = {}
    for line in (Path(sim)/'control.par').read_text().splitlines():
        line = line.split('#')[0].strip()
        if '=' not in line:
            continue
        k, v = (x.strip() for x in line.split('=', 1))
        if k in ('dOmega0', 'dSigma8', 'w0', 'wa', 'h', 'dSpectral'):
            out[k] = safe_eval(v)
    om, s8 = out['dOmega0'], out['dSigma8']
    return dict(Omega_m=om, sigma_8=s8, S8=s8*math.sqrt(om/0.3), w0=out.get('w0', -1.0), wa=out.get('wa', 0.0),
                h=out.get('h'), n_s=out.get('dSpectral'))


def complete(sim, models, baryons, rots):
    return all((Path(sim)/f'mock_{m}_b{b}_r{r}_{s}.npy').exists()
               for m in models for b in baryons for r in rots for s in SAMPLES)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out_prefix')
    ap.add_argument('sims', nargs='+')
    ap.add_argument('--n-calib', type=int, default=16)
    ap.add_argument('--n-coverage', type=int, default=40)
    ap.add_argument('--fiducial', nargs='+', default=['Omega_m=0.3', 'S8=0.8', 'w0=-1', 'wa=0'])
    ap.add_argument('--models', nargs='+', default=['halo', 'nla'])
    ap.add_argument('--baryons', nargs='+', type=int, default=[0, 1])
    ap.add_argument('--rots', nargs='+', type=int, default=[0, 1, 2, 3])
    args = ap.parse_args()

    dirs = []
    for s in args.sims:
        p = Path(s)
        dirs += [l.strip() for l in p.read_text().splitlines() if l.strip()] if p.is_file() else [str(p)]
    cand, skipped = [], []
    for d in dirs:
        if not (Path(d)/'control.par').exists() or not complete(d, args.models, args.baryons, args.rots):
            skipped.append(d)
            continue
        cand.append(dict(sim=str(Path(d).resolve()), **control_par(d)))
    if len(cand) < args.n_calib:
        sys.exit(f'{len(cand)} complete simulations (of {len(dirs)}), fewer than --n-calib {args.n_calib}')
    fid = {k: float(v) for k, v in (x.split('=') for x in args.fiducial)}
    keys = [k for k in fid if np.ptp([c[k] for c in cand]) > 0]
    X = np.array([[c[k] for k in keys] for c in cand])
    scale = X.std(axis=0)
    Z = (X - X.mean(axis=0))/scale
    dist = np.sqrt((((X - np.array([fid[k] for k in keys]))/scale)**2).sum(axis=1))
    calib = list(np.argsort(dist)[:args.n_calib])

    rest = [i for i in range(len(cand)) if i not in calib]
    cov = []
    for j in range(len(keys)):                       # extremes of every parameter
        for i in (min(rest, key=lambda i: Z[i, j]), max(rest, key=lambda i: Z[i, j])):
            if i not in cov and len(cov) < args.n_coverage:
                cov.append(i)
    chosen = calib + cov
    while len(cov) < min(args.n_coverage, len(rest)):   # farthest-point sampling
        left = [i for i in rest if i not in cov]
        dmin = [min(np.linalg.norm(Z[i] - Z[c]) for c in chosen) for i in left]
        i = left[int(np.argmax(dmin))]
        cov.append(i)
        chosen.append(i)

    pre = Path(args.out_prefix)
    pre.parent.mkdir(parents=True, exist_ok=True)
    Path(f'{pre}_calibration.txt').write_text(''.join(cand[i]['sim'] + '\n' for i in calib))
    Path(f'{pre}_coverage.txt').write_text(''.join(cand[i]['sim'] + '\n' for i in cov))
    rep = dict(fiducial=fid, distance_parameters=keys, n_candidates=len(cand), n_skipped_incomplete=len(skipped),
               calibration=[dict(cand[i], distance=float(dist[i])) for i in calib],
               coverage=[dict(cand[i], distance=float(dist[i])) for i in cov],
               candidate_ranges={k: [float(X[:, j].min()), float(X[:, j].max())] for j, k in enumerate(keys)})
    Path(f'{pre}.json').write_text(json.dumps(rep, indent=1) + '\n')
    print(f'{len(cand)} complete simulations ({len(skipped)} skipped); distance in {keys}')
    print(f'calibration ({len(calib)}): distance {dist[calib].min():.2f}-{dist[calib].max():.2f}; '
          + ', '.join(f'{k} {X[calib, j].min():.3f}-{X[calib, j].max():.3f}' for j, k in enumerate(keys)))
    print(f'coverage ({len(cov)}): ' + ', '.join(f'{k} {X[cov, j].min():.3f}-{X[cov, j].max():.3f}' for j, k in enumerate(keys)))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Validate a transferred CPU measurement archive (measure_mocks.py outputs) against the current definition.

Checks: manifest (simulation list, counts, bytes, exclusions) vs the files present; per simulation the 16 tasks
(IA model x baryon draw x rotation); per file the expected (set, statistic) entries with the current configuration
hash (release_check.expected), finite values, labels identical to the reference labels, meta (sim_id, model,
baryon, rotation) consistent with the path, params per set (rot = r, one cosmology per simulation), mean_shear
present; across the archive: duplicate value vectors and robust per-feature outliers (|x - median| / (1.4826 MAD)).
usage: validate_archive.py ARCHIVE_DIR [--out report.json] [--procs 64] [--zmax 50]
"""
import argparse, hashlib, json, sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure_mocks as mm      # noqa: E402
import release_check as rc      # noqa: E402

MODELS, BARYONS, ROTS = ('halo', 'nla'), (0, 1), (0, 1, 2, 3)
COSMO = ('Omega_m', 'Omega_b', 'h', 'n_s', 'sigma_8', 'As', 'w0', 'wa', 'm_nu')
G = {}


def init(items):
    G['items'] = items


def check_file(args):
    sim, m, b, r, path = args
    out = dict(sim=sim, task=f'{m}_b{b}_r{r}', problems=[], vec=None, digest={}, cosmo=None, code=None)
    try:
        with np.load(path, allow_pickle=False) as z:
            keys = set(z.files)
            meta = json.loads(str(z['meta/json']))
            out['code'] = meta.get('code', {}).get('git')
            exp = dict(sim_id=sim, model=m, baryon=b, rotation=r)
            for k, v in exp.items():
                if meta.get(k) != v:
                    out['problems'].append(f'meta {k}={meta.get(k)} != {v}')
            vecs, labels = [], {}
            for st, x, h in G['items']:
                k = f'{st}/{x}'
                if f'{k}/config_hash' not in keys:
                    out['problems'].append(f'{k} missing'); continue
                if str(z[f'{k}/config_hash']) != h:
                    out['problems'].append(f'{k} hash {z[f"{k}/config_hash"]} != {h}')
                v = np.asarray(z[f'{k}/values'], float)
                if not np.all(np.isfinite(v)):
                    out['problems'].append(f'{k} {int((~np.isfinite(v)).sum())} non-finite')
                lab = z[f'{k}/labels']
                labels[k] = hashlib.sha1('\n'.join(map(str, lab)).encode()).hexdigest()[:16]
                out['digest'][k] = hashlib.sha1(v.tobytes()).hexdigest()[:16]
                vecs.append(v.astype(np.float32))
            out['labels'] = labels
            cos = []
            for st in sorted({s for s, _, _ in G['items']}):
                if f'mean_shear/{st}:0' not in keys:
                    out['problems'].append(f'mean_shear {st} missing')
                if f'params/{st}/rot' in keys and int(z[f'params/{st}/rot']) != r:
                    out['problems'].append(f'params/{st}/rot {int(z[f"params/{st}/rot"])} != {r}')
                cos.append(tuple(float(z[f'params/{st}/{p}']) if f'params/{st}/{p}' in keys else np.nan for p in COSMO))
            if len(set(cos)) > 1:
                out['problems'].append('cosmology differs between sets')
            out['cosmo'] = cos[0]
            out['vec'] = np.concatenate(vecs) if vecs else None
    except Exception as e:                       # noqa: BLE001
        out['problems'].append(f'unreadable: {e!r}')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('archive')
    ap.add_argument('--out')
    ap.add_argument('--procs', type=int, default=32)
    ap.add_argument('--zmax', type=float, default=50.)
    a = ap.parse_args()
    A = Path(a.archive)
    man = json.loads((A / 'manifest.json').read_text())
    cfg = json.loads((A / 'config/measure.json').read_text())
    repo_cfg = json.loads((HERE / 'config/measure.json').read_text())
    part = dict(out=str(A), sets=man['samples'], stats=man['statistics'])
    items = rc.expected(repo_cfg, part, 'cpu')
    rep = dict(archive=str(A), manifest={k: v for k, v in man.items() if k != 'simulations'},
               config_identical_to_repo=cfg == repo_cfg, n_entries_per_file=len(items), problems={})
    sims = man['simulations']
    present = sorted(str(p.relative_to(A)) for p in A.glob('runs*/run*') if p.is_dir())
    rep['sims_manifest'], rep['sims_present'] = len(sims), len(present)
    rep['sims_duplicated_in_manifest'] = [s for s, c in Counter(sims).items() if c > 1]
    rep['sims_missing'] = sorted(set(sims) - set(present))
    rep['sims_unlisted'] = sorted(set(present) - set(sims))
    rep['excluded_present'] = [s for s in man.get('excluded', []) if s in present]
    files = sorted(A.glob('runs*/run*/stats_*.npz'))
    rep['files'] = len(files)
    rep['bytes'] = sum(f.stat().st_size for f in files)
    expected_names = {f'stats_{m}_b{b}_r{r}.npz' for m in MODELS for b in BARYONS for r in ROTS}
    per_sim = defaultdict(set)
    for f in files:
        per_sim[str(f.parent.relative_to(A))].add(f.name)
    rep['sims_incomplete'] = {s: sorted(expected_names - per_sim[s]) for s in sims if per_sim[s] != expected_names}
    rep['unexpected_files'] = [str(f.relative_to(A)) for f in files if f.name not in expected_names]
    tasks = [(s, m, b, r, A / s / f'stats_{m}_b{b}_r{r}.npz') for s in sims for m in MODELS for b in BARYONS
             for r in ROTS if (A / s / f'stats_{m}_b{b}_r{r}.npz').exists()]
    with Pool(a.procs, initializer=init, initargs=(items,)) as pool:
        res = pool.map(check_file, tasks, chunksize=8)
    for o in res:
        if o['problems']:
            rep['problems'][f"{o['sim']}/{o['task']}"] = o['problems']
    ref_labels = res[0]['labels']
    rep['label_mismatch'] = [f"{o['sim']}/{o['task']}" for o in res if o.get('labels') != ref_labels][:50]
    rep['code_versions'] = dict(Counter(o['code'] for o in res))
    cos_by_sim = defaultdict(set)
    for o in res:
        cos_by_sim[o['sim']].add(o['cosmo'])
    rep['sims_with_several_cosmologies'] = [s for s, c in cos_by_sim.items() if len(c) > 1]
    cos = np.array([next(iter(c)) for c in cos_by_sim.values()])
    rep['cosmology_ranges'] = {p: [float(np.nanmin(cos[:, i])), float(np.nanmax(cos[:, i]))] for i, p in enumerate(COSMO)}
    rep['distinct_cosmologies'] = len({tuple(c) for c in cos})
    dig = defaultdict(list)
    for o in res:
        for k, d in o['digest'].items():
            dig[(k, d)].append(f"{o['sim']}/{o['task']}")
    rep['duplicate_value_vectors'] = [dict(entry=k, files=v) for (k, _), v in dig.items() if len(v) > 1][:50]
    rep['n_duplicate_value_vectors'] = sum(1 for v in dig.values() if len(v) > 1)
    X = np.array([o['vec'] for o in res if o['vec'] is not None and len(o['vec']) == len(ref_vec(res))])
    med = np.median(X, 0)
    mad = 1.4826 * np.median(np.abs(X - med), 0)
    ok = mad > 0
    z = np.abs(X[:, ok] - med[ok]) / mad[ok]
    zmax = z.max(1)
    rep['features'] = int(X.shape[1]); rep['features_zero_mad'] = int((~ok).sum())
    rep['zmax_percentiles'] = {q: float(np.percentile(zmax, q)) for q in (50, 90, 99, 99.9, 100)}
    names = [f"{o['sim']}/{o['task']}" for o in res if o['vec'] is not None]
    order = np.argsort(zmax)[::-1]
    rep['outlier_files'] = [dict(file=names[i], zmax=float(zmax[i]), n_feat_z_gt_10=int((z[i] > 10).sum()))
                            for i in order[:30]]
    rep['n_files_zmax_gt'] = {str(t): int((zmax > t).sum()) for t in (10, 20, a.zmax, 100)}
    rep['verdict'] = 'PASS' if not (rep['problems'] or rep['sims_missing'] or rep['sims_unlisted'] or
                                    rep['sims_incomplete'] or rep['label_mismatch'] or rep['excluded_present'] or
                                    rep['sims_with_several_cosmologies'] or rep['n_duplicate_value_vectors']) else 'FAIL'
    txt = json.dumps(rep, indent=1, default=str)
    if a.out:
        Path(a.out).write_text(txt)
    print(json.dumps({k: rep[k] for k in ('verdict', 'sims_manifest', 'sims_present', 'files', 'bytes',
                                           'n_entries_per_file', 'config_identical_to_repo', 'code_versions',
                                           'distinct_cosmologies', 'n_duplicate_value_vectors', 'zmax_percentiles',
                                           'n_files_zmax_gt')}, indent=1, default=str))
    print('problems:', len(rep['problems']), list(rep['problems'].items())[:5])


def ref_vec(res):
    return next(o['vec'] for o in res if o['vec'] is not None)


if __name__ == '__main__':
    main()

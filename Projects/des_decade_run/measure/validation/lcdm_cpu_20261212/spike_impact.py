"""Impact of the bin-0 kurtosis spikes on every statistic family and scale (diagnostic only, nothing is modified).

For each simulation: reference = per-feature median over its UNFLAGGED tasks (spikes.json, file level).
Within-simulation scatter sigma_f = 1.4826 * median |x - ref| over all unflagged files of all simulations.
z = (x - ref) / sigma_f.  Reported for the flagged files (by family x scale x relation to the spiked field) against a
control (unflagged files of the same simulations).

Compactness: for N equal isolated features in a tophat of solid angle Om_b on a map of Om_map,
excess k4 / excess k2^2 ~ (Om_map / Om_b) / N  ->  N_eff = (Om_map / Om_b) * dk2^2 / dk4.
Scale slope of the excess: a point-like feature gives dk_n ~ theta^(2-2n) (k2 -2, k3 -4, k4 -6).
"""
import json
import re
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

A = Path('/global/cfs/cdirs/m5099/des_decade_run_outputs/measurements/lcdm/cpu/extracted')
V = Path('/pscratch/sd/m/mgatti/lcdm_cpu_validation')
SETS = ['DESY6', 'BFD', 'SGC', 'NGC']
STATS = ['moments', 'peaks', 'minkowski', 'pdf', 'cumulants']
TASKS = [f'{m}_b{b}_r{r}' for m in ('halo', 'nla') for b in (0, 1) for r in range(4)]
AREA = {'DESY6': 4825., 'SGC': 4135., 'NGC': 6392., 'BFD': 4825.}   # deg2 (README; BFD ~ DES footprint)
SCALES = [3, 6, 12, 24, 48, 96, 192]
man = json.load(open(A / 'manifest.json'))
sims = man['simulations']
spk = json.load(open(V / 'spikes.json'))
flagged_files = defaultdict(set)                 # (sim, task) -> {fields}
for f in spk['flags']:
    flagged_files[(f['sim'], f['task'])].add(f['field'])


def keys(z):
    out = []
    for s in SETS:
        for x in STATS:
            out.append((f'{s}/{x}/values', f'{s}/{x}/labels'))
            if x == 'peaks' and f'{s}/peaks/totals' in z.files:
                out.append((f'{s}/peaks/totals', f'{s}/peaks/totals_labels'))
    return out


z0 = np.load(A / sims[0] / f'stats_{TASKS[0]}.npz')
KEYS = keys(z0)
LABELS = np.concatenate([np.char.add(f'{k.split("/")[1]}#', z0[l].astype(str)) for k, l in KEYS])
print('features', len(LABELS), flush=True)


def load(sim):
    X = np.empty((16, len(LABELS)), np.float64)
    for i, t in enumerate(TASKS):
        z = np.load(A / sim / f'stats_{t}.npz')
        X[i] = np.concatenate([z[k].astype(np.float64).ravel() for k, _ in KEYS])
    return X


def parse(lab):
    fam, rest = lab.split('#', 1)
    p = rest.split('|')
    st = p[0]
    field = p[1]
    scale = int(p[2]) if len(p) > 2 and p[2].isdigit() else -1
    toks = re.split(r'[*+]', field)
    return fam, st, field, toks, scale


P = [parse(l) for l in LABELS]
FAMILY = np.array([f'{fam}:{st}' if fam in ('moments', 'cumulants') else fam for fam, st, *_ in P])
SCALE = np.array([p[4] for p in P])
SETOF = np.array([p[3][0].split(':')[0] for p in P])


def relation(field):
    """Per-feature relation to a spiked field 'SET:b': auto / cross+combined / same-set other / other set."""
    s = field.split(':')[0]
    r = np.empty(len(P), object)
    for i, (_, _, fld, toks, _) in enumerate(P):
        if fld == field:
            r[i] = 'auto'
        elif field in toks:
            r[i] = 'involves'
        elif toks[0].split(':')[0] == s:
            r[i] = 'same-set-other-bins'
        else:
            r[i] = 'other-sets'
    return r


if __name__ == '__main__':
    with Pool(64) as pool:
        XS = pool.map(load, sims, chunksize=2)
    XS = np.stack(XS)                                       # sims x 16 x F
    print('loaded', XS.shape, flush=True)
    fl = np.zeros(XS.shape[:2], bool)
    for (s, t) in flagged_files:
        fl[sims.index(s), TASKS.index(t)] = True
    ref = np.empty((len(sims), XS.shape[2]))
    for i in range(len(sims)):
        ref[i] = np.median(XS[i][~fl[i]], 0)
    D = XS - ref[:, None]
    sig = 1.4826 * np.median(np.abs(D[~fl]), 0)
    sig[sig == 0] = np.nan
    Z = D / sig

    # control: unflagged files of flagged sims
    fsims = sorted({sims.index(s) for s, _ in flagged_files})
    ctrl = np.concatenate([Z[i][~fl[i]] for i in fsims])
    report = dict(n_features=int(len(LABELS)), n_flagged_files=int(fl.sum()),
                  control_files=int(len(ctrl)))

    # 1. family x scale x relation, flagged (file, field) pairs
    rel_cache = {}
    agg = defaultdict(list)                                  # (rel, family, scale) -> list of |z| arrays
    agg_ctrl = defaultdict(list)
    for (s, t), fields in flagged_files.items():
        i, j = sims.index(s), TASKS.index(t)
        for fld in fields:
            if fld not in rel_cache:
                rel_cache[fld] = relation(fld)
            R = rel_cache[fld]
            for rel in ('auto', 'involves', 'same-set-other-bins', 'other-sets'):
                m = R == rel
                for fam in np.unique(FAMILY[m]):
                    for sc in SCALES:
                        mm = m & (FAMILY == fam) & (SCALE == sc)
                        if mm.any():
                            agg[(rel, fam, sc)].append(np.abs(Z[i, j][mm]))
                            if len(agg_ctrl[(rel, fam, sc)]) < 1:
                                agg_ctrl[(rel, fam, sc)].append(np.abs(ctrl[:, mm]).ravel())
    table = []
    for (rel, fam, sc), L in sorted(agg.items()):
        a = np.concatenate(L)
        c = agg_ctrl[(rel, fam, sc)][0]
        c = c[np.isfinite(c)]
        a = a[np.isfinite(a)]
        table.append(dict(relation=rel, family=fam, scale=sc, n=int(a.size),
                          median_absz=float(np.median(a)), frac_gt5=float(np.mean(a > 5)),
                          frac_gt5_control=float(np.mean(c > 5)), p99_absz=float(np.percentile(a, 99))))
    report['table'] = table

    # 2. per flagged (file, field): spike strength, implied N_eff, scale slopes, second-moment impact
    lab_index = {l: k for k, l in enumerate(LABELS)}
    cases = []
    for f in spk['flags']:
        s, t, fld = f['sim'], f['task'], f['field']
        i, j = sims.index(s), TASKS.index(t)
        st = fld.split(':')[0]
        row = dict(sim=s, task=t, field=fld, ratio_k4_3=f['ratio'])
        for k in ('k2', 'k3', 'k4'):
            ex, rr, sib_lo, sib_hi = [], [], [], []
            for sc in SCALES:
                q = lab_index[f'cumulants#{k}|{fld}|{sc}']
                sib = XS[i][~fl[i], q]
                ex.append(float(XS[i, j, q] - ref[i, q]))
                rr.append(float(XS[i, j, q] / ref[i, q]) if ref[i, q] != 0 else None)
                sib_lo.append(float(sib.min())); sib_hi.append(float(sib.max()))
            row[f'{k}_excess'] = ex; row[f'{k}_ratio'] = rr
            row[f'{k}_sib_range'] = [sib_lo, sib_hi]
        # second moments: auto and crosses involving the spiked bin
        m2 = {}
        for sc in SCALES:
            for l, q in lab_index.items():
                if l.startswith('moments#mom2|') and l.endswith(f'|{sc}') and fld in re.split(r'[*]', l.split('|')[1]):
                    m2[l.split('#')[1]] = dict(ratio=float(XS[i, j, q] / ref[i, q]), z=float(Z[i, j, q]))
        row['mom2'] = m2
        om_b = np.pi * (3 / 60.) ** 2
        dk2, dk4 = row['k2_excess'][0], row['k4_excess'][0]
        row['N_eff_3arcmin'] = float(AREA[st] / om_b * dk2 ** 2 / dk4) if dk4 > 0 else None
        for k, n in (('k2', 2), ('k3', 3), ('k4', 4)):
            e = np.array(row[f'{k}_excess'][:3])
            row[f'{k}_slope_3_12'] = float(np.polyfit(np.log(SCALES[:3]), np.log(np.abs(e)), 1)[0]) if np.all(e != 0) else None
        cases.append(row)
    report['cases'] = cases

    # 3. reference simulations: largest within-sim k4(3') ratio (sub-threshold spikes?)
    ref_sims = json.load(open('/pscratch/sd/m/mgatti/lfm_push_20261205/Projects/des_decade_run/measure/config/reference/v1/provenance.json'))['simulations']
    k4q = [lab_index[f'cumulants#k4|{s}:{b}|{sc}'] for s in SETS for b in range(4) for sc in (3, 6)]
    rr = []
    for s in ref_sims:
        i = sims.index(s)
        r = XS[i][:, k4q] / np.median(XS[i][:, k4q], 0)
        rr.append(float(r.max()))
    allr = np.array([(XS[i][:, k4q] / np.median(XS[i][:, k4q], 0)).max() for i in range(len(sims))])
    report['reference_sims_max_k4_ratio'] = dict(zip(ref_sims, rr))
    report['all_sims_max_k4_ratio_percentiles'] = {p: float(np.percentile(allr, p)) for p in (50, 90, 95, 99)}
    json.dump(report, open(V / 'spike_impact.json', 'w'), indent=1)
    np.save(V / 'spike_sigma_within.npy', sig)
    print('done', flush=True)

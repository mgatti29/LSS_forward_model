"""Production manifests: every simulation of the given suites, classified by its own (w0, wa) (w0_fld / wa_fld of
nbodykit_cosmology.txt, or the class_params of class_processed*.hdf5: the inputs read by
LSS_forward_model.cosmology.read_sims_params), checked for inputs and for products of the previous production that
the new stages refuse.

usage: python make_manifest.py [--suites W X ...] [--base /share/lustre/mgatti/mocks] [--out manifests] [--include-done]
  -> OUT/classification.csv (all simulations) and OUT/<class>/runs<SUITE>.txt (ready simulations, one path per
     line; class = lcdm | wcdm | w0wacdm), simulations with finished mocks (mocks_done.json) left out.
  --include-done (a regeneration in another output root, campaign_lpor_v2.conf): also the simulations whose mocks
     are done or under way in this production (baryons_done.json: its delta_b is current, not legacy).
A simulation is ready when its directory has control.par, z_values.txt, output.txt and a cosmology file
(nbodykit_cosmology.txt or class_processed*.hdf5), both tarballs exist, and no legacy product is present
(delta_b_1024_{b}.npy / sys_baryo_{b}.npy / halo_catalog.parquet / maps_Gower_* of the pre-fix production).
"""
import argparse, csv, glob, os, re
from pathlib import Path

LEGACY = ('delta_b_1024_0.npy', 'delta_b_1024_1.npy', 'sys_baryo_0.npy', 'sys_baryo_1.npy', 'halo_catalog.parquet')
NEEDED = ('control.par', 'z_values.txt', 'output.txt')


def dark_energy(d):
    """(w0, wa) of a simulation directory."""
    nb = d/'nbodykit_cosmology.txt'
    if nb.exists():
        val = {k: float(v) for k, v in re.findall(r'^\s*(w0_fld|wa_fld)\s*=\s*([-+0-9.eE]+)', nb.read_text(), re.M)}
        return val.get('w0_fld', -1.0), val.get('wa_fld', 0.0)
    import h5py
    with h5py.File(glob.glob(f'{d}/class_processed*.hdf5')[0], 'r') as h:
        a = h['class_params'].attrs
        return float(a.get('w0_fld', -1.0)), float(a.get('wa_fld', 0.0))


def classify(w0, wa, tol=1e-6):
    return 'w0wacdm' if abs(wa) > tol else 'lcdm' if abs(w0 + 1) < tol else 'wcdm'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suites', nargs='+', default=['T', 'U', 'V', 'W', 'X', '3A', '3B'])
    ap.add_argument('--base', default='/share/lustre/mgatti/mocks')
    ap.add_argument('--tar-root', default='/share/gowerst/ucapwhi/GowerStreetExtendedSims')
    ap.add_argument('--out', type=Path, default=Path('manifests'))
    ap.add_argument('--include-done', action='store_true',
                    help='also list simulations with mocks done or baryonified by this production (regeneration)')
    args = ap.parse_args()
    rows, ready = [], {}
    for suite in args.suites:
        tars = {Path(t).name[:-len('.fof.tar.gz')] for t in glob.glob(f'{args.tar_root}/runs{suite}/run*.fof.tar.gz')}
        dirs = {Path(d).name for d in glob.glob(f'{args.base}/runs{suite}/run[0-9]*') if os.path.isdir(d)}
        for run in sorted(tars | dirs):
            d = Path(f'{args.base}/runs{suite}/{run}')
            row = dict(suite=f'runs{suite}', run=run, w0='', wa='', cls='', status='')
            has_tar = run in tars and os.path.exists(f'{args.tar_root}/runs{suite}/{run}.tar.gz')
            missing = [f for f in NEEDED if not (d/f).exists()]
            if not (d/'nbodykit_cosmology.txt').exists() and not glob.glob(f'{d}/class_processed*.hdf5'):
                missing.append('cosmology')
            if not has_tar:
                row['status'] = 'no tarball'
            elif missing:
                row['status'] = 'missing ' + ' '.join(missing)
            else:
                w0, wa = dark_energy(d)
                row.update(w0=f'{w0:.6f}', wa=f'{wa:.6f}', cls=classify(w0, wa))
                legacy = [f for f in LEGACY if (d/f).exists()] + (['maps_Gower_*'] if glob.glob(f'{d}/maps_Gower_*') else [])
                if (d/'mocks_done.json').exists():
                    row['status'] = 'done'
                    if args.include_done:
                        ready.setdefault((row['cls'], suite), []).append(str(d))
                elif args.include_done and (d/'baryons_done.json').exists():
                    row['status'] = 'in production'
                    ready.setdefault((row['cls'], suite), []).append(str(d))
                elif legacy:
                    row['status'] = 'legacy products: ' + ' '.join(legacy)
                else:
                    row['status'] = 'ready'
                    ready.setdefault((row['cls'], suite), []).append(str(d))
            rows.append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out/'classification.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for (cls, suite), sims in sorted(ready.items()):
        (args.out/cls).mkdir(exist_ok=True)
        (args.out/cls/f'runs{suite}.txt').write_text('\n'.join(sims) + '\n')
    counts = {}
    for r in rows:
        key = (r['suite'], r['cls'] or '-', r['status'].split(':')[0])
        counts[key] = counts.get(key, 0) + 1
    for k, n in sorted(counts.items()):
        print(*k, n, sep='\t')


if __name__ == '__main__':
    main()

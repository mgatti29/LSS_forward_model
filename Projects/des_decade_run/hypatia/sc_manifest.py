#!/usr/bin/env python3
"""Versioned manifest of everything the lpor_v2 LCDM regeneration needs on Hypatia, and its verifier.

build (NERSC):  python3 sc_manifest.py build  [--out manifest_lpor_v2.json]
verify (any):   python3 sc_manifest.py verify [--manifest manifest_lpor_v2.json] [--products DIR] [--quick]

The manifest (hypatia/manifest_lpor_v2.json, committed) records, with size and sha256:
  sc_products   the six frozen SC products (four sc_removal_<S>.npz, two decade_fd03_mask_<S>.npz), which live
                outside git and must be copied byte-identically to $DES_DECADE_SC_PRODUCTS;
  config        the configuration files in git that define the prescription, priors, footprint, samples and
                campaign (make_mocks.py reads them; the checksums detect a stale or edited checkout);
  measurement   the measurement configuration and its frozen products in git (PDF normalisation and extrema edges
                reference/v1, mean-shear weights v1) and the i3PCF pair-file checksum list (pair files: see
                measure/config/I3PCF_PAIRS.md, they are transferred separately and checked with
                slurm/verify_i3pcf_pairs.sh) and the DECADE C0.3 pair-file list (i3pcf_pairs_fd03_v1);
  code          the git commit of the checkout the manifest was built from.
verify recomputes every checksum and fails (exit 1) on any mismatch or missing file; --quick checks sizes only.
The SC products and the configured sha256 must also agree with config/sc_priors.json, config/decade_fd_mask.json and
config/large_inputs.json (checked in both modes)."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent                      # Projects/des_decade_run
REPO = RUN.parents[1]
VERSION = 'lpor_v2'
CONFIG = ['config/sc_priors.json', 'config/sc_priors_historical.json', 'config/decade_fd_mask.json',
          'config/large_inputs.json', 'config/samples.json', 'config/ia_priors.json', 'make_mocks.py',
          'footprint_cut.py', 'hypatia/campaign_lpor_v2.conf', 'hypatia/env.sh', 'hypatia/node_settings.sh']
MEASURE = ['measure/config/measure.json', 'measure/config/i3pcf_pairs.sha256', 'measure/config/i3pcf_pairs.size',
           'measure/config/i3pcf_pairs_fd03_v1.sha256', 'measure/config/i3pcf_pairs_fd03_v1.size',
           *[f'measure/config/reference/v1/{s}_{k}.npz' for s in ('DESY6', 'BFD', 'NGC', 'SGC')
             for k in ('pdf_norm', 'extrema_edges')],
           'measure/config/reference/v1/provenance.json',
           *[f'measure/config/weights/v1/pixel_weights_{s}.npz' for s in ('DESY6', 'NGC', 'SGC')],
           'measure/config/weights/v1/provenance.json']


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def entry(path):
    return {'size': os.path.getsize(path), 'sha256': sha256(path)}


def configured_products():
    """{file: sha256} of the SC products as the configuration files pin them (must all agree)."""
    li = json.loads((RUN/'config/large_inputs.json').read_text())['sc_products']
    pins = {f: v['sha256'] for f, v in li['files'].items()}
    other = {}                         # the same pins as make_mocks.py reads them
    for v in json.loads((RUN/'config/sc_priors.json').read_text())['sc_removal'].values():
        other[v['file']] = v['sha256']
    fd = json.loads((RUN/'config/decade_fd_mask.json').read_text())
    for s, f in fd['masks'].items():
        other[f] = fd['sha256'][s]
    bad = [f'{f}: large_inputs {pins.get(f, "missing")[:12]} vs sc_priors/decade_fd_mask {h[:12]}'
           for f, h in other.items() if pins.get(f) != h]
    bad += [f'{f}: in large_inputs.json only' for f in pins if f not in other]
    return li, pins, bad


def build(args):
    li, pins, bad = configured_products()
    if bad:
        sys.exit('configuration files disagree on the SC product checksums:\n  ' + '\n  '.join(bad))
    src = Path(li['source_dir'])
    prod = {}
    for f in sorted(pins):
        e = entry(src/f)
        if e['sha256'] != pins[f]:
            sys.exit(f'{src/f}: sha256 {e["sha256"]} differs from the configured {pins[f]}')
        prod[f] = e
    commit = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', '--', str(RUN)], capture_output=True,
                           text=True).stdout.strip()
    man = {'_doc': __doc__.split('\n\n')[0], 'version': VERSION, 'built': time.strftime('%Y-%m-%d %H:%M:%S %Z'),
           'code': {'repository': 'git@github.com:mgatti29/LSS_forward_model.git', 'branch': 'sc-lpor-batched',
                    'commit_at_build': commit, 'worktree_clean': not dirty},
           'sc_products': {'env': li['env'], 'source_dir': li['source_dir'], 'hypatia_dir': li['hypatia_dir'],
                           'files': prod},
           'config': {p: entry(RUN/p) for p in CONFIG},
           'measurement': {p: entry(RUN/p) for p in MEASURE},
           'i3pcf_pairs': {'checksums': 'measure/config/i3pcf_pairs.sha256',
                           'master_copy_nersc': '/global/cfs/cdirs/des/mgatti/i3pcf_pairs/pixpoint_8.1.0_planB',
                           'env': 'I3PCF_PAIRS_DIR', 'production_files': 'DESY6_r*.h5, BFD_r*.h5',
                           'verify': 'measure/slurm/verify_i3pcf_pairs.sh --full <dir>'},
           'i3pcf_pairs_fd03_v1': {'checksums': 'measure/config/i3pcf_pairs_fd03_v1.sha256',
                                   'master_copy_nersc':
                                       '/global/cfs/cdirs/des/mgatti/i3pcf_pairs/pixpoint_8.1.0_planB_fd03_v1',
                                   'env': 'I3PCF_PAIRS_FD03_DIR', 'production_files': 'NGC_fd03_v1_r*.h5, SGC_fd03_v1_r*.h5',
                                   'verify': 'measure/slurm/verify_i3pcf_pairs.sh --full --list i3pcf_pairs_fd03_v1 <dir>'},
           'i3pcf_pairs_check_configured': 'measure/slurm/verify_i3pcf_pairs.sh [--full] (the files measure.json opens)'}
    out = HERE/args.out
    out.write_text(json.dumps(man, indent=1) + '\n')
    print(f'wrote {out}: {len(prod)} SC products, {len(CONFIG)} config, {len(MEASURE)} measurement files; '
          f'commit {commit[:10]}{"" if not dirty else " (worktree had uncommitted changes)"}')


def verify(args):
    man = json.loads((HERE/args.manifest).read_text())
    _, pins, bad = configured_products()
    pdir = Path(args.products or os.environ.get(man['sc_products']['env']) or man['sc_products']['source_dir'])
    for f, e in man['sc_products']['files'].items():
        if pins.get(f) != e['sha256']:
            bad.append(f'{f}: manifest and config/large_inputs.json disagree')
    checks = [(pdir/f, e, f'sc_products/{f}') for f, e in man['sc_products']['files'].items()]
    checks += [(RUN/p, e, p) for sect in ('config', 'measurement') for p, e in man[sect].items()]
    for path, e, name in checks:
        if not path.is_file():
            bad.append(f'{name}: missing ({path})')
            continue
        if path.stat().st_size != e['size']:
            bad.append(f'{name}: size {path.stat().st_size} != {e["size"]}')
            continue
        if not args.quick and sha256(path) != e['sha256']:
            bad.append(f'{name}: sha256 mismatch')
    print(f'{man["version"]}: {len(checks)} files checked ({"sizes" if args.quick else "sha256"}), SC products in {pdir}')
    if bad:
        print('FAIL\n  ' + '\n  '.join(bad))
        sys.exit(1)
    print('OK')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--out', default=f'manifest_{VERSION}.json')
    v = sub.add_parser('verify')
    v.add_argument('--manifest', default=f'manifest_{VERSION}.json')
    v.add_argument('--products')
    v.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    build(a) if a.cmd == 'build' else verify(a)

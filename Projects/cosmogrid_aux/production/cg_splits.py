#!/usr/bin/env python3
"""Grouped train/val/test split of the CosmoGrid auxiliary ensemble: the group is the CosmoGrid cosmology (one N-body
realisation per cosmology), so the 4 rotations and 4 samples of a simulation always fall in the same split.
Deterministic (sha256 of the cosmology id), independent of manifest order and tier, so tier-500 splits are subsets of
the tier-2500 splits.  Writes splits_cg_aux_v1.json {train, val, test: [cosmo ids]}.  The 'test' list is written once
and must never be used for tuning, validation or audits.

usage: python cg_splits.py MANIFEST [--out splits_cg_aux_v1.json]
"""
import argparse
import hashlib
import json
from pathlib import Path


def bucket(cosmo):
    return int(hashlib.sha256(f'cg_aux_v1|{cosmo}'.encode()).hexdigest()[:8], 16)/16**8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('manifest', type=Path)
    ap.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'splits_cg_aux_v1.json')
    args = ap.parse_args()
    cosmos = sorted({Path(l.strip()).parent.name for l in args.manifest.read_text().splitlines() if l.strip()})
    out = {'train': [], 'val': [], 'test': []}
    for c in cosmos:
        u = bucket(c)
        out['train' if u < 0.8 else 'val' if u < 0.9 else 'test'].append(c)
    out['_doc'] = 'grouped by CosmoGrid cosmology / N-body realisation; never split by rotation or sample'
    if args.out.exists():
        raise SystemExit(f'{args.out} exists: splits are written once')
    args.out.write_text(json.dumps(out, indent=0) + '\n')
    print({k: len(v) for k, v in out.items() if k != '_doc'})


if __name__ == '__main__':
    main()

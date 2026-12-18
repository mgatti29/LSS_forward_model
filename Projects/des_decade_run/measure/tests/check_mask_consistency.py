#!/usr/bin/env python3
"""CPU and GPU measurement masks of the observed data and of mocks are identical (2026-12-18, DECADE C0.3 default).

For the observed-data directory (make_data_maps.py) and every mock of SIM_DIR (make_mocks.py), per sample and bin:
  cpu   data-frame mask of measure_mocks.Fields.shear_input (moments, peaks, MFs, PDF, cumulants);
  gpu   data-frame mask of measure_gpu.mass_map_alms (dST: intersection over the bins of the set);
  i3pcf pixels with weight > 0 of i3pcf.footprint_shear(measure_mocks.i3pcf_inputs) on the fixed pair footprint
        (weights from the configured catalogue; removed DECADE pixels must have weight 0);
sha256 of the packed masks: cpu == gpu always; i3pcf == cpu (DESY6/NGC/SGC; BFD: its N >= 3 union footprint);
mock rotation 0 == data (DESY6, NGC, SGC: simulation frame = data frame at rotation 0; BFD maps are in the catalogue
frame at every rotation, so all its rotations must equal the data); no DECADE pixel with fracdet < 0.3 (footprint_cut
masks) in any data or mock mask (rotated mocks pulled back to the data frame).
usage: check_mask_consistency.py DATA_DIR SIM_DIR [--models halo nla] [--rots 0 2] [--no-i3pcf] [--json OUT]"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))
import measure_mocks as mm      # noqa: E402
import measure_gpu as mg        # noqa: E402
import measure_data as md       # noqa: E402
import footprint_cut            # noqa: E402

SAMPLES = ('DESY6', 'BFD', 'NGC', 'SGC')


def h(mask):
    return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()[:16]


def masks_of(mock, cfg, sample, i3):
    names = cfg['sets'][sample]['fields']
    F = mm.Fields(mock, cfg, '.', {})
    cpu = [F.shear_input(n)[2] for n in names]
    npix = cpu[0].size
    gpu = [np.unpackbits(x, count=npix).astype(bool) for x in mg.mass_map_alms(mock, cfg, names, {})[1]]
    i3m = None
    if i3:
        from LSS_forward_model import i3pcf
        obs, bins, src, mirror = mm.i3pcf_inputs(mock, cfg, names)
        fp, W, _ = i3[sample]
        _, w = i3pcf.footprint_shear(bins, fp, W, src=src, mirror=mirror)
        i3m = []
        for b in range(len(names)):
            m = np.zeros(npix, bool)
            m[fp[w[b] > 0]] = True
            i3m.append(m)
    return cpu, gpu, i3m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data_dir')
    ap.add_argument('sim_dir')
    ap.add_argument('--config', default=str(HERE.parent/'config/measure.json'))
    ap.add_argument('--models', nargs='+', default=['halo', 'nla'])
    ap.add_argument('--rots', nargs='+', type=int, default=[0, 2])
    ap.add_argument('--samples', nargs='+', default=list(SAMPLES))
    ap.add_argument('--no-i3pcf', action='store_true')
    ap.add_argument('--json')
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    dcfg = md.data_config(cfg)
    keep = {s: footprint_cut.load_mask(p)[0] for s, p in footprint_cut.mask_paths().items()}
    i3 = None if a.no_i3pcf else {s: mm.i3pcf_footprint(cfg, s, 4) for s in a.samples}
    res, ok = {}, True
    data = {}
    for s in a.samples:
        cpu, gpu, i3m = masks_of(mm.Mock(a.data_dir, md.MODEL, md.BARYON, md.ROT, dcfg), dcfg, s, i3)
        data[s] = cpu
        r = {}
        for b in range(4):
            r[b] = dict(npix=int(cpu[b].sum()), cpu=h(cpu[b]), gpu=h(gpu[b]), cpu_eq_gpu=h(cpu[b]) == h(gpu[b]))
            if i3m is not None:
                r[b]['i3pcf'] = h(i3m[b])
                r[b]['i3pcf_eq_cpu'] = bool(np.array_equal(i3m[b], cpu[b]))
                ok &= r[b]['i3pcf_eq_cpu']
            if s in keep:
                r[b]['removed_pixels_in_mask'] = int(np.sum(cpu[b] & ~keep[s]))
                ok &= r[b]['removed_pixels_in_mask'] == 0
            ok &= r[b]['cpu_eq_gpu']
        res[f'data/{s}'] = r
        print('data', s, json.dumps(r), flush=True)
    for model in a.models:
        for rot in a.rots:
            mock = mm.Mock(a.sim_dir, model, 0, rot, cfg)
            for s in a.samples:
                if not mock.path(s).exists():
                    continue
                cpu, gpu, i3m = masks_of(mock, cfg, s, i3)
                r = {}
                for b in range(4):
                    r[b] = dict(npix=int(cpu[b].sum()), cpu=h(cpu[b]), cpu_eq_gpu=h(cpu[b]) == h(gpu[b]))
                    ok &= r[b]['cpu_eq_gpu']
                    if rot == 0 or s == 'BFD':
                        r[b]['eq_data'] = bool(np.array_equal(cpu[b], data[s][b]))
                        ok &= r[b]['eq_data']
                    if i3m is not None:
                        r[b]['i3pcf_eq_cpu'] = bool(np.array_equal(i3m[b], cpu[b] & np.isin(np.arange(cpu[b].size),
                                                                                             i3[s][0])))
                        ok &= r[b]['i3pcf_eq_cpu']
                    if s in keep:
                        r[b]['removed_pixels_in_mask'] = int(np.sum(cpu[b] & ~keep[s]))
                        ok &= r[b]['removed_pixels_in_mask'] == 0
                res[f'{model}_b0_r{rot}/{s}'] = r
                print(model, rot, s, json.dumps(r), flush=True)
    res['passed'] = bool(ok)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1) + '\n')
    print('PASSED' if ok else 'FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()

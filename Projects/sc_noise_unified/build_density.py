"""NSIDE-1024 density shells of a Gower St simulation (same operations as maps.make_density_maps), written outside
the simulation folder; shells with z_near > ZMAX (no sources) are left zero.  Parallel over shells.
usage: build_density.py SIM_PATH OUT.npy"""
import sys
from multiprocessing import Pool

import healpy as hp
import numpy as np
import pandas as pd

sys.path.insert(0, '/pscratch/sd/m/mgatti/lfm_push_20261205')
from LSS_forward_model.cosmology import recover_shell_info

NSIDE = 1024
ZMAX = 3.1
path, out = sys.argv[1], sys.argv[2]
info = recover_shell_info(path + '/z_values.txt', max_z=49)
steps = list(info['Step'][::-1])
znear = list(np.asarray(info['z_near'])[::-1]) if 'z_near' in info else [0.] * len(steps)


def one(k):
    if znear[k] > ZMAX:
        return np.zeros(hp.nside2npix(NSIDE))
    counts = np.array(pd.read_parquet(f'{path}/particles_{int(steps[k])}_4096.parquet')).flatten().astype(float)
    if counts.sum() == 0:
        return hp.ud_grade(counts, nside_out=NSIDE)
    d = counts / counts.mean() - 1
    alm = hp.map2alm(d, lmax=NSIDE * 2)
    p = hp.sphtfunc.pixwin(hp.npix2nside(counts.size))
    return hp.alm2map(hp.almxfl(alm, 1 / p[:NSIDE * 2]), nside=NSIDE, pixwin=True)


if __name__ == '__main__':
    print(len(steps), 'shells; keys', list(info.keys()), flush=True)
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 16) as pool:
        delta = pool.map(one, range(len(steps)))
    np.save(out, np.array(delta, dtype=np.float32))
    print('done', out, flush=True)

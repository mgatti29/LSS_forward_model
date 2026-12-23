#!/usr/bin/env python3
"""Which finished Hypatia simulations need the 2026-12-23 baseline (restrict + per-convention nu lensing source), and
the manifests of their regeneration (campaign_nu_v1.conf, NU_REGEN_HYPATIA.md).

usage: python3 nu_regen_manifest.py [--base /share/lustre/mgatti/mocks] [--roots ROOT ...] [--out manifests_nu_v1]

Scans every simulation directory BASE/runs<SUITE>/run* (suites T U V W X 3A 3B) and, for each, the mock outputs in
the simulation directory itself and in every ROOT/runs<SUITE>/<run> (default: /share/lustre/mgatti/mocks_sc/lpor_v2).
For each output with mocks_done.json it records:
  convention      CLASS / TF (control.par; nu_reconstruction.simulation_convention)
  nu_auto         the mode 'auto' gives (cb_recnu, or cb with the reason when the reconstruction inputs are missing)
  mocks           number of mock_*.npy, models, partition/nu config (mocks_config.json; absent = legacy nnls+omega_m)
  sc              SC prescription of the output (sc_prescription.json; absent = historical)
  delta_b         delta_b_1024_{0,1}.npy present in the simulation directory (reused, never rebaryonified)
  kappa_cmb       kappa_cmb_2048_meta.json present / nu_lensing recorded
Writes OUT/classification_nu.csv (every finished output), OUT/summary_nu.json (counts per suite x convention x
config) and OUT/<class>/runs<SUITE>.txt: the CLASS-mode simulations whose finished mocks are legacy (nnls/omega_m),
i.e. the regeneration list (class = wcdm | w0wacdm | lcdm by (w0, wa), as make_manifest.py).  TF simulations are
never listed (their mocks are retained, user decision 2026-12-23).  Read-only apart from OUT.
"""
import argparse
import csv
import glob
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from LSS_forward_model.nu_reconstruction import resolve_nu_lensing   # noqa: E402
from make_manifest import classify, dark_energy                      # noqa: E402

SUITES = ('T', 'U', 'V', 'W', 'X', '3A', '3B')


def config_of(out):
    f = out/'mocks_config.json'
    if f.exists():
        c = json.loads(f.read_text())
        return c.get('partition_method'), c.get('nu_lensing')
    return 'nnls', 'omega_m'                     # legacy (des_decade_v0.4 and earlier)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', default='/share/lustre/mgatti/mocks')
    ap.add_argument('--roots', nargs='*', default=['/share/lustre/mgatti/mocks_sc/lpor_v2'])
    ap.add_argument('--suites', nargs='+', default=list(SUITES))
    ap.add_argument('--out', default='manifests_nu_v1')
    a = ap.parse_args()
    out = HERE/a.out
    out.mkdir(parents=True, exist_ok=True)
    rows, lists = [], {}
    for suite in a.suites:
        for sim in sorted(Path(a.base, f'runs{suite}').glob('run*')):
            if not (sim/'control.par').exists():
                continue
            try:
                mode, info = resolve_nu_lensing(sim, 'auto')
            except Exception as e:                        # unknown convention: reported, never listed
                mode, info = 'error', dict(convention='unknown', reason=str(e), fallback=False)
            try:
                w0, wa = dark_energy(sim)
                cls = classify(w0, wa)
            except Exception:
                cls = 'unknown'
            for o in [sim] + [Path(r, f'runs{suite}', sim.name) for r in a.roots]:
                if not (o/'mocks_done.json').exists():
                    continue
                done = json.loads((o/'mocks_done.json').read_text())
                part, nu = config_of(o)
                scp = o/'sc_prescription.json'
                km = o/'kappa_cmb_2048_meta.json'
                kmeta = json.loads(km.read_text()) if km.exists() else {}
                row = dict(suite=f'runs{suite}', run=sim.name, sim=str(sim), output=str(o), cosmo_class=cls,
                           convention=info['convention'], nu_auto=mode, nu_auto_fallback=info.get('fallback'),
                           nu_auto_reason=info['reason'], partition_method=part, nu_lensing=nu,
                           n_mocks=len(glob.glob(str(o/'mock_*.npy'))), models=' '.join(done.get('models', [])),
                           baryons=' '.join(map(str, done.get('baryons', []))), git=done.get('git'),
                           sc_prescription=json.loads(scp.read_text()).get('prescription') if scp.exists()
                           else 'historical',
                           delta_b_in_sim=' '.join(str(b) for b in (0, 1) if (sim/f'delta_b_1024_{b}.npy').exists()),
                           kappa_cmb=km.exists(), kappa_cmb_nu=(kmeta.get('nu_lensing') or {}).get('mode', 'omega_m'))
                rows.append(row)
                if row['convention'] == 'CLASS' and (part, nu) == ('nnls', 'omega_m'):
                    lists.setdefault((cls, f'runs{suite}'), set()).add(str(sim))
    if not rows:
        sys.exit(f'no finished outputs under {a.base} / {a.roots}')
    with open(out/'classification_nu.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for r in rows:
        k = f"{r['suite']} {r['convention']} {r['partition_method']}+{r['nu_lensing']} sc={r['sc_prescription']}"
        summary[k] = summary.get(k, 0) + 1
    for (cls, suite), sims in sorted(lists.items()):
        (out/cls).mkdir(exist_ok=True)
        (out/cls/f'{suite}.txt').write_text(''.join(s + '\n' for s in sorted(sims)))
    regen = sorted(s for v in lists.values() for s in v)
    fallback = [r['sim'] for r in rows if r['sim'] in regen and r['nu_auto'] != 'cb_recnu']
    nodelta = [r['sim'] for r in rows if r['sim'] in regen and not r['delta_b_in_sim']]
    res = dict(finished_outputs=len(rows), counts=summary, regenerate=len(regen),
               regenerate_per_list={f'{c}/{s}': len(v) for (c, s), v in sorted(lists.items())},
               regenerate_without_reconstruction_inputs=sorted(set(fallback)),
               regenerate_without_delta_b_in_sim=sorted(set(nodelta)))
    (out/'summary_nu.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

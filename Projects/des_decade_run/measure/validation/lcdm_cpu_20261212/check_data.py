import numpy as np, json, sys
sys.path.insert(0,'/pscratch/sd/m/mgatti/lfm_push_20261205/Projects/des_decade_run/measure')
D='/global/cfs/cdirs/m5099/des_decade_run_outputs/measurements/lcdm/cpu/data/data_maps/DES_DECADE_v1/stats_data_b0_r0.npz'
A='/global/cfs/cdirs/m5099/des_decade_run_outputs/measurements/lcdm/cpu/extracted'
d=np.load(D); m=np.load(A+'/runsW/run050/stats_halo_b0_r0.npz')
sig=np.load('/pscratch/sd/m/mgatti/lcdm_cpu_validation/spike_sigma_within.npy')
out={'file':D,'checks':{}}
ok=True
for s in ['DESY6','BFD','SGC','NGC']:
  for x in ['moments','peaks','minkowski','pdf','cumulants']:
    k=f'{s}/{x}'
    r=dict(mock_hash_match=str(d[k+'/mock_config_hash'])==str(m[k+'/config_hash']),
           labels_match=bool(np.array_equal(d[k+'/labels'],m[k+'/labels'])),
           finite=bool(np.isfinite(d[k+'/values']).all()), n=int(d[k+'/values'].size))
    if x=='peaks': r['totals_labels_match']=bool(np.array_equal(d[k+'/totals_labels'],m[k+'/totals_labels'])) if k+'/totals_labels' in d.files else 'absent'
    ok&=r['mock_hash_match'] and r['labels_match'] and r['finite']
    out['checks'][k]=r
out['all_ok']=bool(ok)
out['code']=json.loads(str(d['meta/json'])).get('code_version') if 'meta/json' in d.files else None
print(json.dumps({k:v for k,v in out.items() if k!='checks'},indent=0)[:600])
print('failing:',[k for k,v in out['checks'].items() if not (v['mock_hash_match'] and v['labels_match'] and v['finite'])])
print([k for k in d.files if not k.endswith(('values','labels','hash'))][:12])
json.dump(out,open('/global/cfs/cdirs/m5099/des_decade_run_outputs/measurements/lcdm/cpu/data/validation.json','w'),indent=1,default=str)

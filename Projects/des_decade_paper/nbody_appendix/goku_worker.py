"""Isolated GokuNEmu evaluation (its environment may carry a numpy incompatible with the main one).
Usage: <goku python> -I goku_worker.py in.json out.npz     (out-of-box or extrapolation warnings are errors)
       <goku python> -I goku_worker.py --limits W           (prints the package's parameter box as JSON)"""
import json, sys, warnings
from importlib import resources
import numpy as np
if sys.argv[1] == '--limits':
    f = resources.files('gokunemu')/f'input_limits-{sys.argv[2]}.txt'
    print(json.dumps(np.loadtxt(str(f)).tolist()))
    sys.exit(0)
from gokunemu import MatterPowerEmulator
a = json.load(open(sys.argv[1]))
emu = MatterPowerEmulator(variant=a['variant'])
with warnings.catch_warnings():
    warnings.simplefilter('error')
    k, P = emu.get_matter_power(**a['params'], redshifts=np.asarray(a['z'], float))
np.savez(sys.argv[2], k=np.asarray(k, float).ravel(), P=np.asarray(P, float).reshape(len(a['z']), -1))

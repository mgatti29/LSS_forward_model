#!/usr/bin/env python3
"""Completed simulations per day (mocks_done.json mtimes) and per stage over the last 24 h, for the manifests of the
given classes.  usage: throughput.py [CLASS ...]   (default: lcdm)"""
import collections, glob, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
classes = sys.argv[1:] or ['lcdm']
sims = [l.strip() for cls in classes for f in sorted(glob.glob(os.path.join(HERE, 'manifests', cls, 'runs*.txt')))
        for l in open(f) if l.strip()]
now, per_day, last24 = time.time(), collections.Counter(), collections.Counter()
for s in sims:
    for st in ('prep', 'baryons', 'mocks'):
        try:
            t = os.path.getmtime(os.path.join(s, st + '_done.json'))
        except OSError:
            continue
        last24[st] += now - t < 86400
        if st == 'mocks':
            per_day[time.strftime('%Y-%m-%d', time.localtime(t))] += 1
print('%s: %d simulations; completed (mocks done) per day:' % (' '.join(classes), len(sims)))
for d in sorted(per_day):
    print('  %s  %4d' % (d, per_day[d]))
print('total complete %d of %d; last 24 h: prep %d, baryons %d, mocks %d'
      % (sum(per_day.values()), len(sims), last24['prep'], last24['baryons'], last24['mocks']))

#!/usr/bin/env python3
"""Campaign controller: one pass over every chunk of every class (campaign.conf), submitting what may run now.

  * a chunk is a manifest of CHUNK simulations (manifests/<class>/chunks/<suite>_NNN.txt), run as single-node jobs
    <class>_<p|b|m>_<suite>_NNN chained with afterany (run_node.sh; finished stages and mocks are skipped);
  * a chunk with a queued or running job is never touched (no duplicates);
  * a chunk that ended with unfinished simulations is resubmitted from its first unfinished stage, at most RETRIES
    times, then listed under ATTENTION;
  * new chunks are released in class order (an earlier class has first claim on nodes and storage), within the
    storage cap: halo lightcones existing or being built (prep done or prep active, mocks not done), all classes
    together, <= CAP_SIMS, and Lustre free space >= MIN_FREE_TB;
  * later classes run at a positive Slurm nice and at most MAX_JOBS_LATER jobs at a time.

usage: campaign_ctl.py [--submit] [--quiet]     (default: dry run, prints the plan)
Run by hand, and by every run_node.sh job at its end (CTL=1), under a lock.  State: manifests/ctl_state.json.
Python 3.6, standard library only (runs on the login node and on compute nodes).
"""
import argparse, fcntl, json, os, re, shutil, subprocess, sys, time
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
MAN = os.path.join(HERE, 'manifests')
STAGES = ('prep', 'baryons', 'mocks')


def conf():
    c = {}
    for line in open(os.path.join(HERE, 'campaign.conf')):
        line = line.split('#', 1)[0].strip()
        if '=' in line:
            k, v = line.split('=', 1)
            c[k.strip()] = v.strip().strip('"')
    return c


def chunks(cls, suite, size):
    """Split manifests/<cls>/<suite>.txt into chunk files (rewritten only if missing); return [(name, [sims])]."""
    path = os.path.join(MAN, cls, suite + '.txt')
    if not os.path.exists(path):
        return []
    sims = [l.strip() for l in open(path) if l.strip()]
    d = os.path.join(MAN, cls, 'chunks'); os.makedirs(d, exist_ok=True)
    out = []
    for i in range(0, len(sims), size):
        name = '%s_%03d' % (suite, i // size)
        f = os.path.join(d, name + '.txt')
        part = sims[i:i + size]
        if not os.path.exists(f):
            open(f, 'w').write('\n'.join(part) + '\n')
        elif [l.strip() for l in open(f) if l.strip()] != part:
            sys.exit('chunk %s differs from its manifest: remove the chunk files or fix the manifest' % f)
        out.append((name, part))
    return out


def queue():
    """{job name: [(id, state, reason)]} for the user's jobs."""
    out = subprocess.check_output(['squeue', '-h', '-u', os.environ.get('USER', ''), '-o', '%i|%j|%T|%r'])
    q = {}
    for line in out.decode().splitlines():
        i, j, t, r = line.split('|')
        q.setdefault(j, []).append((i, t, r))
    return q


def free_tb(path='/share/lustre'):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 1e12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--submit', action='store_true')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()
    c = conf()
    lock = open(os.path.join(MAN, '.ctl.lock'), 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print('another pass is running'); return
    state_f = os.path.join(MAN, 'ctl_state.json')
    state = json.load(open(state_f)) if os.path.exists(state_f) else {}
    done_cache = set(state.get('final', []))      # simulations whose last allowed stage is done (never re-checked)
    retries = state.get('retries', {})
    classes = c['CLASSES'].split()
    enabled = set(c.get('ENABLED', '').split())
    cap, size = int(c['CAP_SIMS']), int(c['CHUNK'])
    q = queue()

    def status(sim, allowed):
        """set of done stages among allowed; cached once the last allowed stage is done."""
        key = sim + '|' + allowed[-1]
        if key in done_cache:
            return set(allowed)
        s = {st for st in STAGES if os.path.exists(os.path.join(sim, st + '_done.json'))}
        if allowed[-1] in s:
            done_cache.add(key)
        return s

    # ---- pass 1: state of every chunk
    rows = []                                   # (cls, name, sims, active jobs, per-sim done sets)
    catalogs = 0                                # storage cap usage
    for cls in classes:
        allowed = c.get('STAGES_' + cls, 'prep baryons mocks').split()
        for suite in c.get('SUITES_' + cls, '').split():
            for name, sims in chunks(cls, suite, size):
                act = [(j, x) for st in STAGES for j in ['%s_%s_%s' % (cls, st[0], name)] for x in q.get(j, [])]
                done = [status(s, allowed) for s in sims]
                prep_active = any(j.split('_')[1] == 'p' and x[1] in ('RUNNING', 'PENDING', 'CONFIGURING')
                                  for j, x in act)
                catalogs += sum(1 for d in done if 'mocks' not in d and ('prep' in d or prep_active))
                rows.append((cls, name, sims, act, done, allowed))

    tb = free_tb()
    later_jobs = sum(len(v) for j, v in q.items() if j.split('_')[0] in classes[1:])
    plan, attention, summary = [], [], OrderedDict()
    blocked_class = False                        # an earlier class still has unreleased chunks
    for cls in classes:
        cls_rows = [r for r in rows if r[0] == cls]
        s = summary.setdefault(cls, OrderedDict((k, 0) for k in
                                                ('chunks', 'complete', 'active', 'waiting', 'retry', 'attention')))
        unreleased = 0                           # chunks never released that stay unreleased this pass
        for _, name, sims, act, done, allowed in cls_rows:
            s['chunks'] += 1
            last = allowed[-1]
            if all(last in d for d in done):
                s['complete'] += 1; continue
            if act:
                s['active'] += 1; continue
            first = next(st for st in allowed if any(st not in d for d in done))
            stages = allowed[allowed.index(first):]
            started = any(d for d in done) or name in retries.get(cls, {})
            key = cls + '/' + name
            if started:                                     # ended incomplete: failure, cut by time, or never ran
                n = retries.get(cls, {}).get(name, 0)
                if n >= int(c['RETRIES']):
                    s['attention'] += 1
                    attention.append('%s: %d simulations unfinished after %d retries (first stage %s)'
                                     % (key, sum(1 for d in done if last not in d), n, first)); continue
            later = cls != classes[0]
            need_prep = sum(1 for d in done if 'prep' not in d) if first == 'prep' else 0
            if (cls not in enabled or blocked_class
                    or (later and later_jobs + len(stages) > int(c['MAX_JOBS_LATER']))
                    or (need_prep and (catalogs + need_prep > cap or tb < float(c['MIN_FREE_TB'])))):
                s['waiting'] += 1
                unreleased += 0 if started else 1
                continue
            catalogs += need_prep
            if later:
                later_jobs += len(stages)
            if started:
                s['retry'] += 1
                retries.setdefault(cls, {})[name] = retries.get(cls, {}).get(name, 0) + 1
            else:
                retries.setdefault(cls, {}).setdefault(name, 0)      # mark as released
            plan.append((cls, name, stages, started))
        blocked_class = blocked_class or unreleased > 0

    # ---- submit
    out = []
    for cls, name, stages, retry in plan:
        suite = re.sub(r'^runs', '', name.rsplit('_', 1)[0])
        mf = os.path.join(MAN, cls, 'chunks', name + '.txt')
        dep = []
        for st in stages:
            cmd = ['sbatch', '--parsable', '-p', c['PARTS_' + st], '--exclusive', '--mem=0', '-t', c['TIME'],
                   '--nice=' + c.get('NICE_' + cls, '0'), '-J', '%s_%s_%s' % (cls, st[0], name),
                   '--export=ALL,STAGE=%s,CLASS=%s,CTL=1' % (st, cls)]
            if c.get('EXCLUDE'):
                cmd += ['--exclude=' + c['EXCLUDE']]
            if st == 'prep' and c.get('MAX_PREP_RUNNING'):
                cmd += ['--hold']                   # released below, MAX_PREP_RUNNING at a time
            cmd += dep + ['run_node.sh', suite, mf]
            if a.submit:
                jid = subprocess.check_output(cmd, cwd=HERE).decode().strip().split(';')[0]
            else:
                jid = 'DRY'
            dep = ['--dependency=afterany:' + jid]
            out.append('%s %s %s %s%s' % (time.strftime('%F %T'), cls, name, st, (' retry' if retry else '') + ' ' + jid))

    # ---- prep concurrency: the FoF extraction is limited by the filesystem (aggregate ~14 simulations per hour
    # whether 3 or 8 prep jobs run), so more prep jobs only hold nodes.  Release held prep jobs in class order.
    if c.get('MAX_PREP_RUNNING'):
        q = queue()
        prep = [(j, x) for j, v in q.items() for x in v if '_p_runs' in j]
        live = [1 for j, x in prep if x[1] in ('RUNNING', 'CONFIGURING')
                or (x[1] == 'PENDING' and x[2] not in ('JobHeldUser', 'Dependency'))]
        held = sorted((classes.index(j.split('_p_')[0]) if j.split('_p_')[0] in classes else -1, int(x[0]), j)
                      for j, x in prep if x[1] == 'PENDING' and x[2] == 'JobHeldUser')
        for _, jid, j in held[:max(0, int(c['MAX_PREP_RUNNING']) - len(live))]:
            if a.submit:
                subprocess.call(['scontrol', 'release', str(jid)])
            out.append('%s release %s %s' % (time.strftime('%F %T'), j, jid))
    if a.submit:
        state = {'final': sorted(done_cache), 'retries': retries, 'updated': time.strftime('%F %T')}
        json.dump(state, open(state_f + '.tmp', 'w')); os.replace(state_f + '.tmp', state_f)
    report = ['%s  %s  storage cap: %d of %d halo lightcones, Lustre free %.0f TB'
              % (time.strftime('%F %T'), 'SUBMIT' if a.submit else 'DRY RUN', catalogs, cap, tb)]
    for cls, s in summary.items():
        report.append('  %-8s %s%s' % (cls, '  '.join('%s %d' % kv for kv in s.items()),
                                        '' if cls in enabled else '  (not enabled)'))
    report += ['  ' + l for l in out] or ['  nothing to submit']
    report += ['  ATTENTION ' + l for l in attention]
    if not a.quiet or out or attention:
        print('\n'.join(report))


if __name__ == '__main__':
    main()

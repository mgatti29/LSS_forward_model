#!/usr/bin/env python3
"""Campaign controller, continuous flow: every simulation moves to its next stage as soon as its previous stage is
done, in small single-node batch jobs, with the stages balanced by backlog targets (campaign.conf).

One pass:
  * state of every simulation of the enabled classes: next stage (prep, baryons, mocks), done, or ATTENTION;
    a simulation in a queued or running job of a stage is claimed for that stage (never submitted twice);
  * a job that ended without finishing some of its simulations counts one attempt for them; after RETRIES
    resubmissions a simulation is left alone and listed under ATTENTION;
  * mocks (highest priority, nice NICE_mocks): batches of MOCKS_BATCH_<pool> ready simulations per pool
    (CORES64, SMP; CORES40/RCIF only above MOCKS_FALLBACK_BACKLOG), keeping MOCKS_PENDING_<pool> jobs queued;
  * baryons (NICE_baryons): batches of BARYONS_BATCH on BARYONS_PARTS while the baryonified backlog is below
    BARYONIFIED_TARGET;
  * prep (NICE_prep, submitted held, MAX_PREP_RUNNING released at a time): only while prepared-not-baryonified plus
    in-flight prep simulations are below PREPARED_TARGET, and the IA halo lightcones (prep done or in flight, mocks not
    done; all classes) stay within CAP_SIMS and Lustre keeps MIN_FREE_TB;
  * classes in CLASSES order: a later class gets new simulations only once every simulation of the earlier classes
    has started, at its NICE_<class> offset and with at most MAX_JOBS_LATER jobs.
A partial batch is submitted when its oldest simulation has waited more than PARTIAL_AFTER_H hours, or when nothing
upstream can fill it.

usage: campaign_ctl.py [--submit] [--quiet]     (default: dry run, prints the plan and the backlog)
Run by hand, every 30 min, and by every job it submits at its end (CTL=1 in run_node.sh), under a lock.
State: manifests/ctl_state.json; batch manifests: manifests/batches/<job name>.txt.  Python 3.6, standard library.
"""
import argparse, fcntl, json, os, re, subprocess, time
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
# sbatch --export=ALL passes the submitter's environment on: a pass running inside a small job (heartbeat -c 1,
# ctl_validate -c 4) must not hand its CPU count and thread limits to the whole-node jobs it submits.
CLEAN_ENV = {k: v for k, v in os.environ.items()
             if not k.startswith(('SLURM_', 'SBATCH_', 'SRUN_', 'OMP_', 'OPENBLAS_', 'MKL_', 'NUMEXPR_'))}
MAN = os.path.join(HERE, 'manifests')
BATCH_DIR = os.path.join(MAN, 'batches')
LFM = os.path.abspath(os.path.join(HERE, '..', '..', '..'))      # the checkout holding this script (run by the jobs)
STAGES = ('prep', 'baryons', 'mocks')
LETTER = {'p': 'prep', 'b': 'baryons', 'm': 'mocks'}
JOB_RE = re.compile(r'^(.+)_([pbm])_(.+)$')


def conf():
    c = {}
    for line in open(os.path.join(HERE, 'campaign.conf')):
        line = line.split('#', 1)[0].strip()
        if '=' in line:
            k, v = line.split('=', 1)
            c[k.strip()] = v.strip().strip('"')
    return c


def queue():
    """[(id, name, state, reason, partition)] of the user's jobs."""
    out = subprocess.check_output(['squeue', '-h', '-u', os.environ.get('USER', ''), '-o', '%i|%j|%T|%r|%P'])
    return [tuple(l.split('|')) for l in out.decode().splitlines() if l]


def job_sims(name):
    """(stage, [sims]) of a campaign job name (batch or legacy chunk), or None."""
    m = JOB_RE.match(name)
    if not m:
        return None
    cls, letter, rest = m.groups()
    for f in (os.path.join(BATCH_DIR, name + '.txt'), os.path.join(MAN, cls, 'chunks', rest + '.txt')):
        if os.path.exists(f):
            return LETTER[letter], [l.strip() for l in open(f) if l.strip()]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--submit', action='store_true')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()
    c = conf()
    I = lambda k, d=0: int(c.get(k, d))
    os.makedirs(BATCH_DIR, exist_ok=True)
    if a.submit:   # the lock below is cluster-wide only on Lustre mounted with flock (compute nodes, not the login
        mnt = [l.split() for l in open('/proc/mounts') if l.split()[1] == '/share/lustre']   # node's NFS re-export)
        if not mnt or mnt[-1][2] != 'lustre' or 'flock' not in mnt[-1][3].split(','):
            raise SystemExit('--submit only on a compute node (/share/lustre must be Lustre with flock here)')
    lock = open(os.path.join(MAN, '.ctl.lock'), 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print('another pass is running'); return
    state_f = os.path.join(MAN, 'ctl_state.json')
    state = json.load(open(state_f)) if os.path.exists(state_f) else {}
    final = set(state.get('final', []))
    attempts = state.get('attempts', {})
    seen_jobs = state.get('jobs', {})
    counter = state.get('counter', 0)
    classes = c['CLASSES'].split()
    enabled = [k for k in classes if k in c.get('ENABLED', '').split()]
    now = time.time()

    q = queue()

    # ---- gate for later classes: AUTO_ENABLE joins ENABLED once validate_nonlcdm.py has written
    # manifests/<AUTO_ENABLE_AFTER>/PASSED; the check is submitted when every validation simulation has its mocks
    gate_notes, gate_attention = [], []
    gate = c.get('AUTO_ENABLE_AFTER', '')
    if gate and c.get('AUTO_ENABLE', ''):
        gd = os.path.join(MAN, gate)
        if os.path.exists(os.path.join(gd, 'PASSED')):
            add = c['AUTO_ENABLE'].split()
            if not state.get('auto_enabled'):
                gate_notes.append('validation %s PASSED: enabling %s' % (gate, ' '.join(add)))
                state['auto_enabled'] = time.strftime('%F %T')
            enabled = [k for k in classes if k in enabled or k in add]
        elif os.path.exists(os.path.join(gd, 'FAILED')):
            gate_attention.append('validation %s FAILED (%s): %s not enabled'
                                  % (gate, os.path.join(gd, 'FAILED'), c['AUTO_ENABLE']))
        else:
            vsims = [l.strip() for f in sorted(os.listdir(gd)) if f.endswith('.txt')
                     for l in open(os.path.join(gd, f)) if l.strip()]
            if (vsims and all(os.path.exists(os.path.join(s, 'mocks_done.json')) for s in vsims)
                    and not any(x[1] == 'ctl_validate' for x in q)):
                jid = 'DRY'
                if a.submit:
                    jid = subprocess.check_output(['sbatch', '--parsable', '--export=ALL,HERE=' + HERE, 'validate_nonlcdm.sh'],
                                                  cwd=HERE, universal_newlines=True).strip()
                gate_notes.append('ctl_validate: checking %d validation simulations of %s (%s)' % (len(vsims), gate, jid))
    claimed = {s: set() for s in STAGES}
    active = {}
    for jid, name, st, reason, part in q:
        js = job_sims(name)
        if js:
            active[name] = js
            claimed[js[0]].update(js[1])

    def done_stages(sim, allowed):
        key = sim + '|' + allowed[-1]
        if key in final:
            return set(allowed)
        d = {s for s in STAGES if os.path.exists(os.path.join(sim, s + '_done.json'))}
        if allowed[-1] in d:
            final.add(key)
        return d

    # attempts: a job seen before and gone now, for its simulations that did not finish its stage
    gone = [n for n in seen_jobs if n not in active]
    for n in gone:
        stage, sims = seen_jobs[n]
        for s in sims:
            if not os.path.exists(os.path.join(s, stage + '_done.json')):
                attempts[s + '|' + stage] = attempts.get(s + '|' + stage, 0) + 1

    # ---- state of every simulation of the enabled classes
    ready = {s: [] for s in STAGES}            # (class, suite, sim, waiting since)
    counts = OrderedDict((k, 0) for k in ('fresh', 'prepping', 'prepared', 'baryonifying', 'baryonified', 'mocking',
                                          'done', 'held', 'attention'))
    attention, catalogs, prepared_backlog, baryonified_backlog = [], 0, 0, 0
    fresh_left = {}
    for cls in enabled:
        allowed = c.get('STAGES_' + cls, 'prep baryons mocks').split()
        fresh_left[cls] = 0
        for suite in c.get('SUITES_' + cls, '').split():
            path = os.path.join(MAN, cls, suite + '.txt')
            if not os.path.exists(path):
                continue
            for sim in (l.strip() for l in open(path) if l.strip()):
                d = done_stages(sim, allowed)
                if 'prep' in d and 'mocks' not in d:
                    catalogs += 1
                if allowed[-1] in d:
                    counts['done' if allowed[-1] == 'mocks' else 'held'] += 1; continue
                nxt = next(s for s in allowed if s not in d)
                if sim in claimed[nxt]:
                    counts[{'prep': 'prepping', 'baryons': 'baryonifying', 'mocks': 'mocking'}[nxt]] += 1
                    if nxt == 'prep':
                        catalogs += 1
                        prepared_backlog += 1      # in-flight prep counts toward PREPARED_TARGET on every pass
                    elif nxt == 'baryons':
                        prepared_backlog += 1
                    else:
                        baryonified_backlog += 1
                    continue
                if attempts.get(sim + '|' + nxt, 0) > I('RETRIES', 2):
                    counts['attention'] += 1
                    attention.append('%s: %s failed %d times' % (sim, nxt, attempts[sim + '|' + nxt])); continue
                if nxt == 'prep':
                    counts['fresh'] += 1; fresh_left[cls] += 1
                    since = now
                else:
                    prev = STAGES[STAGES.index(nxt) - 1]
                    try:
                        since = os.path.getmtime(os.path.join(sim, prev + '_done.json'))
                    except OSError:
                        since = now
                    counts['prepared' if nxt == 'baryons' else 'baryonified'] += 1
                    if nxt == 'baryons':
                        prepared_backlog += 1
                    else:
                        baryonified_backlog += 1
                ready[nxt].append((cls, suite, sim, since))

    st_fs = os.statvfs('/share/lustre')
    tb = st_fs.f_bavail * st_fs.f_frsize / 1e12
    pending = lambda tag: sum(1 for jid, n, st, r, p in q if st == 'PENDING' and tag in n)
    later_jobs = sum(1 for jid, n, st, r, p in q if JOB_RE.match(n) and JOB_RE.match(n).group(1) in enabled[1:])
    plan = []

    def take(stage, size, partial_h, cls_ok=lambda k: True):
        """Pop up to size ready simulations of one class and suite (earliest class first); None if not worth a job."""
        pool = [x for x in ready[stage] if cls_ok(x[0])]
        if not pool:
            return None
        cls, suite = pool[0][0], pool[0][1]
        group = [x for x in pool if x[0] == cls and x[1] == suite][:size]
        if len(group) < size and now - min(x[3] for x in group) < 3600 * partial_h:
            # not a full batch yet: wait, unless nothing upstream can fill it
            if stage == 'prep':
                return None
            up = STAGES[STAGES.index(stage) - 1]
            if any(x[0] == cls and x[1] == suite for x in ready[up]) or claimed[up]:
                return None
        for x in group:
            ready[stage].remove(x)
        return cls, suite, [x[2] for x in group]

    def submit(stage, tag, parts, cls, suite, sims, tlimit, hold=False, nodes='', stage_nice=None):
        nonlocal counter
        counter += 1
        name = '%s_%s_%s%05d' % (cls, stage[0], tag, counter)
        nice = I('NICE_' + cls) + (I('NICE_' + stage) if stage_nice is None else stage_nice)
        cmd = ['sbatch', '--parsable', '-p', parts, '--exclusive', '--mem=0', '-t', tlimit, '--nice=%d' % nice,
               '-J', name, '--export=ALL,STAGE=%s,CLASS=%s,CTL=1,LFM=%s' % (stage, cls, LFM)]
        if nodes:
            cmd += ['-w', nodes]                    # a pool pinned to a node (EXCLUDE does not apply)
        elif c.get('EXCLUDE'):
            cmd += ['--exclude=' + c['EXCLUDE']]
        if hold:
            cmd += ['--hold']
        mf = os.path.join(BATCH_DIR, name + '.txt')
        cmd += ['run_node.sh', re.sub(r'^runs', '', suite), mf]
        if a.submit:
            open(mf, 'w').write('\n'.join(sims) + '\n')
            jid = subprocess.check_output(cmd, cwd=HERE, env=CLEAN_ENV).decode().strip().split(';')[0]
            seen_jobs[name] = [stage, sims]
        else:
            jid = 'DRY'
        plan.append('%s %s on %s: %d simulations from %s (%s)' % (name, stage, parts, len(sims),
                                                                os.path.relpath(sims[0], '/share/lustre/mgatti/mocks'), jid))
        claimed[stage].update(sims)

    later_ok = lambda k: k == enabled[0] or later_jobs < I('MAX_JOBS_LATER', 4)

    # ---- mocks: per pool, keep MOCKS_PENDING_<pool> queued jobs
    for pool in c.get('MOCKS_POOLS', 'CORES64').split():
        short = c.get('MOCKS_TAG_' + pool, pool[:3])
        tag = '_m_' + short
        while pending(tag) + sum(1 for l in plan if tag in l) < I('MOCKS_PENDING_' + pool, 1):
            got = take('mocks', I('MOCKS_BATCH_' + pool, 6), float(c.get('PARTIAL_AFTER_H', 2)), later_ok)
            if not got:
                break
            submit('mocks', short, c.get('MOCKS_PARTS_' + pool, pool), got[0], got[1], got[2],
                   c.get('MOCKS_TIME_' + pool, '1-00:00:00'), nodes=c.get('MOCKS_NODES_' + pool, ''))
            later_jobs += got[0] != enabled[0]
    while (len(ready['mocks']) > I('MOCKS_FALLBACK_BACKLOG', 10 ** 9)
           and pending('m_FB') + sum(1 for l in plan if 'm_FB' in l) < 1):
        got = take('mocks', I('MOCKS_BATCH_FALLBACK', 3), 0, later_ok)
        if not got:
            break
        submit('mocks', 'FB', c['MOCKS_FALLBACK_PARTS'], got[0], got[1], got[2], c.get('MOCKS_TIME_FALLBACK', '1-00:00:00'))

    # ---- baryons: while the baryonified backlog is below its target
    while (pending('_b_') + sum(1 for l in plan if '_b_' in l) < I('BARYONS_PENDING', 2)
           and baryonified_backlog < I('BARYONIFIED_TARGET', 48)):
        got = take('baryons', I('BARYONS_BATCH', 4), float(c.get('PARTIAL_AFTER_H', 2)), later_ok)
        if not got:
            break
        low = baryonified_backlog < I('BARYONIFIED_LOW', 0)    # mocks nodes about to run dry: compete with mocks
        submit('baryons', 'B', c['BARYONS_PARTS'], got[0], got[1], got[2], c.get('BARYONS_TIME', '12:00:00'),
               stage_nice=I('NICE_baryons_low') if low else None)
        baryonified_backlog += len(got[2])
        later_jobs += got[0] != enabled[0]

    # ---- prep: keep prepared-not-baryonified + in-flight prep below PREPARED_TARGET, within the storage cap
    first_fresh = lambda k: all(fresh_left.get(e, 0) == 0 for e in enabled[:enabled.index(k)])
    while True:
        size = I('PREP_BATCH', 6)
        if (prepared_backlog + size > I('PREPARED_TARGET', 48) or catalogs + size > I('CAP_SIMS', 400)
                or tb < float(c.get('MIN_FREE_TB', 30))):
            break
        got = take('prep', size, 0, lambda k: first_fresh(k) and later_ok(k))
        if not got:
            break
        submit('prep', 'P', c['PREP_PARTS'], got[0], got[1], got[2], c.get('PREP_TIME', '10:00:00'),
               hold=bool(c.get('MAX_PREP_RUNNING')))
        prepared_backlog += len(got[2]); catalogs += len(got[2])
        later_jobs += got[0] != enabled[0]

    # ---- release held prep jobs, MAX_PREP_RUNNING at a time (prep is filesystem-bound)
    if c.get('MAX_PREP_RUNNING'):
        q2 = queue() if a.submit else q
        preps = [(jid, n, st, r) for jid, n, st, r, p in q2 if JOB_RE.match(n) and JOB_RE.match(n).group(2) == 'p']
        live = sum(1 for jid, n, st, r in preps if st in ('RUNNING', 'CONFIGURING')
                   or (st == 'PENDING' and r not in ('JobHeldUser', 'Dependency')))
        held = sorted((classes.index(JOB_RE.match(n).group(1)) if JOB_RE.match(n).group(1) in classes else 99,
                       int(jid), n) for jid, n, st, r in preps if st == 'PENDING' and r == 'JobHeldUser')
        for _, jid, n in held[:max(0, I('MAX_PREP_RUNNING') - live)]:
            if a.submit:
                subprocess.call(['scontrol', 'release', str(jid)])
            plan.append('release %s (%s)' % (n, jid))

    if a.submit:
        for n in gone:
            seen_jobs.pop(n, None)
        for n, js in active.items():
            seen_jobs.setdefault(n, list(js))
        state = {'auto_enabled': state.get('auto_enabled'), 'final': sorted(final), 'attempts': attempts, 'jobs': seen_jobs, 'counter': counter,
                 'updated': time.strftime('%F %T'), 'counts': counts, 'catalogs': catalogs}
        json.dump(state, open(state_f + '.tmp', 'w')); os.replace(state_f + '.tmp', state_f)
    report = ['%s  %s  enabled %s; halo lightcones %d of %d; Lustre free %.0f TB'
              % (time.strftime('%F %T'), 'SUBMIT' if a.submit else 'DRY RUN', ' '.join(enabled), catalogs,
                 I('CAP_SIMS', 400), tb),
              '  ' + '  '.join('%s %d' % kv for kv in counts.items())]
    plan = gate_notes + plan
    attention = gate_attention + attention
    report += ['  ' + l for l in plan] or ['  nothing to submit']
    report += ['  ATTENTION ' + l for l in attention]
    if not a.quiet or plan or attention:
        print('\n'.join(report))


if __name__ == '__main__':
    main()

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

usage: campaign_ctl.py [--conf FILE] [--submit] [--quiet]    (default: dry run, prints the plan and the backlog)
       campaign_ctl.py [--conf FILE] --get KEY                (prints one configuration value, for the job scripts)
Run by hand, every 30 min, and by every job it submits at its end (CTL=1 in run_node.sh), under a lock.
State: MANIFESTS/ctl_state.json; batch manifests: MANIFESTS/batches/<job name>.txt.  Python 3.6, standard library.

Several campaigns run side by side, one configuration each (--conf, env CAMPAIGN_CONF; default campaign.conf, the
historical-SC campaign started before 2026-12-18): each has its own MANIFESTS directory (state, lock, batches), job-name
prefix JOB_PREFIX (it only counts and claims its own jobs; prep jobs of every campaign count toward MAX_PREP_RUNNING,
the filesystem limit), heartbeat job name HEARTBEAT, SC prescription SC_PRESCRIPTION (make_mocks.py
--sc-prescription) and output location: the simulation directory, or OUT_ROOT/OUT_TAG/<suite>/<run> (make_mocks.py
--out-root), where the stage markers are then looked for.  REQUIRE_SIM: files that must exist in the simulation
directory before a simulation is taken (e.g. baryons_done.json: the regeneration reuses the baryonified density).
Stages left out of STAGES_<class> are skipped (e.g. "prep mocks": no baryons stage).
"""
import argparse, fcntl, json, os, re, subprocess, time
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
# sbatch --export=ALL passes the submitter's environment on: a pass running inside a small job (heartbeat -c 1,
# ctl_validate -c 4) must not hand its CPU count and thread limits to the whole-node jobs it submits.
CLEAN_ENV = {k: v for k, v in os.environ.items()
             if not k.startswith(('SLURM_', 'SBATCH_', 'SRUN_', 'OMP_', 'OPENBLAS_', 'MKL_', 'NUMEXPR_'))}
MAN = os.path.join(HERE, 'manifests')             # set from the configuration (MANIFESTS) in main
BATCH_DIR = os.path.join(MAN, 'batches')
LFM = os.path.abspath(os.path.join(HERE, '..', '..', '..'))      # the checkout holding this script (run by the jobs)
STAGES = ('prep', 'baryons', 'tsz', 'mocks')
LETTER = {'p': 'prep', 'b': 'baryons', 'm': 'mocks'}
JOB_RE = re.compile(r'^(.+)_([pbm])_(.+)$')


DEFAULTS = {'MANIFESTS': 'manifests', 'JOB_PREFIX': '', 'HEARTBEAT': 'ctl_heartbeat', 'SC_PRESCRIPTION': 'historical',
            'OUT_ROOT': '', 'OUT_TAG': '', 'REQUIRE_SIM': ''}


def conf_path(name=None):
    name = name or os.environ.get('CAMPAIGN_CONF') or 'campaign.conf'
    return name if os.path.isabs(name) else os.path.join(HERE, name)


def conf(name=None):
    c = dict(DEFAULTS)
    for line in open(conf_path(name)):
        line = line.split('#', 1)[0].strip()
        if '=' in line:
            k, v = line.split('=', 1)
            c[k.strip()] = v.strip().strip('"')
    return c


def out_root(c):
    """Output root of the campaign ('' = the simulation directories): OUT_ROOT/OUT_TAG."""
    if not c['OUT_ROOT']:
        return ''
    return os.path.join(c['OUT_ROOT'], c['OUT_TAG']) if c['OUT_TAG'] else c['OUT_ROOT']


def out_dir(sim, root):
    """Directory holding the outputs and stage markers of SIM (make_mocks.py out_dir: ROOT/<suite>/<run>)."""
    if not root:
        return sim
    real = os.path.realpath(sim)
    return os.path.join(root, os.path.basename(os.path.dirname(real)), os.path.basename(real))


def check_conf(c):
    """A non-historical SC prescription never writes into the simulation directories (they hold historical
    mocks), and the version tag names the prescription of the checkout's config/sc_priors.json."""
    if c['SC_PRESCRIPTION'] != 'historical':
        if not c['OUT_ROOT']:
            raise SystemExit('SC_PRESCRIPTION=%s needs OUT_ROOT (the simulation directories hold historical mocks)'
                             % c['SC_PRESCRIPTION'])
        cfg = json.load(open(os.path.join(LFM, 'Projects', 'des_decade_run', 'config', 'sc_priors.json')))
        if c['SC_PRESCRIPTION'] == 'production' and c['OUT_TAG'] and c['OUT_TAG'] != cfg.get('prescription'):
            raise SystemExit('OUT_TAG %s is not the production prescription %s of %s' % (
                c['OUT_TAG'], cfg.get('prescription'), LFM))


def queue():
    """[(id, name, state, reason, partition)] of the user's jobs."""
    out = subprocess.check_output(['squeue', '-h', '-u', os.environ.get('USER', ''), '-o', '%i|%j|%T|%r|%P'])
    return [tuple(l.split('|')) for l in out.decode().splitlines() if l]


def own_job(name, prefix, classes):
    """Job of this campaign: name PREFIX<class>_<stage letter>_<rest>, class of CLASSES."""
    m = JOB_RE.match(name)
    return bool(m) and m.group(1).startswith(prefix) and m.group(1)[len(prefix):] in classes


def job_sims(name, prefix=''):
    """(stage, [sims]) of a campaign job name (batch or legacy chunk), or None."""
    m = JOB_RE.match(name)
    if not m or not m.group(1).startswith(prefix):
        return None
    cls, letter, rest = m.groups()
    cls = cls[len(prefix):]
    for f in (os.path.join(BATCH_DIR, name + '.txt'), os.path.join(MAN, cls, 'chunks', rest + '.txt')):
        if os.path.exists(f):
            return LETTER[letter], [l.strip() for l in open(f) if l.strip()]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--submit', action='store_true')
    ap.add_argument('--quiet', action='store_true')
    ap.add_argument('--conf', help='campaign configuration (default: env CAMPAIGN_CONF, else campaign.conf)')
    ap.add_argument('--get', metavar='KEY', help='print one configuration value and exit')
    a = ap.parse_args()
    c = conf(a.conf)
    if a.get:
        print(out_root(c) if a.get == 'OUT_DIR_ROOT' else c.get(a.get, ''))
        return
    check_conf(c)
    global MAN, BATCH_DIR
    MAN = os.path.join(HERE, c['MANIFESTS'])
    BATCH_DIR = os.path.join(MAN, 'batches')
    prefix, root = c['JOB_PREFIX'], out_root(c)
    od = lambda sim: out_dir(sim, root)
    require = c['REQUIRE_SIM'].split()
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
            if (vsims and all(os.path.exists(os.path.join(od(s), 'mocks_done.json')) for s in vsims)
                    and not any(x[1] == 'ctl_validate' for x in q)):
                jid = 'DRY'
                if a.submit:
                    jid = subprocess.check_output(['sbatch', '--parsable', '--export=ALL,HERE=' + HERE, 'validate_nonlcdm.sh'],
                                                  cwd=HERE, universal_newlines=True).strip()
                gate_notes.append('ctl_validate: checking %d validation simulations of %s (%s)' % (len(vsims), gate, jid))
    q_all, q = q, [x for x in q if own_job(x[1], prefix, classes)]     # this campaign's jobs
    claimed = {s: set() for s in STAGES}
    active = {}
    for jid, name, st, reason, part in q:
        js = job_sims(name, prefix)
        if js:
            active[name] = js
            claimed[js[0]].update(js[1])

    def done_stages(sim, allowed):
        key = sim + '|' + allowed[-1]
        if key in final:
            return set(allowed)
        d = {s for s in STAGES if os.path.exists(os.path.join(od(sim), s + '_done.json'))}
        if allowed[-1] in d:
            final.add(key)
        return d

    # attempts: a job seen before and gone now, for its simulations that did not finish its stage
    gone = [n for n in seen_jobs if n not in active]
    for n in gone:
        stage, sims = seen_jobs[n]
        for s in sims:
            if not os.path.exists(os.path.join(od(s), stage + '_done.json')):
                attempts[s + '|' + stage] = attempts.get(s + '|' + stage, 0) + 1

    # ---- state of every simulation of the enabled classes
    ready = {s: [] for s in STAGES}            # (class, suite, sim, waiting since)
    counts = OrderedDict((k, 0) for k in ('fresh', 'prepping', 'prepared', 'baryonifying', 'baryonified',
                                          'tsz_ready', 'tszing', 'mocking', 'done', 'held', 'attention'))
    if require:
        counts['waiting'] = 0                  # REQUIRE_SIM files not yet in the simulation directory
    attention, catalogs, prepared_backlog, baryonified_backlog = [], 0, 0, 0
    fresh_left = {}
    for cls in enabled:
        allowed = c.get('STAGES_' + cls, 'prep baryons tsz mocks').split()
        fresh_left[cls] = 0
        for suite in c.get('SUITES_' + cls, '').split():
            path = os.path.join(MAN, cls, suite + '.txt')
            if not os.path.exists(path):
                continue
            for sim in (l.strip() for l in open(path) if l.strip()):
                d = done_stages(sim, allowed)
                if 'prep' in d and not ({'tsz', 'mocks'} <= d):
                    catalogs += 1
                if allowed[-1] in d:
                    counts['done' if allowed[-1] == 'mocks' else 'held'] += 1; continue
                nxt = next(s for s in allowed if s not in d)
                if require and not d and sim not in claimed[nxt] and not all(
                        os.path.exists(os.path.join(sim, f)) for f in require):
                    counts['waiting'] += 1; continue
                if sim in claimed[nxt]:
                    counts[{'prep': 'prepping', 'baryons': 'baryonifying', 'tsz': 'tszing', 'mocks': 'mocking'}[nxt]] += 1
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
                    # REQUIRE_SIM: waiting since the required files appeared (a partial prep batch then goes after
                    # PARTIAL_AFTER_H); otherwise prep is submitted in full batches only
                    since = max(os.path.getmtime(os.path.join(sim, f)) for f in require) if require else now
                else:
                    prev = allowed[allowed.index(nxt) - 1]     # previous stage of this class (some may be skipped)
                    try:
                        since = os.path.getmtime(os.path.join(od(sim), prev + '_done.json'))
                    except OSError:
                        since = now
                    counts['prepared' if nxt == 'baryons' else 'baryonified' if nxt == 'mocks' else 'tsz_ready'] += 1
                    if nxt == 'baryons':
                        prepared_backlog += 1
                    elif nxt == 'mocks':
                        baryonified_backlog += 1
                ready[nxt].append((cls, suite, sim, since))

    st_fs = os.statvfs('/share/lustre')
    tb = st_fs.f_bavail * st_fs.f_frsize / 1e12
    pending = lambda tag: sum(1 for jid, n, st, r, p in q if st == 'PENDING' and tag in n)
    upstream = lambda cls, stage: (lambda al: al[al.index(stage) - 1] if stage in al and al.index(stage) else None)(
        c.get('STAGES_' + cls, 'prep baryons tsz mocks').split())
    later_jobs = sum(1 for jid, n, st, r, p in q if JOB_RE.match(n) and JOB_RE.match(n).group(1)[len(prefix):] in enabled[1:])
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
            if stage == 'prep' and not require:
                return None
            up = upstream(cls, stage)
            if up is None or any(x[0] == cls and x[1] == suite for x in ready[up]) or claimed[up]:
                return None
        for x in group:
            ready[stage].remove(x)
        return cls, suite, [x[2] for x in group]

    def submit(stage, tag, parts, cls, suite, sims, tlimit, hold=False, nodes='', stage_nice=None):
        nonlocal counter
        counter += 1
        name = '%s%s_%s_%s%05d' % (prefix, cls, stage[0], tag, counter)
        nice = I('NICE_' + cls) + (I('NICE_' + stage) if stage_nice is None else stage_nice)
        exports = 'ALL,STAGE=%s,CLASS=%s,CTL=1,LFM=%s,CAMPAIGN_CONF=%s,SC_PRESCRIPTION=%s,OUT_ROOT=%s' % (
            stage, cls, LFM, conf_path(a.conf), c['SC_PRESCRIPTION'], root)
        fof_c = c.get('FOF_CONCURRENCY', '')
        if fof_c and int(fof_c) > 0:
            exports += ',FOF_CONCURRENCY=%s' % fof_c
        cmd = ['sbatch', '--parsable', '-p', parts, '--exclusive', '--mem=0', '-t', tlimit, '--nice=%d' % nice,
               '-J', name, '--export=' + exports]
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
    min_tb = float(c.get('MIN_FREE_TB', 30))
    storage_ok = tb >= min_tb
    if not storage_ok:
        plan.append('STORAGE GUARD: %.1f TB free < %.0f TB floor — no new submissions' % (tb, min_tb))

    # ---- mocks: per pool, keep MOCKS_PENDING_<pool> queued jobs
    for pool in c.get('MOCKS_POOLS', 'CORES64').split() if storage_ok else []:
        short = c.get('MOCKS_TAG_' + pool, pool[:3])
        tag = '_m_' + short
        while pending(tag) + sum(1 for l in plan if tag in l) < I('MOCKS_PENDING_' + pool, 1):
            got = take('mocks', I('MOCKS_BATCH_' + pool, 6), float(c.get('PARTIAL_AFTER_H', 2)), later_ok)
            if not got:
                break
            submit('mocks', short, c.get('MOCKS_PARTS_' + pool, pool), got[0], got[1], got[2],
                   c.get('MOCKS_TIME_' + pool, '1-00:00:00'), nodes=c.get('MOCKS_NODES_' + pool, ''))
            later_jobs += got[0] != enabled[0]
    while (storage_ok and len(ready['mocks']) > I('MOCKS_FALLBACK_BACKLOG', 10 ** 9)
           and pending('m_FB') + sum(1 for l in plan if 'm_FB' in l) < 1):
        got = take('mocks', I('MOCKS_BATCH_FALLBACK', 3), 0, later_ok)
        if not got:
            break
        submit('mocks', 'FB', c['MOCKS_FALLBACK_PARTS'], got[0], got[1], got[2], c.get('MOCKS_TIME_FALLBACK', '1-00:00:00'))

    # ---- baryons: while the baryonified backlog is below its target
    while (storage_ok
           and pending('_b_') + sum(1 for l in plan if '_b_' in l) < I('BARYONS_PENDING', 2)
           and baryonified_backlog < I('BARYONIFIED_TARGET', 48)):
        got = take('baryons', I('BARYONS_BATCH', 4), float(c.get('PARTIAL_AFTER_H', 2)), later_ok)
        if not got:
            break
        low = baryonified_backlog < I('BARYONIFIED_LOW', 0)    # mocks nodes about to run dry: compete with mocks
        submit('baryons', 'B', c['BARYONS_PARTS'], got[0], got[1], got[2], c.get('BARYONS_TIME', '12:00:00'),
               stage_nice=I('NICE_baryons_low') if low else None)
        baryonified_backlog += len(got[2])
        later_jobs += got[0] != enabled[0]

    # ---- tsz: independent of baryons/mocks; keep TSZ_PENDING queued jobs
    while (storage_ok
           and pending('_t_') + sum(1 for l in plan if '_t_' in l) < I('TSZ_PENDING', 2)):
        got = take('tsz', I('TSZ_BATCH', 6), float(c.get('PARTIAL_AFTER_H', 2)), later_ok)
        if not got:
            break
        submit('tsz', 'T', c.get('TSZ_PARTS', c.get('BARYONS_PARTS', 'CORES64')), got[0], got[1], got[2],
               c.get('TSZ_TIME', '12:00:00'))
        later_jobs += got[0] != enabled[0]

    # ---- prep: keep prepared-not-baryonified + in-flight prep below PREPARED_TARGET, within the storage cap
    first_fresh = lambda k: all(fresh_left.get(e, 0) == 0 for e in enabled[:enabled.index(k)])
    while True:
        size = I('PREP_BATCH', 6)
        if (prepared_backlog + size > I('PREPARED_TARGET', 48) or catalogs + size > I('CAP_SIMS', 400)
                or not storage_ok):
            break
        got = take('prep', size, float(c.get('PARTIAL_AFTER_H', 2)) if require else 0,
                   lambda k: first_fresh(k) and later_ok(k))
        if not got:
            break
        submit('prep', 'P', c['PREP_PARTS'], got[0], got[1], got[2], c.get('PREP_TIME', '10:00:00'),
               hold=bool(c.get('MAX_PREP_RUNNING')))
        prepared_backlog += len(got[2]); catalogs += len(got[2])
        later_jobs += got[0] != enabled[0]

    # ---- release held prep jobs, MAX_PREP_RUNNING at a time (prep is filesystem-bound: the running prep jobs of
    # every campaign count; only this campaign's held ones are released)
    if c.get('MAX_PREP_RUNNING'):
        q2 = queue() if a.submit else q_all
        preps = [(jid, n, st, r) for jid, n, st, r, p in q2 if JOB_RE.match(n) and JOB_RE.match(n).group(2) == 'p']
        live = sum(1 for jid, n, st, r in preps if st in ('RUNNING', 'CONFIGURING')
                   or (st == 'PENDING' and r not in ('JobHeldUser', 'Dependency')))
        held = sorted((classes.index(JOB_RE.match(n).group(1)[len(prefix):]),
                       int(jid), n) for jid, n, st, r in preps if st == 'PENDING' and r == 'JobHeldUser'
                      and own_job(n, prefix, classes))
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
    report = ['%s  %s  %senabled %s; halo lightcones %d of %d; Lustre free %.0f TB'
              % (time.strftime('%F %T'), 'SUBMIT' if a.submit else 'DRY RUN',
                 '' if not root else 'SC %s -> %s; ' % (c['SC_PRESCRIPTION'], root), ' '.join(enabled), catalogs,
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

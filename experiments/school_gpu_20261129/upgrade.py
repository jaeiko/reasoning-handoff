"""Upgrade a paused-at-record-boundary school reservation without rewriting old results."""
import argparse
import csv
import fcntl
import gzip
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

N=Path(__file__).resolve().parent
O=N.parent/'bidirectional-followup-1127'
Q='priority-1129'
OLD='10d02494cbb62b42b4736c1332cdcc823370b4ca879e9ee371c9526376a1e45b'
SCHEDULE='b8d6f1c75af28f172babca165c0d6260f8773eafbb1989beb354e0a5d7255d3c'
LOCK=O/'.validate-migration-v7.lock'
py=sys.executable

def read(f):return json.loads(f.read_bytes())
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def sha(f):
    h=hashlib.sha256()
    with f.open('rb') as r:
        for s in iter(lambda:r.read(1048576),b''):h.update(s)
    return h.hexdigest()
def need(value,msg):
    if not value:raise RuntimeError(msg)
def atomic(path,data):
    tmp=path.with_suffix('.new')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2))
    tmp.replace(path)
def status(stage,**data):
    atomic(N/'upgrade-status.json',dict(stage=stage,time=time.time(),**data))
    print(stage,data,flush=True)
def active(path):
    try:return path.resolve(strict=True)
    except FileNotFoundError:return None
def args(pid):
    try:return (Path('/proc')/str(pid)/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    except (FileNotFoundError,ProcessLookupError):return []
def parentof(pid):
    f=Path('/proc')/str(pid)/'status'
    try:return int(next(x.split()[1] for x in f.read_text().splitlines() if x.startswith('PPid:')))
    except (FileNotFoundError,ProcessLookupError):return None
def worker():
    st=read(O/Q/'status.json')
    need(st['stage']=='aime_online' and st['state']=='running' and st['fingerprint']==SCHEDULE,'original stage not current')
    pid=st['pid']; tail=args(pid)
    need(tail[1:]==['-u','priority_queue.py','run'] or tail[1:]==['-u',str(O/Q/'priority_queue.py'),'run'],'unexpected old supervisor command')
    need(active(Path('/proc')/str(pid)/'cwd')==O/Q,'unexpected old supervisor directory')
    pids=[p.parent.name for p in Path('/proc').glob('[0-9]*/cmdline')
          if args(p.parent.name)[1:]==['-u',str(O/'run_study.py'),'child','aime_online'] and parentof(p.parent.name)==pid]
    need(len(pids)==1,'expected one old child')
    return pid,int(pids[0])
def wait_saved(pid,kid):
    def found():
        return {str(p) for role in ('results','sources','controls') for p in (O/role).glob('*.json.gz')}
    old=found()
    start=read(O/'activity.json')
    status('waiting_for_current_request',activity=start,old_child=kid)
    while not found()-old:
        need(worker()==(pid,kid),'worker changed before checkpoint')
        time.sleep(.12)
    os.kill(kid,signal.SIGSTOP)
    try:os.kill(pid,signal.SIGSTOP)
    except BaseException:
        os.kill(kid,signal.SIGCONT)
        raise
    return sorted(found()-old)
def cmd(argv,cwd=N,env=None):
    subprocess.run([py,*map(str,argv)],cwd=cwd,env=env,check=True)
def get_env():
    return os.environ|read(N.parent/'gpu_environment.json')|{'URP_FOLLOWUP_LIBRARY':str(N.parent/'offline-boundary-timing-1127'/'source'/'src')}
def files(root):return {p.relative_to(root).as_posix():p for role in ('sources','results','controls') for p in (root/role).glob('*.json.gz')}
def record(p):
    with gzip.open(p,'rt') as f:r=json.load(f)
    sig=r.pop('record_digest')
    need(sig==digest(r) and p.name==digest(r['key'])+'.json.gz','bad measurement digest: '+p.name)
    return r|{'record_digest':sig}
def admit():
    initial=read(O/'protocol.json')
    need(initial['fingerprint']==OLD==digest(initial['plan']),'original plan changed')
    idx={}; skip=[]
    reports=N/'audit'
    cmd([N/'audit_aime.py',O,reports,'--scope','current'],env=get_env())
    with (reports/'current.csv').open(encoding='utf-8-sig') as f:
        audit={r['record_digest']:r for r in csv.DictReader(f)}
    saved=files(O)
    need(not files(O/Q),'unexpected recorded receiver-ON phase before first phase')
    failed_sources=set()
    good_sources=set()
    for name,p in saved.items():
        if not name.startswith('results/'):continue
        r=record(p); c=audit[r['record_digest']]
        if c['disposition']=='keep_delivery':good_sources.add(r['source_ref'])
        elif c['disposition']=='retry_technical' and not r['delivered']:
            if not r['prefix_prepared']:failed_sources.add(r['source_ref'])
            skip.append(name)
        else:
            need(c['disposition'].startswith('genuine_') and not r['delivered'],'unresolved or altered previously delivered case: '+str(c))
    need(not good_sources.intersection(failed_sources),'partially accepted donor requires per-cut repair')
    for name,p in saved.items():
        r=record(p)
        need(r['protocol']==OLD,'unexpected prior raw protocol')
        if name in skip or (name.startswith('sources/') and r['record_digest'] in failed_sources):continue
        if name.startswith(('sources/','controls/')):
            stages=r['stages']
            for st in stages:
                from audit_aime import check_stage
                check_stage(st,{'id':r['key'][1]},st['model'])
        dest=N/name; dest.parent.mkdir(exist_ok=True)
        if not dest.exists():os.link(p,dest)
        need(sha(dest)==sha(p),'changed admitted bytes')
        idx[name]=dict(protocol=OLD,digest=r['record_digest'],sha256=sha(p))
    obj=dict(prior_protocol=OLD,prior_queue=SCHEDULE,records=idx,retry_technical=skip)
    atomic(N/'admitted.json',obj)
    return obj
def verify_files():
    wanted=read(N/'upstream-files.json')
    for name,sig in wanted.items():need(sha(O/name)==sig,'older school source differs: '+name)
    for name,sig in read(N/'release-files.json').items():
        need(sha(N/name)==sig,'uploaded release differs: '+name)
    for root,sha0 in ((O,OLD),(O/Q,SCHEDULE)):
        plan=read(root/'protocol.json');need(plan['fingerprint']==sha0==digest(plan['plan']),'old protocol mismatch')
    cp=O/Q/'saved-judge'
    need(read(cp/'checkpoint.json')['records']==1833 and (cp/'completed-sha256.json').exists(),'unexpected judge checkpoint')
    dst=N/Q/'saved-judge'
    if not dst.exists():dst.symlink_to(cp,target_is_directory=True)
    need(dst.resolve()==cp,'wrong judge snapshot')
    if not (N/'settings.json').exists():shutil.copyfile(O/'settings.json',N/'settings.json')
    need(sha(N/'settings.json')==sha(O/'settings.json'),'different settings')
def launch():
    state=(N/Q/'status.json')
    if state.exists() and read(state)['state']=='running' and args(read(state)['pid']):return read(state)['pid']
    env=get_env()
    with (N/Q/'queue.log').open('a') as f:
        p=subprocess.Popen([py,'-u','priority_queue.py','run'],cwd=N/Q,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    return p.pid
def prepare(run):
    verify_files()
    cmd(['-c',"import run_study,sys; from measurement.exposure import exposure_audit as e; assert e('The answer is 468.',468,'integer')['gold_selection_candidate']; print('checked',run_study.ON_STEPS)"],env=get_env())
    if not run:
        print('preflight passed',flush=True);return
    if (N/'supersedes.json').exists():
        status('already_handed_over',supervisor=launch()); return
    pid,kid=worker()
    added=wait_saved(pid,kid)
    retired=False
    try:
        status('checking_saved_records',newly_saved=added)
        manifest=admit()
        cmd(['-c',"import run_study; print(run_study.preregister())"],env=get_env())
        cmd(['priority_queue.py','prepare'],cwd=N/Q,env=get_env())
        fresh=read(N/'protocol.json');nextq=read(N/Q/'protocol.json')
        legacy=read(O/'protocol.json')['plan']
        for k in legacy:
            if k!='files':need(legacy[k]==fresh['plan'][k],'experiment design changed: '+k)
        original=read(O/Q/'protocol.json')['plan']
        for k in original:
            if k not in ('files','first_four_protocol'):need(original[k]==nextq['plan'][k],'queue design changed: '+k)
        for rel,detail in manifest['records'].items():
            need(sha(N/rel)==detail['sha256']==sha(O/rel),'record changed at handover')
        info=dict(original=str(O),active=str(N),prior_protocol=OLD,new_protocol=fresh['fingerprint'],queue=nextq['fingerprint'],
                  admitted=len(manifest['records']),preserved_judge_records=1833,newly_saved=added,
                  technical_retry=manifest['retry_technical'],seed=17,at=time.time())
        # The old workers are still suspended and all immutable measurements have been checked.
        for target in (kid,pid):
            os.kill(target,signal.SIGTERM);os.kill(target,signal.SIGCONT)
        retired=True
        for _ in range(250):
            if not args(pid) and not args(kid):break
            time.sleep(.1)
        need(not args(pid) and not args(kid),'old reservation did not release')
        atomic(N/'supersedes.json',info)
        supervisor=launch()
        atomic(O/'active-experiment-v7.json',info|{'supervisor':supervisor})
        status('replacement_launched',supervisor=supervisor,**info)
    except BaseException:
        if not retired:
            for target in (pid,kid):
                if args(target):os.kill(target,signal.SIGCONT)
        raise
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('check','start'))
    parsed=parser.parse_args()
    with LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:prepare(parsed.action=='start')
        except BaseException as e:
            import traceback
            status('error',message=str(e),trace=traceback.format_exc())
            raise


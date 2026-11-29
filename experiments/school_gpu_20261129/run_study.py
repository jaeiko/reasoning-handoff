"""Entry point for a resumable, serialized school GPU research queue."""
import argparse
import csv
import fcntl
import os
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
PROJECT=Path('/home/work/urp-trade-off')
BASE=PROJECT/'reasoning-handoff'/'runs'
MAIN=BASE/'main_finishable_e6bf3f1_v6'
ARCHIVE=BASE/'transition_reuse_a_8fbd2d07cf6d_seed17'
LEGACY=HERE.parent/'offline-boundary-timing-1127'/'source'
sys.path.insert(0, os.environ.get('URP_FOLLOWUP_LIBRARY',str(LEGACY/'src')))

from handoff.core import atomic_json, digest, read_json
from diagnostics import csv_write, diagnose_live
from study import COUNTS, JUDGE_PIN, MODEL_KEYS, PHASES, PIN, Study, load_models, now, plans, receiver_slots, require

ON_STEPS = ()  # The school GPU runs immediate answers at step boundaries.


def diagnostic_command(check):
    judge=Path(read_json(HERE/'settings.json')['judge_checkout'])
    head=subprocess.check_output(['git','-C',str(judge),'rev-parse','HEAD'],text=True).strip()
    require(head==JUDGE_PIN,'wrong frozen judge checkout for diagnostic')
    return subprocess.run([sys.executable,str(HERE/'diagnostic_replay.py'),str(MAIN),str(HERE/'diagnostic-intervention'),
                           *(['--check'] if check else [])],cwd=judge,
                          env=os.environ|{'PYTHONPATH':str(judge/'src')},check=True)


def setup():
    data,cfg,plan=plans(ARCHIVE,HERE,ON_STEPS)
    plan['judge_checkout']=read_json(HERE/'settings.json')['judge_checkout']
    plan['primary_complete_records']=len(read_json(MAIN/'protocol.json')['cases'])
    require(plan['primary_complete_records']==3276,'wrong predecessor')
    head=subprocess.check_output(['git','-C',str(LEGACY),'rev-parse','HEAD'],text=True).strip()
    require(head==PIN,'wrong legacy protocol checkout')
    return data,cfg,plan,digest(plan)


def preregister():
    data,cfg,plan,signature=setup()
    required={ds:COUNTS[ds] for ds in data}
    for ds,items in data.items():
        for item in items:
            for who in MODEL_KEYS:
                # Verify the exact legacy donor before tying any historical measurement or comparator to it.
                from handoff import controlled as ctl
                c=ctl.baseline(item,17,who)
                r=read_json(ARCHIVE/ds/'records'/(digest(c)+'.json'))
                require(r['condition']==c and r['record_digest']==digest({k:v for k,v in r.items() if k!='record_digest'}),
                        'legacy source failed verification')
                for pct in (25,50,75,100):
                    for mode in ('tag_only','stop_instruction'):
                        b=ctl.case(item,17,'offline_trace',MODEL_KEYS[1-MODEL_KEYS.index(who)],0,who,pct/100)|{'answer_transition':mode}
                        require((ARCHIVE/ds/'records'/(digest(b)+'.json')).is_file(),'missing historical paired arm')
    diagnostic_command(check=True)
    path=HERE/'protocol.json'
    if path.exists():
        require(read_json(path)==dict(plan=plan,fingerprint=signature),'existing preregistration differs')
    else:atomic_json(path,dict(plan=plan,fingerprint=signature))
    return dict(fingerprint=signature,cohorts=required,seed=17,controls='paired',step_on=ON_STEPS,
                planned_receiver_slots=[receiver_slots(phase,required,ON_STEPS) for phase in PHASES])


def state(status,**more):
    atomic_json(HERE/'status.json',dict(state=status,at=now(),pid=os.getpid(),order=PHASES,**more))


def comparisons(root=HERE):
    paired=defaultdict(dict)
    for phase in PHASES:
        path=root/'stages'/phase/'paired-results.csv'
        if not path.exists():continue
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                key=(r['dataset'],r['item'],r['seed'],r['provider'],r['receiver'],r['method'],r['level'])
                require(r['arm'] not in paired[key],'duplicate mode in same question/seed')
                paired[key][r['arm']]=r
    rows=[]
    for key,arms in paired.items():
        if 'on' not in arms:continue
        for arm in ('off_A','off_B'):
            if arm not in arms:continue
            a,b=arms[arm],arms['on']
            require(a['source_ref']==b['source_ref'],'ON/OFF source mismatch')
            require(all(a[k]==b[k] for k in ('solo_full_raw','provider_solo_full_raw','solo_full_origin')),
                    'ON/OFF comparison has different full-solo references')
            rows.append(dict(dataset=key[0],item=key[1],seed=key[2],provider=key[3],receiver=key[4],method=key[5],
                cut=key[6],off_condition=arm,source_ref=a['source_ref'],
                off_delivered=a['delivered'],on_delivered=b['delivered'],off_correct=a['correct'],on_correct=b['correct'],
                off_answer=a['predicted'],on_answer=b['predicted'],solo_off_correct=a['solo_off_correct'],solo_off_transition=a['solo_off_transition'],
                solo_full_correct=b['solo_full_correct'],solo_full_raw=b['solo_full_raw'],
                provider_solo_full_correct=b['provider_solo_full_correct'],provider_solo_full_raw=b['provider_solo_full_raw'],
                provider_solo_off_correct=a['provider_solo_off_correct'],off_seconds=a['seconds'],on_seconds=b['seconds'],
                off_tokens=a['tokens'],on_tokens=b['tokens'],off_status=a['status'],on_status=b['status'],
                off_record=a['raw_file'],on_record=b['raw_file']))
    csv_write(root/'same-prefix-off-on.csv',rows)


def child(phase):
    _,_,_,expected=setup()
    protocol=read_json(HERE/'protocol.json')
    require(protocol['fingerprint']==expected==digest(protocol['plan']),'protocol drift')
    data,cfg,_,_=setup()
    models=load_models(ARCHIVE,cfg)
    try:
        s=Study(HERE,ARCHIVE,data,cfg,expected,ON_STEPS,models)
        try:
            s.phase(phase)
        except Exception as error:
            folder=HERE/'stages'/phase
            folder.mkdir(parents=True,exist_ok=True)
            progress=read_json(folder/'status.json') if (folder/'status.json').is_file() else {}
            atomic_json(folder/'status.json',progress|dict(state='failed',finished=False,error=str(error),at=now()))
            raise
    finally:
        for m in models.values():m.close()


def wait_and_run():
    saved=read_json(HERE/'protocol.json')
    require(saved['fingerprint']==setup()[-1],'queued code or inputs changed')
    with (HERE/'worker.lock').open('a') as single:
        fcntl.flock(single,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            last=diagnose_live(MAIN,HERE)
            if (MAIN/'complete.json').exists():break
            state('waiting_for_judge',audited_cross=last,predecessor=str(MAIN),
                  next_stage=PHASES[0],fingerprint=saved['fingerprint'])
            time.sleep(45)
        require(read_json(MAIN/'complete.json')['records']==saved['plan']['primary_complete_records'],'bad completion count')
        with (BASE/'.controlled-pilot.lock').open('a') as shared:
            state('waiting_for_gpu_lock')
            fcntl.flock(shared,fcntl.LOCK_EX)
            for phase in PHASES:
                done=HERE/'stages'/phase/'status.json'
                if not (done.exists() and read_json(done).get('finished')):
                    for attempt in range(1,4):
                        state('running',stage=phase,worker_attempt=attempt)
                        with (HERE/(phase+'.log')).open('a') as log:
                            proc=subprocess.run([sys.executable,'-u',str(HERE/'run_study.py'),'child',phase],
                                                stdout=log,stderr=subprocess.STDOUT)
                        if proc.returncode==0:break
                        state('retry_pending',stage=phase,worker_attempt=attempt,returncode=proc.returncode)
                        if attempt==3:raise RuntimeError('GPU stage failed after three checkpointed attempts: '+phase)
                        time.sleep(30)
                require(read_json(done)['finished'],'stage did not produce a complete report')
                if phase=='aime_online' and not (HERE/'diagnostic-intervention'/'comparison.csv').exists():
                    state('checking_remainder_example',stage=phase)
                    for attempt in range(1,4):
                        try:
                            diagnostic_command(check=False)
                            break
                        except subprocess.CalledProcessError as exc:
                            atomic_json(HERE/'diagnostic-intervention'/'status.json',
                                        dict(state='diagnostic_error',attempt=attempt,returncode=exc.returncode,at=now()))
                            if attempt<3:time.sleep(30)
                comparisons()
        diagnose_live(MAIN,HERE)
        diagnostic=HERE/'diagnostic-intervention'/'comparison.csv'
        state('completed' if diagnostic.is_file() else 'completed_with_diagnostic_error',
              completed_stages=list(PHASES),remainder_comparison_available=diagnostic.is_file())


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['prepare','wait','child','audit'])
    a.add_argument('phase',nargs='?',choices=PHASES)
    args=a.parse_args()
    if args.action=='prepare':print(preregister(),flush=True)
    elif args.action=='audit':print('observed',diagnose_live(MAIN,HERE))
    elif args.action=='child':child(args.phase)
    else:
        try:wait_and_run()
        except BaseException as error:
            if not isinstance(error,BlockingIOError):
                state('error',error=str(error),detail=traceback.format_exc())
            raise

"""School GPU queue: four original OFF phases, two ON phases, then the saved judge."""
import argparse
import fcntl
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from checkpoint import atomic, capture, check, digest, fingerprint, finish_pause, now, read, verify
from continue_saved import FIXED, ROOT, STEPS, base, execute

ORIGINAL = None  # Each generation binds its own frozen code and admitted records.
ORDER = (*base.PHASES,FIXED,STEPS,'resume_judge')
COUNTS = (360,1600,840,2600,1400,2000)
SAVED = ROOT/'saved-judge'
JUDGE_COMMAND = [sys.executable,'-u','-m','handoff.finishable_study']
JUDGE = Path(base.read_json(base.HERE/'settings.json')['judge_checkout']) if (base.HERE/'settings.json').exists() else None

def exact_processes(tail):
    found=[]
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            argv=f.read_bytes().split(bytes(1))[:-1]
        except (OSError,PermissionError):
            continue
        if argv[1:]==[x.encode() for x in tail]:
            found.append(int(f.parent.name))
    return found

def stop_verified(pid,tail):
    if pid in exact_processes(tail):
        os.kill(pid,signal.SIGTERM)
    for _ in range(300):
        if pid not in exact_processes(tail):
            return
        time.sleep(.1)
    raise RuntimeError('process still holds the old reservation')

def plan():
    _,_,previous,previous_hash=base.setup()
    check(read(base.HERE/'protocol.json')==dict(plan=previous,fingerprint=previous_hash),
          'original four experiments changed')
    judge=read(base.MAIN/'protocol.json')
    check(judge['fingerprint']==digest({k:v for k,v in judge.items() if k!='fingerprint'})
          and judge['commit']==base.JUDGE_PIN and len(judge['cases'])==3276,'unexpected judge run')
    check(subprocess.check_output(['git','-C',str(JUDGE),'rev-parse','HEAD'],text=True).strip()==base.JUDGE_PIN,
          'wrong judge checkout')
    check(tuple(base.receiver_slots(p,base.COUNTS,()) for p in base.PHASES)==COUNTS[:4],'first four stages changed')
    p=dict(order=list(ORDER),receiver_slots=list(COUNTS),first_four_protocol=previous_hash,
           receiver_continuation_after_step=4, datasets=base.COUNTS,seed=17,
           directions=['qwen3_4b->qwen3_8b','qwen3_8b->qwen3_4b'],steps_on=list(range(1,11)),
           original_provider_prompts=['ordinary','ordinary','ordinary','ten_steps'],
           additional_conditions={'fixed_receiver_on':['online','offline'],'steps_receiver_on':list(range(1,11))},
           source='same committed text and boundary timing as the corresponding earlier immediate-answer experiment',
           judge_protocol=judge['fingerprint'],resume_directory=str(base.MAIN),resume_commit=base.JUDGE_PIN,
           files={n:fingerprint(ROOT/n) for n in ('continue_saved.py','checkpoint.py','priority_queue.py','judge_entry.py')})
    return dict(plan=p,fingerprint=digest(p))

def state(label,**fields):
    value=dict(state=label,pid=os.getpid(),at=now(),order=list(ORDER),
               predecessor=str(base.MAIN),fingerprint=read(ROOT/'protocol.json')['fingerprint'],**fields)
    atomic(ROOT/'status.json',value)
    atomic(base.HERE/'status.json',value)

def pause_at_boundary():
    if (SAVED/'checkpoint.json').exists():
        verify(base.MAIN,SAVED)
        finish_pause(base.MAIN,SAVED)
        return
    tail=JUDGE_COMMAND[1:]+['run',str(base.MAIN)]
    pids=exact_processes(tail)
    if pids:
        check(len(pids)==1,'more than one main judge worker')
        pid=pids[0]
        opening=read(base.MAIN/'progress.json')
        case_path=base.MAIN/'records'/(digest(opening['case'])+'.json')
        state('finishing_current_judge_case',selected_case=opening,judge_pid=pid)
        while not case_path.is_file():
            check(pid in exact_processes(tail),'judge exited before saving selected case')
            time.sleep(.2)
        stop_verified(pid,tail)
        check(case_path.is_file(),'boundary result missing')
    else:
        check((ROOT/'activation.json').exists(),'no active judge and no authorization checkpoint')
    with (base.BASE/'.controlled-pilot.lock').open('a') as gpu:
        fcntl.flock(gpu,fcntl.LOCK_EX)
        state('saving_judge_checkpoint')
        capture(base.MAIN,SAVED)
        verify(base.MAIN,SAVED)

def retire_previous():
    old=read(base.HERE/'status.json') if (base.HERE/'status.json').exists() else {}
    old_tail=['-u',str(base.HERE/'run_study.py'),'wait']
    matches=exact_processes(old_tail)
    if matches:
        check(len(matches)==1 and old.get('pid')==matches[0] and old.get('state')=='waiting_for_judge'
              and old.get('fingerprint')==ORIGINAL,'unexpected previous supervisor')
        snap=ROOT/'old-queue-status.json'
        if not snap.exists():
            shutil.copy2(base.HERE/'status.json',snap)
        stop_verified(matches[0],old_tail)

def retry(argv,stage,cwd,env):
    for attempt in (1,2,3):
        state('running',stage=stage,attempt=attempt)
        with (ROOT/(stage+'.log')).open('a') as log:
            result=subprocess.run(argv,cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode==0:
            return
        state('retry_pending',stage=stage,attempt=attempt,exit=result.returncode)
        if attempt<3:
            time.sleep(30)
    raise RuntimeError('failed after three attempts: '+stage)

def run():
    expected=plan()
    check(expected==read(ROOT/'protocol.json'),'reservation fingerprint changed')
    with (ROOT/'priority.lock').open('a') as exclusive:
        fcntl.flock(exclusive,fcntl.LOCK_EX|fcntl.LOCK_NB)
        retire_previous()
        with (base.HERE/'worker.lock').open('a') as worker:
            fcntl.flock(worker,fcntl.LOCK_EX)
            if not (ROOT/'activation.json').exists():
                atomic(ROOT/'activation.json',dict(at=now(),previous=read(base.HERE/'admitted.json')['prior_protocol'],new=expected['fingerprint']))
            (base.HERE/'supervisor.pid').write_text(str(os.getpid())+'\n')
            pause_at_boundary()
            baseline=verify(base.MAIN,SAVED)
            base.diagnose_live(base.MAIN,base.HERE)
            env=os.environ|read(base.HERE.parent/'gpu_environment.json')
            env['PYTHONPATH']=str(base.LEGACY/'src')
            env['URP_FOLLOWUP_LIBRARY']=env['PYTHONPATH']
            with (base.BASE/'.controlled-pilot.lock').open('a') as gpu:
                fcntl.flock(gpu,fcntl.LOCK_EX)
                for phase,n in zip(ORDER[:-1],COUNTS):
                    original=phase in base.PHASES
                    folder=base.HERE if original else ROOT
                    status=folder/'stages'/phase/'status.json'
                    if not (status.is_file() and read(status).get('finished')):
                        argv=([sys.executable,'-u',str(base.HERE/'run_study.py'),'child',phase] if original else
                              [sys.executable,'-u',str(ROOT/'priority_queue.py'),'continue',phase])
                        retry(argv,phase,folder,env)
                    if not read(status)['finished'] or read(status)['rows']!=n:
                        state('incomplete',stage=phase,coverage=str(status))
                        raise RuntimeError('Incomplete coverage: '+phase)
                    if phase=='aime_online' and not (base.HERE/'diagnostic-intervention'/'comparison.csv').is_file():
                        for i in range(3):
                            try:
                                base.diagnostic_command(False)
                                break
                            except subprocess.CalledProcessError as exc:
                                atomic(ROOT/'diagnostic-status.json',dict(at=now(),attempt=i+1,code=exc.returncode))
                    if original:
                        base.comparisons()
            # The native judge obtains the shared GPU lock itself.
            verify(base.MAIN,SAVED)
            judge_env=env|{'PYTHONPATH':str(JUDGE/'src')}
            if not (base.MAIN/'complete.json').exists():
                retry([sys.executable,'-u',str(ROOT/'judge_entry.py'),'run',str(base.MAIN)],'resume_judge',JUDGE,judge_env)
            check(read(base.MAIN/'complete.json')['records']==3276,'judge did not finish all conditions')
            retry(JUDGE_COMMAND+['audit',str(base.MAIN)],'verify_resumed_judge',JUDGE,judge_env)
            check(read(base.MAIN/'audit.json')['records']==3276,'judge audit incomplete')
            verify(base.MAIN,SAVED)
            base.diagnose_live(base.MAIN,base.HERE)
            state('completed',preserved_results=baseline['records'],completed=list(ORDER))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run','continue'])
    parser.add_argument('phase',nargs='?',choices=[FIXED,STEPS])
    args=parser.parse_args()
    if args.action=='prepare':
        prereg=plan()
        p=ROOT/'protocol.json'
        if p.exists():
            check(read(p)==prereg,'existing approved reservation differs')
        else:
            atomic(p,prereg)
        print(prereg['fingerprint'],ORDER,COUNTS,flush=True)
    elif args.action=='continue':
        p=plan()
        check(read(ROOT/'protocol.json')==p and args.phase, 'invalid extension')
        execute(args.phase,p['fingerprint'])
    else:
        try:
            run()
        except BlockingIOError:
            raise
        except BaseException as exc:
            atomic(ROOT/'last-error.json',dict(at=now(),error=str(exc),stack=traceback.format_exc()))
            raise

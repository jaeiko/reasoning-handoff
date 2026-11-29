"""Preserve the frozen judge run and verify completed records before and after deferral."""
import datetime as dt
import hashlib
import json
import os
import tarfile
import time
from collections import Counter
from pathlib import Path

def read(p):
    return json.loads(p.read_bytes())

def digest(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True).encode()).hexdigest()

def fingerprint(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()

def atomic(path,data):
    temp=path.with_suffix('.tmp')
    with temp.open('w',encoding='utf8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp,path)

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def check(cond,message):
    if not cond:
        raise ValueError(message)

def capture(main,dest):
    dest.mkdir(exist_ok=True)
    receipt=dest/'checkpoint.json'
    if receipt.exists():
        verify(main,dest)
        return read(receipt)
    plan=read(main/'protocol.json')
    allowed={digest(c) for c in plan['cases']}
    records={}
    kinds=Counter()
    for path in sorted((main/'records').glob('*.json')):
        r=read(path)
        sig=r.pop('record_digest')
        check(path.stem in allowed and digest(r['condition'])==path.stem and
              r['protocol']==plan['fingerprint'] and sig==digest(r),'invalid frozen record: '+path.name)
        records[path.name]=fingerprint(path)
        kinds[r['condition']['kind']]+=1
    archive=dest/'judge-at-pause.tar.gz'
    temp=dest/'judge-at-pause.tar.gz.part'
    with tarfile.open(temp,'w:gz',compresslevel=1) as bundle:
        for name in ('records','attempts','inputs','protocol.json','environment','environment.json',
                     'progress.json','heartbeat.json','events.jsonl','complete.json'):
            if (main/name).exists():
                bundle.add(main/name,arcname=name)
    checked={}
    with tarfile.open(temp,'r|gz') as bundle:
        for entry in bundle:
            if entry.isfile() and entry.name.startswith('records/'):
                checked[Path(entry.name).name]=hashlib.sha256(bundle.extractfile(entry).read()).hexdigest()
    check(checked==records,'backup did not preserve every saved result')
    os.replace(temp,archive)
    index=dest/'completed-sha256.json'
    atomic(index,records)
    attempts=[p for p in (main/'attempts').glob('*.json') if p.name not in records]
    # The native journal scores an unfinished attempt as a failure upon recovery.
    # Isolate only a new attempt opened after the selected, completed checkpoint, so it can run normally on resume.
    progress=read(main/'progress.json')
    check(len(attempts)<=1,'more than one unfinished case at boundary')
    pending={}
    for path in attempts:
        attempt=read(path)
        check(attempt['condition']==progress['case'] and attempt['protocol']==plan['fingerprint'] and
              path.stem==digest(attempt['condition']) and path.stem in allowed,
              'unexpected unfinished condition during deferral')
        pending[path.name]=fingerprint(path)
    snapshot=dict(at=now(),protocol=plan['fingerprint'],directory=str(main),archive=str(archive),
                  archive_sha256=fingerprint(archive),completed_index_sha256=fingerprint(index),
                  records=len(records),by_kind=dict(kinds),remaining_cross=sum(c['kind']=='cross' for c in plan['cases'])-kinds['cross'],
                  pending=pending,progress=progress)
    atomic(receipt,snapshot)
    finish_pause(main,dest)
    return snapshot

def finish_pause(main,dest):
    snap=read(dest/'checkpoint.json')
    for name,sha in snap['pending'].items():
        old=main/'attempts'/name
        moved=dest/('deferred-'+name)
        if not moved.exists():
            check(not (main/'records'/name).exists() and fingerprint(old)==sha,'active attempt changed')
            os.replace(old,moved)
        check(fingerprint(moved)==sha,'saved partial attempt changed')

def verify(main,dest):
    snap=read(dest/'checkpoint.json')
    check(read(main/'protocol.json')['fingerprint']==snap['protocol'],'judge protocol changed')
    index=dest/'completed-sha256.json'
    check(fingerprint(index)==snap['completed_index_sha256'],'saved index changed')
    for name,h in read(index).items():
        check(fingerprint(main/'records'/name)==h,'saved judge output changed: '+name)
    return snap

"""Re-read the actual AIME model inputs. Does not load model weights or change measurements."""
import csv
import gzip
import json
import os
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

HERE=Path(__file__).resolve().parent
ARCHIVE=Path('/home/work/urp-trade-off/reasoning-handoff/runs/transition_reuse_a_8fbd2d07cf6d_seed17/aime2025')
LEGACY=HERE.parent/'offline-boundary-timing-1127'/'source'
if (HERE.parent/'gpu_environment.json').is_file():
    os.environ.update(json.loads((HERE.parent/'gpu_environment.json').read_text()))
sys.path.insert(0,os.environ.get('URP_FOLLOWUP_LIBRARY',str(LEGACY/'src')))
from handoff import controlled as ctl
from handoff.core import MODELS, digest, make_prompt, question_prompt
from handoff.runner import case_seed
from measurement.exposure import exposure_audit
from measurement.cuts import cut_trace
from measurement.prefix_budget import NoUsablePrefixError

def read(path,*,verify=False):
    with (gzip.open(path,'rt',encoding='utf8') if path.suffix=='.gz' else path.open(encoding='utf8')) as f:
        obj=json.load(f)
    if verify and obj['record_digest']!=digest({k:v for k,v in obj.items() if k!='record_digest'}):
        raise RuntimeError('Raw record changed '+str(path))
    return obj

@lru_cache(None)
def tokenizer(key):
    from transformers import AutoTokenizer
    spec=MODELS[key]
    return AutoTokenizer.from_pretrained(spec.repo,revision=spec.revision,trust_remote_code=False,local_files_only=True)

def check_stage(stage,item,model):
    g=stage['generation']
    tok=tokenizer(model)
    if (stage['model']!=model or stage['prompt_digest']!=digest(stage['prompt'])
            or stage['seed']!=case_seed(17,item['id'],model)
            or type(g['input_tokens']) is not int or type(g['output_tokens']) is not int
            or g['input_tokens']!=len(tok.encode(stage['prompt'],add_special_tokens=False))
            or g['output_tokens']!=len(g['ids']) or g['output_tokens']>stage['budget']
            or tok.decode(g['ids'],skip_special_tokens=False)!=g['raw_text']):
        raise RuntimeError('Invalid original request or token accounting '+item['id']+' '+model)

def flag(prefix,item,version):
    return exposure_audit(prefix,item['answer'],item['kind'],version=version)

def marker(x):return bool(x['gold_surface_match']),bool(x['gold_selection_candidate'])

def audit_candidate(scope,r,cond,item,stage,source,source_trace,cut,error,oldversion):
    method=cond['kind']
    provider,receiver=cond['provider'],cond['receiver']
    level=cond.get('donor_budget') if method=='online' else round(cond['ratio']*100)
    prefix=r.get('transferred_text') if scope=='archive' else r.get('prefix_text')
    arm=cond['answer_transition']
    result=dict(scope=scope,item=item['id'],seed=cond['seed'],provider=provider,receiver=receiver,
                method=method,level=level,arm=arm,original_status=r['status'],reason='',
                prior_version='',prior_surface='',v6_surface='',v7_surface='',prior_selection='',
                v7_selection='',surface_changed='',selection_changed='',v6_surface_changed='',
                v7_evidence='',source_end='',correct='',record_digest=r['record_digest'])
    if source_trace:
        result['source_end']=source_trace.get('termination','')
    if stage:
        check_stage(stage,item,receiver)
        supplied=ctl.receiver_prefix({'kind':'online','receiver_budget':0,'answer_transition':arm},prefix) if prefix else ''
        expected=make_prompt(tokenizer(receiver),MODELS[receiver],question_prompt(item,3),False,supplied or None)
        if not prefix or expected!=stage['prompt']:
            result.update(disposition='integrity_error_delivered',reason='recorded text differs from receiver input')
            return result
        n=cut.get('tokens',cut.get('n'))
        ids=source_trace['ids'] if source_trace else []
        if (not n or not ids or n>len(ids) or cut.get('token_ids',ids[:n])!=ids[:n] or
                not source_trace['text'].startswith(prefix) or tokenizer(provider).decode(ids[:n],skip_special_tokens=False)!=prefix or
                (method=='offline_trace' and n>int(len(ids)*cond['ratio']))):
            result.update(disposition='integrity_error_delivered',reason='actual prefix differs from original tokens')
            return result
        prior=flag(prefix,item,oldversion)
        v6=prior if oldversion==6 else flag(prefix,item,6)
        v7=flag(prefix,item,7)
        old_s,old_c=marker(prior)
        ns,nc=marker(v7)
        saved=r.get('exposure') or {}
        if saved and marker(saved)!=marker(prior):
            raise RuntimeError('Saved version/label mismatch '+item['id']+' '+str(oldversion))
        evidence=next((e for e in v7['evidence'] if e['strength']=='selection_candidate'),None)
        if not evidence and marker(v6)[0]!=ns: evidence=next(iter(v7['evidence']),None)
        context=' '.join(prefix[max(0,evidence['start_char']-45):evidence['end_char']+24].split()) if evidence else ''
        result.update(disposition='keep_delivery',prior_version=oldversion,prior_surface=old_s,v6_surface=marker(v6)[0],
                      v7_surface=ns,prior_selection=old_c,v7_selection=nc,prior_saved=bool(saved),
                      surface_changed=old_s!=ns,selection_changed=old_c!=nc,v6_surface_changed=marker(v6)[0]!=ns,
                      v7_evidence=context,correct=bool((r.get('evaluation') or {}).get('correct')) if scope=='archive' else r['correct'])
    else:
        why=error or ''
        if (method=='offline_trace' and source_trace and not source_trace.get('natural_close')
                and source_trace.get('termination') in ('full_limit','model_context_limit','length','thinking_budget','forced_limit','budget')
                and source and (source.get('status')=='quality_failure' or 'full_thinking_limit' in str(source.get('quality_flags',[])))):
            disposition='genuine_incomplete_source'
        elif method=='offline_trace' and source and source.get('status')=='quality_failure' and any('full_thinking_limit' in f for f in source.get('quality_flags',[])) and (not source_trace or not source_trace.get('natural_close')):
            disposition='genuine_incomplete_source'
        elif source_trace and source_trace.get('ids') and (method=='online' or source_trace.get('natural_close')):
            try:
                cut_trace(source_trace['ids'],tokenizer(provider),1.0 if method=='online' else cond['ratio'],
                          'token' if method=='online' else 'sentence_budget')
            except NoUsablePrefixError:
                disposition='genuine_no_usable_prefix'
            else:
                disposition='inspect_receiver_limit' if '문맥' in why or '예약 공간' in why else 'retry_technical'
        elif any(x in why for x in ('invalid_thought_control_marker','EOS','문맥 한도','예약 공간','풀이가 비었')):
            disposition='genuine_no_usable_prefix'
        else:
            disposition='review_missing_provenance'
        result.update(disposition=disposition,reason=why)
    return result

def archived(archive,items):
    plan=read(archive/'protocol.json')
    if digest({k:v for k,v in plan.items() if k!='fingerprint'})!=plan['fingerprint']:
        raise RuntimeError('Archive protocol hash differs')
    @lru_cache(maxsize=6)
    def source_for(key):
        return read(archive/'records'/(key+'.json'),verify=True)
    for c in plan['cases']:
        if c['kind'] not in ('online','offline_trace'):continue
        p=archive/'records'/(digest(c)+'.json')
        row=read(p,verify=True)
        if row['condition']!=c or row['protocol']!=plan['fingerprint'] or c['seed']!=17:
            raise RuntimeError('Archive condition mismatch')
        st=next((x for x in row['stages'] if x['name']=='receiver_solve'),None)
        ref=row.get('source_reference')
        source=source_for(digest(ref['condition'])) if ref else row
        if ref and source['record_digest']!=ref['record_digest']:raise RuntimeError('Source reference changed')
        trace=source.get('receiver_thought') if ref else row.get('donor_thought')
        err=(row.get('error') or {}).get('message','')
        yield audit_candidate('archive',row,c,items[c['item_id']],st,source,trace,row.get('prefix') or {},err,
                              (row.get('exposure') or {}).get('detector_version',2))

def current(root,items):
    for path in sorted((root/'results').glob('*.json.gz')):
        row=read(path,verify=True)
        if row['dataset']!='aime2025' or row['method'] not in ('online','offline'):continue
        meth=row['method']; level=row['level']
        k=(meth,row['item'],17,row['provider'],level if meth=='online' else 'full')
        source=read(root/'sources'/(digest(k)+'.json.gz'),verify=True)
        if source['record_digest']!=row['source_ref']:raise RuntimeError('Current source link mismatch')
        raw=(source['stages'][0]['generation'] if source['stages'] else {})
        input_ids=raw.get('ids',[])
        tok=tokenizer(row['provider'])
        if meth=='online':
            close=tok.encode(MODELS[row['provider']].closing,add_special_tokens=False)
            pos=ctl.find_sequence(input_ids,close)
            ids=input_ids if pos<0 else input_ids[:pos]
        else:ids=input_ids[:source.get('trace_tokens',0)]
        trace=dict(ids=ids,text=tok.decode(ids,skip_special_tokens=False),natural_close=source['stop']=='natural',
                   termination=source['stop'])
        c=dict(kind='online' if meth=='online' else 'offline_trace',provider=row['provider'],receiver=row['receiver'],
               seed=row['seed'],donor_budget=level,ratio=level/100,answer_transition={'off_A':'tag_only','off_B':'stop_instruction'}[row['arm']])
        st=next(iter((row.get('receiver_raw') or {}).get('stages',[])),None)
        if row['delivered']!=bool(st):raise RuntimeError('Current delivered flag mismatch')
        if st and not row['prefix_tokens']==source['cuts'][str(level)]['n']:raise RuntimeError('Wrong cut size')
        yield audit_candidate('current',row,c,items[row['item']],st,source,trace,{'n':row['prefix_tokens']},
                              row['observed']+' '+str(source['stop']),(row.get('exposure') or {}).get('detector_version',6))

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--scope',choices=['archive','current','both'],default='both')
    parser.add_argument('--archive',type=Path,default=ARCHIVE)
    args=parser.parse_args()
    items={i['id']:i for i in (json.loads(line) for line in (args.archive/'inputs/aime2025.jsonl').read_text().splitlines())}
    args.out.mkdir(parents=True,exist_ok=True)
    for name,fn,root in (('current',current,args.root),('archive',archived,args.archive)):
        if args.scope not in ('both',name):continue
        rows=list(fn(root,items))
        disp=Counter((r['disposition'] for r in rows))
        if name=='archive' and len(rows)!=840:raise RuntimeError('Expected 840 historical handoff conditions')
        totals={}
        for field in ('surface_changed','v6_surface_changed','selection_changed'):
            yes=[r for r in rows if r[field] is True]
            totals[field]={'conditions':len(yes),'items':sorted(set(r['item'] for r in yes),key=lambda i:int(i.rsplit('/',1)[1]))}
        ids=defaultdict(set)
        for r in rows:
            if r['disposition']!='keep_delivery':
                ids[r['disposition']].add((r['item'],r['provider'],r['method'],r['source_end'],r['reason']))
        out={'counts':dict(disp),'attempts':len(rows),'delivered_by_method':dict(Counter(r['method'] for r in rows if r['disposition']=='keep_delivery')),
             'not_delivered_or_bad':{k:sorted(v) for k,v in ids.items()},**totals}
        for group, cohort in ((name,rows),(name+'-affected',[r for r in rows if r['disposition']!='keep_delivery' or r['surface_changed'] is True or r['selection_changed'] is True])):
            target=args.out/(group+'.csv')
            with target.with_suffix('.tmp').open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
                w.writeheader();w.writerows(cohort)
            target.with_suffix('.tmp').replace(target)
        target=args.out/(name+'.json')
        target.with_suffix('.tmp').write_text(json.dumps(out,ensure_ascii=False,indent=2))
        target.with_suffix('.tmp').replace(target)
        print(name,disp,flush=True)

if __name__=='__main__':main()


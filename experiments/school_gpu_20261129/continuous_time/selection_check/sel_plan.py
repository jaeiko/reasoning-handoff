import gzip,json,os,glob,collections,sys
os.chdir('/home/work/urp-trade-off/handoff-restart-20261126-v2')
sys.path.insert(0,'claude-check')
import choice_selection as cs
R='bidirectional-followup-integrity-v7/results/'
out=open('claude-check/sel_plan.out','w'); P=lambda *a: print(*a,file=out)
cnt=collections.Counter(); oldf=[]; newf=[]; reqs=[]; samples=[]
shown=False
for pf in sorted(glob.glob('paired-dispatch-1130-r1/pairs/*.json')):
    h=os.path.basename(pf)[:-5]; pr=json.load(open(pf)); k=pr['key']
    if k[0] not in ('offline_timed','mmlupro_online_off') or not str(k[2]).startswith('mmlu'): continue
    df='paired-dispatch-1130-r1/decisions/'+h+'.json'; rf=R+h+'.json.gz'
    if not (os.path.exists(df) and os.path.exists(rf)): cnt['missing']+=1; continue
    dec=json.load(open(df)); lab=dec.get('result',dec); d=json.load(gzip.open(rf))
    text=d.get('prefix_text') or ''
    if not text: cnt['no_prefix']+=1; continue
    prompt=d['receiver_raw']['stages'][0]['prompt']
    user=prompt.split('<|im_start|>assistant')[0]
    if not shown:
        i=prompt.find(text); P('PROMPT_HEAD',repr(prompt[:300])); P('PROMPT_TAIL',repr(prompt[i+len(text):])); P('COUNT_IN_PROMPT',prompt.count(text)); shown=True
    new=cs.decide(text,d['official_answer'],user)
    old=lab.get('action'); cnt['old_'+str(old)]+=1; cnt['new_'+new['action']]+=1
    cnt[f'{old}->{new["action"]}']+=1
    if old=='cut': oldf.append(lab['cut_char']/len(text))
    if new['action']=='cut':
        newf.append(new['cut_char']/len(text))
        if prompt.count(text)!=1: cnt['prompt_mismatch']+=1; continue
        newprefix=text[:new['cut_char']].rstrip()
        reqs.append(dict(pair=h,key=k,receiver=k[5],gold=d['official_answer'],cut_char=new['cut_char'],
            prefix_len=len(text),pattern=new['evidence'][0]['pattern'],
            prompt=prompt.replace(text,newprefix,1),
            original=dict(correct=d['correct'],cost=d['cost_to_boundary']),
            old_cut=dict(action=old,correct=pr.get('corrected_correct'),answer=pr.get('corrected_answer'))))
        if len(samples)<25: samples.append((k[2],k[4][-2:],k[6],d['official_answer'],new['evidence'][0]['pattern'],round(new['cut_char']/len(text),2),text[max(0,new['cut_char']-120):new['evidence'][0]['end_char']+30].replace('\n',' / ')))
P('COUNTS',dict(cnt))
P('old mean cut frac %.2f n=%d ; new mean cut frac %.2f n=%d'%(sum(oldf)/max(1,len(oldf)),len(oldf),sum(newf)/max(1,len(newf)),len(newf)))
pc=collections.Counter(r['pattern'] for r in reqs); P('NEW_PATTERNS',dict(pc))
for s in samples: P('*',s[:6]); P('  ...',s[6]); 
with open('claude-check/sel_requests.jsonl','w') as f:
    for r in reqs: f.write(json.dumps(r,ensure_ascii=False)+'\n')
P('WROTE',len(reqs))

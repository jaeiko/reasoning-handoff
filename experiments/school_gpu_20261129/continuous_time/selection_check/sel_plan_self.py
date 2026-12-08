import gzip,json,os,glob,collections,sys
os.chdir('/home/work/urp-trade-off/handoff-restart-20261126-v2')
sys.path.insert(0,'claude-check')
import choice_selection as cs
D='paired-dispatch-1130-r1/'
out=open('claude-check/sel_plan_self.out','w'); P=lambda *a: print(*a,file=out)
gold={}
for f in glob.glob('bidirectional-followup-integrity-v7/results/*.json.gz'):
    pass
for pf in glob.glob(D+'pairs/*.json'):
    k=json.load(open(pf))['key']
    if not str(k[2]).startswith('mmlu') or k[2] in gold: continue
    rf='bidirectional-followup-integrity-v7/results/'+os.path.basename(pf)[:-5]+'.json.gz'
    if os.path.exists(rf): gold[k[2]]=json.load(gzip.open(rf))['official_answer']
TAIL='\n\nConsidering the limited time by the user'
def prompt_of(raw):
    pk=json.load(gzip.open(D+raw))['result']
    rr=pk.get('receiver') or pk['measurement'].get('receiver_raw')
    return rr['stages'][0]['prompt']
cnt=collections.Counter(); reqs=[]; oldf=[]; newf=[]
for f in sorted(glob.glob(D+'receiver_self_ratios/*.json.gz')):
    r=json.load(gzip.open(f)); k=r['key']
    if not str(k[1]).startswith('mmlu'): continue
    cnt['records']+=1
    o=r.get('roles',{}).get('original')
    if not o or not o.get('raw'): cnt['no_original']+=1; continue
    pr=prompt_of(o['raw'])
    head,_,rest=pr.rpartition('<think>\n')
    if TAIL not in rest: cnt['no_tail']+=1; continue
    text=rest.split(TAIL)[0]
    g=gold.get(k[1])
    if g is None: cnt['no_gold']+=1; continue
    new=cs.decide(text,g,pr.split('<|im_start|>assistant')[0])
    old=r['decision'].get('action'); cnt[f'{old}->{new["action"]}']+=1
    if old=='cut': oldf.append(r['decision']['cut_char']/max(1,len(text)))
    if new['action']=='cut':
        newf.append(new['cut_char']/len(text))
        if pr.count(text)!=1: cnt['prompt_mismatch']+=1; continue
        sc=r['roles'].get('screened') or {}
        reqs.append(dict(pair='self-'+r['record_digest'],key=k,receiver=k[3],gold=g,cut_char=new['cut_char'],
            prefix_len=len(text),pattern=new['evidence'][0]['pattern'],
            prompt=pr.replace(text,text[:new['cut_char']].rstrip(),1),
            old_prompt=prompt_of(sc['raw']) if sc.get('raw') else pr,
            original=dict(correct=o['correct']),old_cut=dict(action=old,correct=sc.get('correct'))))
P('COUNTS',dict(cnt))
P('old mean cut frac %.2f n=%d ; new mean cut frac %.2f n=%d'%(sum(oldf)/max(1,len(oldf)),len(oldf),sum(newf)/max(1,len(newf)),len(newf)))
with open('claude-check/sel_requests_self.jsonl','w') as fo:
    for q in reqs: fo.write(json.dumps(q,ensure_ascii=False)+'\n')
P('WROTE',len(reqs))

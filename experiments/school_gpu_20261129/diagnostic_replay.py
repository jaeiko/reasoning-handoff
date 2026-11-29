"""Same-question, same-seed check of two observable interventions after the frozen judge run."""
import argparse
import json
from pathlib import Path

from handoff import visible_finish
from handoff.backend import create_backend
from handoff.core import MODELS, atomic_json, digest, make_prompt, read_json
from handoff.data import load_items
from handoff.runner import code_hash
from diagnostics import FOCUS, csv_write

REMINDER="After calculating the sum, take its remainder upon division by 1,000 before choosing an option."
THREE="Use up to three short lines of arithmetic to finish the calculation."


def run(main,out,check=False):
    protocol=read_json(main/'protocol.json')
    if protocol['code_digest']!=code_hash():
        raise RuntimeError('frozen judge code differs')
    item=next(i for i in load_items(main/'inputs/supergpqa.jsonl') if i['id']==FOCUS)
    if '1000' not in item['question'].replace(',','') or 'remainder' not in item['question'].lower():
        raise RuntimeError('public operation not present')
    cfg=protocol['config']
    entries=[]
    for recv in ('qwen3_4b','qwen3_8b'):
        donor='qwen3_4b' if recv=='qwen3_8b' else 'qwen3_8b'
        cond={'item_id':FOCUS,'dataset':'supergpqa','seed':17,'kind':'cross','receiver':recv,'provider':donor}
        original=read_json(main/'records'/(digest(cond)+'.json'))
        if original['record_digest']!=digest({k:v for k,v in original.items() if k!='record_digest'}):
            raise RuntimeError('judge record checksum differs')
        raw=original['stages'][0]
        hint=original['transferred_text']
        if raw['prompt'].count(hint)!=1 or raw['prompt'].count(visible_finish.INSTRUCTION)!=1:
            raise RuntimeError('original prompt ambiguous')
        if check:continue
        model=create_backend('transformers',MODELS[recv],cfg['devices'][recv],cfg['dtype'])
        try:
            reference=read_json(main/'environment'/(recv+'.json'))
            for k in ('device','repo','revision','torch','transformers','dtype'):
                if reference[k]!=model.metadata[k]:raise RuntimeError('environment mismatch '+k)
            warm=make_prompt(model.tokenizer,model.spec,'Return <answer>A</answer>.',False)
            model.generate(warm,cfg['answer_tokens'],0,cfg['sampling'],answer_domain={'kind':'choice','labels':['A']})
            for reminder in (False,True):
                for lines,budget in ((1,96),(3,192)):
                    path=out/(recv+'-'+str(lines)+'-'+str(int(reminder))+'.json')
                    prompt=raw['prompt']
                    if reminder:prompt=prompt.replace(hint,hint+'\n'+REMINDER,1)
                    if lines==3:
                        replacement=visible_finish.INSTRUCTION.replace('Use one short line of arithmetic to finish the calculation.',THREE)
                        if replacement==visible_finish.INSTRUCTION:raise RuntimeError('missing original work instruction')
                        prompt=prompt.replace(visible_finish.INSTRUCTION,replacement,1)
                    if path.exists():
                        rec=read_json(path)
                        if (rec['original_digest'],rec['prompt'],rec['seed'])!=(original['record_digest'],prompt,raw['seed']):
                            raise RuntimeError('diagnostic request identity differs')
                    else:
                        gen,ev,seconds=visible_finish.generate(model,prompt,item,raw['seed'],cfg,lines=lines,work_limit=budget)
                        rec=dict(original_digest=original['record_digest'],source_text=hint,question=item['question'],
                                 official_answer=item['answer'],receiver=recv,reminder=reminder,lines=lines,limit=budget,
                                 prompt=prompt,prompt_digest=digest(prompt),seed=raw['seed'],generation=gen,evaluation=ev,
                                 measured_seconds=seconds,original_ids_match=gen['ids']==raw['generation']['ids'])
                        atomic_json(path,rec)
                    entries.append(dict(receiver=recv,reminder=reminder,lines=lines,raw_record=path.name,
                                        answer=rec['evaluation'].get('answer'),correct=rec['evaluation'].get('correct'),
                                        written=rec['generation']['visible_work'],forced=rec['generation']['forced_work_end'],
                                        exact_original_ids=rec['original_ids_match']))
        finally:model.close()
    if check:return
    for r in entries:
        original=next(x for x in entries if x['receiver']==r['receiver'] and not x['reminder'] and x['lines']==1)
        r['unmodified_original_reproduced']=original['exact_original_ids']
        r['answer_changed_from_same_session_control']=r['answer']!=original['answer']
    csv_write(out/'comparison.csv',entries)
    atomic_json(out/'status.json',dict(state='measured',n=len(entries),
        scope='paired effects of wording and visible-work allowance; internal motives are not observable'))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('main',type=Path)
    a.add_argument('out',type=Path)
    a.add_argument('--check',action='store_true')
    args=a.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    run(args.main,args.out,args.check)

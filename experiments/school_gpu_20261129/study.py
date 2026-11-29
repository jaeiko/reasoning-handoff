"""Seed-17 bidirectional follow-up; uses the research run's pinned models, prompts and scoring."""
import contextlib
import datetime as dt
import gzip
import hashlib
import json
import os
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from handoff import controlled as ctl
from handoff.backend import ContextBudgetError, create_backend
from handoff.contracts import answer_domain
from handoff.core import (MODELS, atomic_json, digest, make_prompt, question_prompt,
                          read_json, validate_text)
from handoff.data import load_items
from handoff.runner import case_seed, code_hash
from boundaries import STEP_REQUEST, TokenClock, observe
from diagnostics import csv_write, arithmetic_disagreements
from measurement.exposure import exposure_audit
from measurement.cuts import cut_trace
from measurement.prefix_budget import NoUsablePrefixError
from measurement.request_guard import install
install(ctl)

MODEL_KEYS = ('qwen3_4b','qwen3_8b')
DATA = ('aime2025','mmlupro')
COUNTS = dict(aime2025=30,mmlupro=70)
CAPS = {'aime2025':(8192,16384,36864), 'mmlupro':(256,512,1024)}
RATIOS = (25,50,75,100)
REPEATS = (17,)
OFF = ('off_A','off_B')
TAG_ONLY_STEPS = (1, 5, 10)
PHASES = ('aime_online','offline_timed','mmlupro_online_off','ten_steps')
FILES = ('run_study.py','study.py','boundaries.py','diagnostics.py','measurement/__init__.py','measurement/exposure.py','measurement/numeric_exposure.py','measurement/cuts.py','measurement/prefix_budget.py','measurement/request_guard.py','measurement/request_8fbd2d0.py','measurement/request_e6bf3f1.py','audit_aime.py','admitted.json','diagnostic_replay.py')
PIN = '8fbd2d07cf6d0893f61f9703ee49a4d46837db51'
JUDGE_PIN = 'e6bf3f1121443fb7b99a85f54379352f8d51f665'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def other(key):
    return MODEL_KEYS[1] if key==MODEL_KEYS[0] else MODEL_KEYS[0]


def receiver_slots(phase, counts, on_steps):
    items = sum(counts.values())
    online = {ds: 2 * n * len(CAPS[ds]) for ds, n in counts.items()}
    offline = 2 * items * len(RATIOS)
    return {
        'aime_online': online['aime2025'] * len(OFF),
        'offline_timed': offline * len(OFF),
        'mmlupro_online_off': len(OFF) * online['mmlupro'],
        'ten_steps': 2 * items * (10 + len(TAG_ONLY_STEPS) + len(on_steps)),
    }[phase]


def plans(archive, here, on_steps):
    items, cfg, fingerprint = {}, {}, {}
    for ds in DATA:
        root = archive / ds
        manifest = read_json(root/'protocol.json')
        path = root/'inputs'/(ds+'.jsonl')
        setup = read_json(root/'config.json')
        require(manifest['fingerprint']==digest({k:v for k,v in manifest.items() if k!='fingerprint'})
                and manifest['code_revision']==PIN and manifest['code_digest']==code_hash()
                and manifest['config_digest']==digest(setup), 'original protocol or library changed')
        require(manifest['files']['inputs/'+path.name]==sha(path), 'original questions changed')
        items[ds] = load_items(path)
        require(len(items[ds])==COUNTS[ds] and len({i['id'] for i in items[ds]})==COUNTS[ds],
                'unmatched question count or duplicate ID')
        require(setup['seeds']==[17] and setup['models']==list(MODEL_KEYS)
                and len(set(setup['devices'].values()))==2, 'seed, models or separate devices changed')
        fingerprint[ds] = dict(source=manifest['fingerprint'],questions=sha(path),config=digest(setup))
        cfg[ds] = setup
    require(cfg[DATA[0]]['sampling']==cfg[DATA[1]]['sampling'], 'sampling differs between datasets')
    envelope=dict(model_keys=MODEL_KEYS, datasets=COUNTS, seed=17, caps=CAPS, ratios=RATIOS,
                  ten_steps_on=on_steps, step_off='off_B', step_tag_only=TAG_ONLY_STEPS,
                  no_hint_off='match_transition_to_arm_in_every_phase', step_prompt=STEP_REQUEST, code_revision=PIN,
                  main_comparator='receiver_solo_full', supplementary_comparator='provider_solo_full_and_direct',
                  full_reference='fresh_timed; archived provisionally until offline remeasurement',
                  judge_revision=JUDGE_PIN,inputs=fingerprint,files={f:sha(here/f) for f in FILES},
                  sampling=cfg[DATA[0]]['sampling'], results='all attempts; delivered-only and paired controls separately',
                  external_fixed_receiver_on=dict(seed=17, datasets=COUNTS, methods=['online','offline'], receiver_slots=1400), slot_order=PHASES)
    return items,cfg,json.loads(json.dumps(envelope))


class Request:
    """The pinned solver writes an in-memory stage journal. The caller commits each result atomically."""
    backend='transformers'
    def __init__(self):
        self.active={'stages':[], 'quality_flags':[], 'observations':[], 'pending_stage':None}
    def checkpoint(self):
        pass


class Files:
    def __init__(self, root, fingerprint):
        self.root, self.fingerprint = root, fingerprint
        manifest = root/'admitted.json'
        self.admitted = read_json(manifest)['records'] if manifest.exists() else {}
    def path(self, role, key):
        return self.root/role/(digest(key)+'.json.gz')
    def read(self, role, key):
        path=self.path(role,key)
        if not path.exists():
            return None
        with gzip.open(path,'rt',encoding='utf8') as f:
            row=json.load(f)
        sig=row.pop('record_digest')
        prior = self.admitted.get(role+'/'+path.name)
        registered = row['protocol']==self.fingerprint or (prior is not None and
                      prior['protocol']==row['protocol'] and prior['digest']==sig)
        require(row['key']==list(key) and registered and digest(row)==sig,
                'raw record or dependencies changed: '+str(key))
        return row|{'record_digest':sig}
    def save(self, role, key, data):
        row=json.loads(json.dumps(dict(data,key=list(key),protocol=self.fingerprint),ensure_ascii=False))
        row['record_digest']=digest(row)
        path=self.path(role,key)
        path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix='.writing-',dir=path.parent,delete=False) as tmp:
            name=tmp.name
        try:
            with gzip.open(name,'wt',encoding='utf8',compresslevel=2) as f:
                json.dump(row,f,ensure_ascii=False,separators=(',',':'))
            with open(name,'rb') as f:
                os.fsync(f.fileno())
            os.replace(name,path)
        finally:
            Path(name).unlink(missing_ok=True)
        return row


def solve(model, item, cfg, budget, prefix="", clock=None):
    request = Request()
    start = time.perf_counter()
    try:
        with observe(model, clock) if clock else contextlib.nullcontext():
            evaluation = ctl.solve(request, model, item, 17, cfg, budget, prefix)
    except (ContextBudgetError, ctl.Unavailable) as e:
        if request.active["pending_stage"] is not None:
            raise RuntimeError(
                "Receiver request did not return its metrics. Resume this case after correcting the failure."
            ) from e
        return dict(
            status="unavailable",
            cause=str(e),
            stages=request.active["stages"],
            evaluation={},
            flags=request.active["quality_flags"],
            seconds=time.perf_counter() - start,
            additional_trace=None,
            observations=request.active["observations"],
        )
    trace = request.active.get("receiver_thought")
    return dict(
        status="quality_failure" if request.active["quality_flags"] else "completed",
        evaluation=evaluation,
        answer_evaluation=request.active.get("answer_evaluation"),
        stages=request.active["stages"],
        flags=request.active["quality_flags"],
        observations=request.active["observations"],
        seconds=time.perf_counter() - start,
        additional_trace=trace,
    )


def stage_counts(stages):
    gens=[s['generation'] for s in stages]
    return sum(v['input_tokens'] for v in gens),sum(v['output_tokens'] for v in gens)


def cost(inp,out,seconds):
    return dict(input=inp,output=out,total=inp+out,seconds=seconds)


def combined(a,b):
    return cost(a['input']+b['input'],a['output']+b['output'],a['seconds']+b['seconds'])


def source_key(method,item,provider,level):
    return (method,item['id'],17,provider,level)


class Study:
    def __init__(self,root,archive,items,configs,fingerprint,on_steps,models):
        self.root,self.archive,self.items,self.configs=root,archive,items,configs
        self.store=Files(root,fingerprint)
        self.models,self.on_steps=models,set(on_steps)
        self.historical=[]

    def notify(self,**kwargs):
        atomic_json(self.root/'activity.json',dict(time=now(),**kwargs))

    def baseline(self,item,model,budget,*,transition=False,cached_only=False):
        key=('control',item['id'],17,model,budget)
        if transition:
            require(budget==0,'transition instruction requires an immediate answer')
            key=(*key,'stop_instruction')
        old=self.store.read('controls',key)
        if old:return old
        require(not cached_only,'missing measured solo control during report replay')
        self.notify(task='control',item=item['id'],model=model,budget=budget)
        result=solve(self.models[model],item,self.configs[item['dataset']],budget,
                     ctl.STOP_INSTRUCTION if transition else '')
        inp,out=stage_counts(result['stages'])
        return self.store.save('controls',key,{**result,'cost':cost(inp,out,result['seconds'])})

    def source(self, item, provider, method, level):
        key = source_key(method, item, provider, level)
        old = self.store.read("sources", key)
        if old:
            return old
        self.notify(task="source", method=method, item=item["id"], provider=provider, cut=level)
        model = self.models[provider]
        cfg = self.configs[item["dataset"]]
        cuts = {}
        if method == "online":
            j = Request()
            start = time.perf_counter()
            try:
                t = ctl.thought(j, model, item, 17, cfg, level, "", "donor_thought")
                ids = t["ids"]
                why = t["termination"] if ids else "empty_donor_trace"
                if ids:
                    require(
                        t["output"]["ids"][:len(ids)] == ids
                        and t["text"] == model.tokenizer.decode(ids, skip_special_tokens=False),
                        "Online donor trace differs from original output",
                    )
                    cut = cut_trace(ids, model.tokenizer, 1.0, "token")
                    cuts[str(level)] = dict(text=cut["text"], n=cut["tokens"])
            except (ContextBudgetError, ctl.Unavailable, NoUsablePrefixError) as error:
                if j.active["pending_stage"] is not None:
                    raise RuntimeError(
                        "Donor request did not return its metrics. Resume this case after correcting the failure."
                    ) from error
                why = "source_unavailable: " + str(error)
            seconds = time.perf_counter() - start
            inp, out = stage_counts(j.active["stages"])
            fullcost = cost(inp, out, seconds)
            for boundary in cuts.values():
                boundary["cost"] = fullcost
            row = dict(stages=j.active["stages"], cuts=cuts, full_cost=fullcost, stop=why)
        elif method == "offline":
            clock = TokenClock(model)
            res = solve(model, item, cfg, "full", clock=clock)
            inp, out = stage_counts(res["stages"])
            require(
                len(clock.ticks_us) == out
                and all(a <= b for a, b in zip(clock.ticks_us, clock.ticks_us[1:])),
                "per-token clock not contiguous or monotone",
            )
            tr = res["additional_trace"] or {}
            why = tr.get("termination", res.get("cause", "no_trace"))
            ids = tr.get("ids", [])
            if tr.get("natural_close") and ids and tr.get("text", "").strip():
                raw = res["stages"][0]["generation"]["ids"]
                require(
                    raw[: len(ids)] == ids
                    and tr["text"] == model.tokenizer.decode(ids, skip_special_tokens=False),
                    "Qwen trace is not the exact original token prefix",
                )
                for pct in RATIOS:
                    try:
                        cut = cut_trace(ids, model.tokenizer, pct / 100, "sentence_budget")
                    except NoUsablePrefixError as error:
                        cuts[str(pct)] = {"error": str(error)}
                        continue
                    n = cut["tokens"]
                    require(
                        0 < n <= len(ids) * pct / 100
                        and cut["token_ids"] == raw[:n]
                        and cut["text"] == model.tokenizer.decode(raw[:n], skip_special_tokens=False),
                        "inexact offline cut",
                    )
                    cuts[str(pct)] = dict(
                        text=cut["text"],
                        n=n,
                        boundary_fallback=cut.get("boundary_fallback"),
                        cost=cost(inp, n, clock.ticks_us[n - 1] / 1e6),
                    )
            row = dict(
                stages=res["stages"],
                cuts=cuts,
                full_cost=cost(inp, out, res["seconds"]),
                stop=why,
                token_us=clock.ticks_us,
                solo_evaluation=res["evaluation"],
                status=res["status"],
                answer_evaluation=res.get("answer_evaluation"),
                flags=res["flags"],
                trace_tokens=len(ids),
                timing_scope="synchronized cumulative request time through each emitted token",
            )
        else:
            raise ValueError(method)
        return self.store.save("sources", key, row)

    def receive(self,phase,method,item,provider,level,arm,boundary,full_source_cost,source_ref,reason):
        receiver=other(provider)
        key=(phase,method,item['id'],17,provider,receiver,level,arm,source_ref)
        old=self.store.read('results',key)
        if old:return self.compact(old)
        ok=bool(boundary and boundary.get('text'))
        src=boundary['cost'] if ok else full_source_cost
        self.notify(task='receive',phase=phase,method=method,item=item['id'],provider=provider,level=level,arm=arm)
        pred=None
        exposure=None
        if ok:
            text=boundary['text']
            if arm=='on':
                prefix=text
                budget='full'
            else:
                mode='stop_instruction' if arm=='off_B' else 'tag_only'
                prefix=ctl.receiver_prefix({'kind':'online','receiver_budget':0,'answer_transition':mode},text)
                budget=0
            res=solve(self.models[receiver],item,self.configs[item['dataset']],budget,prefix)
            if res['stages']:
                s=res['stages'][0]
                prompt=s['prompt']
                require(('<think>\n'+prefix+'\n' in prompt) and
                        (prompt.endswith('<think>\n'+prefix+'\n') if budget else prompt.endswith('\n</think>\n\n')),
                        'receiver template did not preserve the supplied prefix and thinking mode')
            pred=res['evaluation'].get('answer')
            if res['stages']:
                exposure=exposure_audit(text,item['answer'],item['kind'])
            inp,out=stage_counts(res['stages'])
            rx=cost(inp,out,res['seconds'])
            status=res['status']
            event=('receiver_context_or_format_failure' if status!='completed' else
                   'receiver_correct' if res['evaluation'].get('correct') else 'incorrect_answer_mechanism_unresolved')
        else:
            res=None
            status='not_delivered'
            event=(boundary or {}).get('error') or reason or 'no_usable_boundary'
            rx=cost(0,0,0)
        visible_or_added=(res.get('additional_trace') or {}).get('text','') if res else ''
        math_errors=arithmetic_disagreements(visible_or_added)
        if math_errors and event=='incorrect_answer_mechanism_unresolved':
            event='explicit_integer_equality_disagreement_in_receiver_output'
        row=dict(phase=phase,method=method,dataset=item['dataset'],item=item['id'],seed=17,provider=provider,
                 receiver=receiver,level=level,arm=arm,source_ref=source_ref,prefix_prepared=ok,delivered=bool(ok and res and res['stages']),status=status,
                 source_stop=reason,source_full=None if method=='step' else full_source_cost,source_at_boundary=src,receiver_cost=rx,
                 cost_to_boundary=combined(src,rx),cost_including_full_donor=None if method=='step' else combined(full_source_cost,rx),
                 prefix_tokens=boundary.get('n') if ok else 0,prefix_text=boundary['text'] if ok else None,
                 predicted=pred,official_answer=item['answer'],correct=bool(res and status=='completed' and res['evaluation'].get('correct')),
                 receiver_raw=res,observed=event,exposure=exposure,arithmetic_evidence=math_errors,internal_cause=None)
        return self.compact(self.store.save('results',key,row))

    @staticmethod
    def compact(row):
        whole = row['cost_including_full_donor']
        flags = row.get('exposure') or {}
        if row['delivered'] and flags.get('detector_version') != 7:
            flags = exposure_audit(row['prefix_text'], row['official_answer'],
                                   'integer' if row['dataset']=='aime2025' else 'choice')
        return {k:row[k] for k in ('phase','method','dataset','item','seed','provider','receiver','level','arm',
                                   'delivered','status','correct','predicted','observed','prefix_tokens','source_ref')}|{
                'row_digest':row['record_digest'],'raw_file':digest(row['key'])+'.json.gz',
                'tokens':row['cost_to_boundary']['total'],'seconds':row['cost_to_boundary']['seconds'],
                'input':row['cost_to_boundary']['input'],'output':row['cost_to_boundary']['output'],
                'physical_full_tokens':whole['total'] if whole else None,
                'physical_full_seconds':whole['seconds'] if whole else None,
                'answer_exposure_candidate':bool(flags.get('gold_selection_candidate')),
                'gold_surface_flag':bool(flags.get('gold_surface_match'))}

    def standard_rows(self,phase,method,item,provider,levels,arms):
        out=[]
        for level in levels:
            source=self.source(item,provider,method,level if method=='online' else 'full')
            for arm in arms:
                out.append(self.receive(phase,method,item,provider,level,arm,source['cuts'].get(str(level)),
                                        source['full_cost'],source['record_digest'],source['stop']))
        return out

    def step_receipts(self, source):
        # The donor's full cost only exists after its last generation callback.
        rows = []
        for index in source['indices']:
            raw = self.store.read('results', index['key'])
            require(raw and raw['record_digest'] == index['digest'], 'missing live-step receipt')
            row = self.compact(raw)
            whole = combined(source['full_cost'], raw['receiver_cost'])
            row.update(physical_full_tokens=whole['total'], physical_full_seconds=whole['seconds'])
            rows.append(row)
        return rows

    def step_rows(self,item,provider):
        import uuid
        receiver=other(provider)
        model=self.models[provider]
        cfg=self.configs[item['dataset']]
        key=source_key('step',item,provider,10)
        old=self.store.read('sources',key)
        if old:
            return self.step_receipts(old)
        prompt=ctl.think_prompt(model.tokenizer,model.spec,question_prompt(item,3)+STEP_REQUEST)
        n_input=len(model.tokenizer.encode(prompt,add_special_tokens=False))
        budget=ctl.context_limit(model)-n_input
        attempt=uuid.uuid4().hex
        hits,indices={},{}
        def receive_step(n,point,spent,ref,reason):
            arms = ['off_B']
            if n in TAG_ONLY_STEPS:
                arms.append('off_A')
            if n in self.on_steps:
                arms.append('on')
            for arm in arms:
                comp=self.receive('ten_steps','step',item,provider,n,arm,point,spent,ref,reason)
                identity=('ten_steps','step',item['id'],17,provider,receiver,n,arm,ref)
                indices[n,arm]=dict(key=list(identity),digest=comp['row_digest'])
        def at_step(n,ids,text,sec):
            require(n not in hits and n==len(hits)+1,'repeated/out-of-order completed step')
            spent=cost(n_input,len(ids),sec)
            point={'text':text,'cost':spent,'n':len(ids)}
            try:
                validate_text(text)
            except ValueError as e:
                point={'error':'invalid_control_marker: '+str(e)}
            ref=digest([attempt,digest(prompt),n,ids])
            hits[n]=dict(n=len(ids),ids_hash=digest(ids),ref=ref,cost=spent)
            receive_step(n,point,spent,ref,'live_closed_step')
        self.notify(task='live_steps',item=item['id'],provider=provider)
        clock=TokenClock(model,at_step)
        start=time.perf_counter()
        with observe(model,clock):
            generated=model.generate(prompt,budget,case_seed(17,item['id'],provider),cfg['sampling'],
                                     stop_think=True,prefill_chunk_size=cfg['prefill_chunk_size'])
        actual=time.perf_counter()-start
        ids=generated['ids']
        require(type(generated['input_tokens']) is int and generated['input_tokens']==n_input
                and type(generated['output_tokens']) is int and generated['output_tokens']==len(ids)<=budget
                and model.tokenizer.decode(ids,skip_special_tokens=False)==generated['raw_text']
                and len(ids)==len(clock.ticks_us) and
                all(digest(ids[:hit['n']])==hit['ids_hash'] for hit in hits.values()),
                'live step packet not a prefix of actual donor generation')
        spent=cost(generated['input_tokens'],len(ids),actual-clock.receiver_pause)
        if len(hits)==10:reason='all_ten_ended_live'
        elif clock.detector.errors:reason='malformed_or_out_of_order_step_marker'
        elif generated['finish_reason']=='length':reason='model_context_limit_before_step'
        else:reason='donor_closed_before_requested_step'
        for n in range(len(hits)+1,11):
            receive_step(n,None,spent,digest([attempt,n,'missing']),reason)
        row=dict(prompt=prompt,generated=generated,full_cost=spent,step_points=hits,indices=list(indices.values()),
                 token_us=clock.ticks_us,step_format_errors=clock.detector.errors,stop=reason,attempt=attempt,
                 actual_session_seconds=actual,paused_while_receiving_seconds=clock.receiver_pause)
        return self.step_receipts(self.store.save('sources',key,row))

    def archive_record(self,item,provider,budget='full'):
        c=ctl.case(item,17,'solo',provider,budget)
        old=read_json(self.archive/item['dataset']/'records'/(digest(c)+'.json'))
        require(old['record_digest']==digest({k:v for k,v in old.items() if k!='record_digest'})
                and old['condition']==c,'archived solo identity differs')
        return old

    def historical_times(self,item,provider):
        new=self.source(item,provider,'offline','full')
        old=self.archive_record(item,provider)
        tr=old.get('receiver_thought') or {}
        archived_ids=old['stages'][0]['generation']['ids']
        staged=new['stages']
        fresh=staged[0]['generation']['ids'] if staged else []
        common=next((i for i,(a,b) in enumerate(zip(archived_ids,fresh)) if a!=b),
                    min(len(archived_ids),len(fresh)))
        root=self.archive/item['dataset']/'records'
        for level in RATIOS:
            for arm in OFF:
                mc='stop_instruction' if arm=='off_B' else 'tag_only'
                c=ctl.case(item,17,'offline_trace',other(provider),0,provider,level/100)|{'answer_transition':mc}
                rr=read_json(root/(digest(c)+'.json'))
                require(rr['condition']==c and rr['record_digest']==digest({k:v for k,v in rr.items() if k!='record_digest'}),
                        'archived receiver identity differs')
                prefix=(rr.get('prefix') or {}).get('token_ids') or []
                n=len(prefix)
                require(archived_ids[:n]==prefix,'archived prefix ID mismatch')
                note='original_source_unavailable' if not n else 'original_prefix_not_reproduced'
                secs=None
                if n and n<=common:
                    secs=new['token_us'][n-1]/1e6
                    note='identical_prefix_retimed'
                rx=rr['observed_wall_seconds'] if n else None
                self.historical.append(dict(dataset=item['dataset'],item=item['id'],seed=17,provider=provider,
                    ratio=level,arm=arm,source_record=old['record_digest'],original_receiver_record=rr['record_digest'],
                    original_source_status=old['status'],native_source_closed=tr.get('natural_close'),state=note,
                    matching_tokens=common,prefix_tokens=n,remeasured_source_seconds=secs,archived_receiver_seconds=rx,
                    paired_seconds=secs+rx if secs is not None else (rr['cost']['observed_pipeline_seconds'] if not n else None),
                    original_pipeline_seconds=rr['cost']['observed_pipeline_seconds']))

    def solo_full(self, item, model, archived):
        if archived:
            raw = self.archive_record(item, model)
            old_cost = raw['cost']
            charged = cost(old_cost['input_tokens'], old_cost['output_tokens'], old_cost['observed_pipeline_seconds'])
            evaluation = raw['evaluation']
        else:
            raw = self.store.read('sources', source_key('offline', item, model, 'full'))
            require(raw is not None, 'missing newly measured independent full solo')
            charged = raw['full_cost']
            evaluation = raw['solo_evaluation']
        return self.solo_fields(raw, evaluation, charged)

    @staticmethod
    def solo_fields(raw, evaluation, charged):
        return dict(correct=bool(raw['status']=='completed' and evaluation.get('correct')),
                    status=raw['status'],raw=raw['record_digest'],seconds=charged['seconds'],tokens=charged['total'])

    def add_controls(self, rows, item, *, provisional=False, cached_only=False):
        full = {m:self.solo_full(item, m, provisional) for m in MODEL_KEYS}
        direct, capped = {}, {}
        for row in rows:
            receiver, provider = row['receiver'], row['provider']
            require(row['item']==item['id'] and row['seed']==17 and provider in MODEL_KEYS
                    and receiver==other(provider), 'incorrect matched item, seed or model roles')
            transition = row['arm']=='off_B'
            row.update(solo_off_transition='stop_instruction' if transition else 'tag_only',
                       solo_full_origin='archived_provisional' if provisional else 'fresh_offline_solo')
            for label, model in (('',receiver), ('provider_',provider)):
                key = (model, transition)
                if key not in direct:
                    raw = self.baseline(item, model, 0, transition=transition, cached_only=cached_only)
                    direct[key] = self.solo_fields(raw, raw['evaluation'], raw['cost'])
                row.update({label+'solo_full_'+k:v for k,v in full[model].items()})
                row.update({label+'solo_off_'+k:v for k,v in direct[key].items()})
            if row['method']=='online':
                key = (receiver, row['level'])
                if key not in capped:
                    raw = self.baseline(item, receiver, row['level'], cached_only=cached_only)
                    capped[key] = self.solo_fields(raw, raw['evaluation'], raw['cost'])
                row.update({'solo_budget_'+k:v for k,v in capped[key].items()})
            else:
                for field in ('correct','status','raw','seconds','tokens'):
                    row['solo_budget_'+field] = None
        return rows

    def refresh_aime_controls(self):
        # Stage one initially uses the archived solo. Once stage two is done, join the
        # newly timed solos to those same saved online outputs without doing inference.
        import csv
        base = self.root/'stages'/'aime_online'
        require(read_json(base/'status.json')['finished'], 'cannot refresh unfinished AIME online results')
        by_item = defaultdict(list)
        with (base/'paired-results.csv').open(encoding='utf-8-sig') as handle:
            for saved in csv.DictReader(handle):
                key = ('aime_online','online',saved['item'],int(saved['seed']),saved['provider'],
                       saved['receiver'],int(saved['level']),saved['arm'],saved['source_ref'])
                raw = self.store.read('results', key)
                require(raw and raw['record_digest']==saved['row_digest'], 'AIME online output changed during refresh')
                by_item[saved['item']].append(self.compact(raw))
        refreshed = []
        for item in self.items['aime2025']:
            rows = by_item.pop(item['id'])
            require(len({(r['receiver'],r['arm'],r['level']) for r in rows})==2*len(OFF)*len(CAPS['aime2025']),
                    'AIME online matched control set incomplete')
            refreshed.extend(self.add_controls(rows, item, cached_only=True))
        require(not by_item, 'unknown AIME online item during refresh')
        self.write_progress(base, refreshed, finished=True)

    def phase(self,phase):
        base=self.root/'stages'/phase
        base.mkdir(parents=True,exist_ok=True)
        allrows=[]
        phase_data = {'aime_online':('aime2025',), 'mmlupro_online_off':('mmlupro',), 'offline_timed':DATA, 'ten_steps':DATA}
        for ds in phase_data[phase]:
            for item in self.items[ds]:
                if phase=='offline_timed':
                    for m in MODEL_KEYS:
                        self.source(item,m,'offline','full')
                for provider in MODEL_KEYS:
                    if phase=='aime_online':
                        rows=self.standard_rows(phase,'online',item,provider,CAPS[ds],OFF)
                    elif phase=='offline_timed':
                        rows=self.standard_rows(phase,'offline',item,provider,RATIOS,OFF)
                        self.historical_times(item,provider)
                    elif phase=='mmlupro_online_off':
                        rows=self.standard_rows(phase,'online',item,provider,CAPS[ds],OFF)
                    else:
                        rows=self.step_rows(item,provider)
                    allrows.extend(self.add_controls(rows,item,provisional=phase=='aime_online'))
                self.write_progress(base,allrows,finished=False)
        counts = {ds:len(v) for ds,v in self.items.items()}
        expected = receiver_slots(phase, counts, self.on_steps)
        require(len(allrows)==expected and len({(r['method'],r['item'],r['provider'],r['level'],r['arm'])
                                                for r in allrows})==expected,'incomplete or duplicate stage cohort')
        if phase=='offline_timed':
            require(len(self.historical)==expected,'archived timing comparison incomplete')
            self.refresh_aime_controls()
            csv_write(base/'historical-boundaries.csv',self.historical)
        self.write_progress(base,allrows,finished=True)

    def write_progress(self,base,rows,finished,error=None):
        groups=defaultdict(list)
        for r in rows:
            groups[r['dataset'],r['provider'],r['receiver'],r['method'],r['level'],r['arm']].append(r)
        summary=[]
        for k,vs in sorted(groups.items()):
            sent=[r for r in vs if r['delivered']]
            valid=[r for r in sent if r['status']=='completed']
            def average(s,field):return mean(r[field] for r in s) if s else None
            summary.append(dict(dataset=k[0],provider=k[1],receiver=k[2],method=k[3],cut=k[4],arm=k[5],
                n=len(vs),delivered=len(sent),valid=len(valid),correct_all=sum(r['correct'] for r in vs),
                solo_full_origin=vs[0]['solo_full_origin'],solo_off_transition=vs[0]['solo_off_transition'],
                correct_delivered=sum(r['correct'] for r in sent),correct_valid=sum(r['correct'] for r in valid),
                solo_off_same_delivered=sum(r['solo_off_correct'] for r in sent),
                solo_full_same_delivered=sum(r['solo_full_correct'] for r in sent),
                solo_budget_same_delivered=sum(r['solo_budget_correct'] for r in sent) if k[3]=='online' else None,
                mean_tokens_all=average(vs,'tokens'),mean_seconds_all=average(vs,'seconds'),
                mean_tokens_sent=average(sent,'tokens'),mean_seconds_sent=average(sent,'seconds'),
                full_source_pipeline_tokens=average(vs,'physical_full_tokens'),
                full_source_pipeline_seconds=average(vs,'physical_full_seconds'),
                solo_full_same_tokens=average(sent,'solo_full_tokens'),solo_full_same_seconds=average(sent,'solo_full_seconds'),
                solo_off_same_tokens=average(sent,'solo_off_tokens'),solo_off_same_seconds=average(sent,'solo_off_seconds'),
                exposure_candidate_sent=sum(r['answer_exposure_candidate'] for r in sent),
                gold_surface_sent=sum(r['gold_surface_flag'] for r in sent)))
            require(len({(r['solo_full_origin'],r['solo_off_transition']) for r in vs})==1,
                    'inconsistent matched solo settings in the same group')
            for role in ('solo_full','solo_off','provider_solo_full','provider_solo_off'):
                for scope,subset in (('all',vs),('delivered',sent)):
                    for metric in ('correct','seconds','tokens'):
                        values = [r[role+'_'+metric] for r in subset]
                        value = sum(values) if metric=='correct' else (mean(values) if values else None)
                        summary[-1][role+'_'+metric+'_'+scope] = value
        csv_write(base/'paired-results.csv',rows)
        csv_write(base/'summary.csv',summary)
        scopes = [
            {**{key: group[key] for key in ("dataset", "provider", "receiver", "method", "cut", "arm",
                                             "delivered", "valid")}, "attempted": group["n"]}
            for group in summary
        ]
        if error is not None:
            state = "failed"
        elif not finished:
            state = "running"
        elif not scopes or any(scope["valid"] == 0 for scope in scopes):
            state = "incomplete"
        else:
            state = "completed"
        status = dict(
            state=state, finished=state == "completed", all_attempts_recorded=finished,
            rows=len(rows), groups=len(groups), coverage=scopes, at=ctl.now(),
        )
        if error is not None:
            status["error"] = {"type": type(error).__name__, "message": str(error)}
            activity = self.root / "activity.json"
            if activity.exists():
                status["error"]["activity"] = json.loads(activity.read_text(encoding="utf8"))
        atomic_json(base / "status.json", status)
        return status


def load_models(archive, configs):
    models={}
    cfg=configs[DATA[0]]
    try:
        for m in MODEL_KEYS:
            mdl=create_backend('transformers',MODELS[m],cfg['devices'][m],cfg['dtype'])
            models[m]=mdl
            reference=read_json(archive/DATA[0]/'environment'/(m+'.json'))
            require(all(mdl.metadata.get(k)==reference[k] for k in
                        ('repo','revision','model','dtype','device','torch','transformers','gpu')),
                    'environment differs from actual original models')
            warm=make_prompt(mdl.tokenizer,mdl.spec,'Return <answer>A</answer>.',False)
            mdl.generate(warm,cfg['answer_tokens'],0,cfg['sampling'],answer_domain={'kind':'choice','labels':['A']})
        return models
    except BaseException:
        for mdl in models.values():mdl.close()
        raise


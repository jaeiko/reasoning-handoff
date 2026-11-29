"""Run receiver thinking ON on the exact prefixes and source timings saved by the first four phases."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import run_study as base
from study import CAPS, COUNTS, MODEL_KEYS, RATIOS, Study, combined, other, require, source_key

FIXED = 'fixed_receiver_on'
STEPS = 'steps_receiver_on'
ORIGINS = {FIXED: ('aime_online', 'offline_timed', 'mmlupro_online_off'), STEPS: ('ten_steps',)}


def original_index(study, phase):
    indexed = defaultdict(dict)
    for origin in ORIGINS[phase]:
        folder = study.root/'stages'/origin
        require(base.read_json(folder/'status.json')['finished'], 'source phase incomplete: '+origin)
        with (folder/'paired-results.csv').open(encoding='utf-8-sig') as handle:
            for row in csv.DictReader(handle):
                identity = (row['item'], row['provider'], row['method'], int(row['level']))
                require(row['arm'] not in indexed[identity] and row['seed']=='17'
                        and row['receiver']==other(row['provider']), 'duplicate or unmatched archived row')
                indexed[identity][row['arm']] = row
    return indexed


def receiver_row(saved, fresh, phase, item, provider, method, level, arms, source):
    require('off_B' in arms, 'original reference row missing')
    ref = arms['off_B']
    key = (ref['phase'], method, item['id'], 17, provider, other(provider), level, 'off_B', ref['source_ref'])
    raw = saved.store.read('results', key)
    require(raw and raw['record_digest']==ref['row_digest'] and
            all(v['source_ref']==raw['source_ref'] for v in arms.values()), 'OFF source link changed')
    if method=='step':
        original = next((i for i in source['indices'] if i['key']==list(key)), None)
        require(original and original['digest']==ref['row_digest'], 'uncommitted step receipt')
        hit = source['step_points'].get(str(level))
        if raw['prefix_prepared']:
            require(hit and hit['ref']==raw['source_ref'] and hit['cost']==raw['source_at_boundary']
                    and hit['n']==raw['prefix_tokens']
                    and base.digest(source['generated']['ids'][:hit['n']])==hit['ids_hash'],
                    'step point does not match emitted tokens')
    else:
        require(source['record_digest']==raw['source_ref'], 'wrong fixed-cut source')
        point = source['cuts'].get(str(level)) or {}
        require((point.get('text') or None)==raw['prefix_text'], 'original fixed-cut text changed')
        if raw['prefix_prepared']:
            require(point['n']==raw['prefix_tokens'] and point['cost']==raw['source_at_boundary'],
                    'original fixed-cut cost changed')
    point = (dict(text=raw['prefix_text'], n=raw['prefix_tokens'], cost=raw['source_at_boundary'])
             if raw['prefix_prepared'] else dict(error=raw['observed']))
    row = fresh.receive(phase, method, item, provider, level, 'on', point, source['full_cost'],
                        raw['source_ref'], raw['source_stop'])
    if method=='step':
        on_key=(phase, method, item['id'], 17, provider, other(provider), level, 'on', raw['source_ref'])
        on_raw=fresh.store.read('results',on_key)
        full=combined(source['full_cost'],on_raw['receiver_cost'])
        row.update(physical_full_tokens=full['total'],physical_full_seconds=full['seconds'])
    for arm in ('off_A','off_B'):
        peer=arms.get(arm,{})
        for field in ('correct','delivered','status','predicted','seconds','tokens','raw_file'):
            row[arm+'_'+field]=peer.get(field)
    return row


def replay(saved, fresh, phase):
    remaining=original_index(saved,phase)
    base_dir=fresh.root/'stages'/phase
    base_dir.mkdir(parents=True,exist_ok=True)
    all_rows=[]
    for dataset,items in saved.items.items():
        methods=(('online',CAPS[dataset]),('offline',RATIOS)) if phase==FIXED else (('step',range(1,11)),)
        for item in items:
            current=[]
            for provider in MODEL_KEYS:
                for method,levels in methods:
                    for level in levels:
                        identity=(item['id'],provider,method,level)
                        arms=remaining.pop(identity)
                        src_level = level if method=='online' else 'full' if method=='offline' else 10
                        if level==levels[0] or method=='online':
                            src=saved.store.read('sources', source_key(method,item,provider,src_level))
                            require(src is not None, 'original source missing')
                        current.append(receiver_row(saved,fresh,phase,item,provider,method,level,arms,src))
            current = saved.add_controls(current,item,cached_only=True)
            for row in current:
                require(row['solo_full_origin']=='fresh_offline_solo','expected timed solo from same school machines')
            all_rows.extend(current)
            fresh.write_progress(base_dir,all_rows,finished=False)
    expected=sum(map(len,saved.items.values()))*2*(7 if phase==FIXED else 10)
    require(not remaining and len(all_rows)==expected, 'incomplete ON cohort')
    fresh.write_progress(base_dir,all_rows,finished=True)


def execute(phase,signature):
    data,cfg,_,original=base.setup()
    models=base.load_models(base.ARCHIVE,cfg)
    try:
        saved=Study(base.HERE,base.ARCHIVE,data,cfg,original,(),models)
        fresh=Study(ROOT,base.ARCHIVE,data,cfg,signature,(),models)
        replay(saved,fresh,phase)
    finally:
        for model in models.values():
            model.close()

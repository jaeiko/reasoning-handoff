"""Regression checks for real boundary versus whole-donor timing and paired exposure paths."""
from contextlib import nullcontext
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

HERE = Path(__file__).resolve().parents[1] / "experiments/school_gpu_20261129/continuous_time"
sys.path.insert(0, str(HERE))
import offline_intervals as mod
from offline_interval_report import cohorts


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class Inner:
    def generate(self, **kw):
        return kw["stopping_criteria"]


def fake(rules, tmp, monkeypatch, method="offline", pct=50, phase="offline_timed", arm="off_B",
         mismatch=False, cached=False, reject=False):
    trace = "abcd=x!!"
    item = {"id":"a/1", "dataset":"a"}
    text = trace[:pct*len(trace)//100]
    cut = min(3,len(text)-1)
    ids = list(map(ord, trace))
    stage = dict(seed=4, model="p", sampling={"t":1}, prompt="PROBLEM", budget=949,
                 thinking_budget=931, name="full", generation={"ids":ids})
    cost = {"seconds":len(text)/10, "output":len(text)}
    source = dict(record_digest="ref", trace_tokens=len(ids), cuts={str(pct):dict(n=len(text),text=text)},
                  token_us=[100000*i for i in range(1,len(ids)+1)], stages=[stage])
    records = {}
    raw = {}
    pair = {}
    counts = {"donors":0,"receivers":0}
    model = lambda p: NS(model=Inner(), tokenizer=NS(decode=lambda v,**kw:bytes(v).decode()), spec=NS(key=p), device="cuda")
    models={"p":model("p"),"r":model("r")}
    def stored(table,k):
        return source if table=="sources" else raw
    def solve(m,it,cfg,budget,prefix):
        counts["receivers"] += 1
        return dict(status="completed",evaluation={"correct":prefix.endswith("c")},stages=[dict(prompt=prefix,
                    generation={"ids":[96,44]})])
    def request(j, donor, prompt, budget, seed, cfg, name, **kw):
        counts["donors"] += 1
        assert kw["thinking_budget"]==931 and budget==949
        stop=donor.model.generate(input_ids=NS(shape=(1,6)),stopping_criteria=[])[0]
        n=next(n for n in range(1,9) if stop(NS(shape=(1,6+n)),None))
        out=ids[:n] if not mismatch else ids[:n-1]+[63]
        return dict(ids=out, raw_text=bytes(out).decode(),input_tokens=6)
    def leaf(folder,key,suffix=".json"):
        return tmp/folder/(digest(key)+suffix)
    def write(p,v):
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(v))
    def get(p):
        return json.loads(p.read_text())
    def save(p,v):
        write(p,dict(v,record_digest=digest(v)))
    study=NS(solve=solve,Request=lambda:None, other=lambda p:"r", case_seed=lambda *v:4,
             stage_counts=lambda s:(5,2), source_key=lambda *v:v, answer_domain=lambda i:{},
             Files=lambda *args:NS(read=stored))
    class Study:
        def receive(self, ph, method, it, prov, lv, ar, b, full, ref, reason):
            if method!="offline": return "online"
            key=(ph,method,it["id"],17,prov,"r",lv,ar,ref)
            if leaf("pairs",key).exists(): return {"row_digest":"rawref"}
            orig=b["text"]
            decision=dict(action=rules,cut_char=cut)
            write(leaf("decisions",key),dict(key=list(key),original_prefix_sha=mod.sha(orig),result=decision))
            m=models["r"]
            old=study.solve(m,item,{},"full" if ar=="on" else 0,"instr"+orig)
            raw.update(record_digest="rawref",receiver_raw=old)
            pair.update(original_record="rawref",original_delivered=True,corrected_delivered=not reject,
                        action=rules,review="verified_original_trace",prefix_tokens=len(orig) if rules=="keep" else cut)
            if rules=="cut" and not reject:
                out=(solve if cached else study.solve)(m,item,{},0 if ar=="off_B" else "full","instr"+orig[:cut])
                fn=tmp/"prior.json"
                write(fn,dict(raw=out,record_digest="raw2"))
                pair.update(receiver_file=str(fn),receiver_record="raw2",cut_sha=mod.sha(orig[:cut]))
            write(leaf("pairs",key),pair)
            return {"row_digest":"rawref"}
    study.Study=Study
    ns=NS(study=study, ROOT=tmp,N=tmp,Q=tmp,base=NS(read_json=get),
          past=NS(raw_file=get,save_trial=save,write=write),leaf=leaf,digest=digest,
          preserve=lambda m:nullcontext(),ctl=NS(request=request,think_prompt=lambda *v:"PROBLEM"),
          question_prompt=lambda *v:"", check_request=lambda *v:None,
          packet=lambda m,i,ar,t:("full" if ar=="on" else 0,"instr"+t,"instr"+t),
          exact_cut=lambda v,t,c,decode:(c,decode(v[:c])),
          require=lambda ok,msg:ok or (_ for _ in ()).throw(ValueError(msg)))
    reports=NS(export=lambda *args:None)
    monkeypatch.setattr(mod,"sync",lambda x:None)
    mod.install(ns,reports)
    instance=Study()
    instance.root=tmp
    instance.models=models
    instance.configs={"a":{"sampling":{"t":1}}}
    instance.store=NS(read=stored)
    args=(phase,method,item,"p",pct,arm,{"n":len(text),"text":text,"cost":cost},
          {"output":99999,"seconds":123456},"ref","natural")
    result=instance.receive(*args)
    if method!="offline":return result,counts
    key=(phase,method,item["id"],17,"p","r",pct,arm,"ref")
    rec=get(leaf("offline_intervals",key))
    previous_counts=counts.copy()
    assert instance.receive(*args)==result and counts==previous_counts
    assert study.solve is solve and "generate" not in vars(models["p"].model)
    return rec,counts


@pytest.mark.parametrize("pct",[25,50,75,100])
@pytest.mark.parametrize(("phase","arm"),[("offline_timed","off_B"),("fixed_receiver_on","on")])
def test_each_cutoff_captures_original_and_clean_on_exact_tokens(tmp_path,monkeypatch,pct,phase,arm):
    rec,counts=fake("cut",tmp_path,monkeypatch,pct=pct,phase=phase,arm=arm)
    r,s=rec["roles"]["original"],rec["roles"]["screened"]
    assert r["n"]==8*pct//100 and r["generated"]==r["n"]+2
    assert 0<s["n"]<r["n"] and s["generated"]==s["n"]+2
    assert r["first_pass_donor_us"]==r["n"]*100000 and s["first_pass_donor_us"]==s["n"]*100000
    for v in (r,s):
        raw=json.loads((tmp_path/v["raw"]).read_text())
        assert v["same_receiver_output"] and v["state"]=="measured"
        assert v["seconds"]==(raw["marks"]["end"]-raw["marks"]["start"])/1e9
    assert counts=={"donors":2,"receivers":2}


def test_clean_input_reuses_one_physical_request(tmp_path,monkeypatch):
    rec,counts=fake("keep",tmp_path,monkeypatch)
    assert rec["roles"]["original"]==rec["roles"]["screened"]
    assert counts=={"donors":1,"receivers":1}


def test_cached_corrected_receiver_is_actually_retimed(tmp_path,monkeypatch):
    rec,counts=fake("cut",tmp_path,monkeypatch,cached=True)
    assert rec["roles"]["screened"]["same_receiver_output"]
    assert counts=={"donors":2,"receivers":3}


def test_unmatched_donor_does_not_get_time_or_replace_real_answer(tmp_path,monkeypatch):
    rec,counts=fake("keep",tmp_path,monkeypatch,mismatch=True)
    r=rec["roles"]["original"]
    assert r["state"]=="different_donor_output" and r["seconds"] is None and r["correct"] is None
    assert counts["receivers"]==1


def test_no_screened_dispatch_has_no_transfer_credit(tmp_path,monkeypatch):
    rec,counts=fake("cut",tmp_path,monkeypatch,reject=True)
    assert rec["roles"]["screened"]=={"state":"not_delivered","seconds":None}
    assert counts["receivers"]==1


def test_unrelated_online_route_is_untouched_and_labels_differ(tmp_path,monkeypatch):
    assert fake("keep",tmp_path,monkeypatch,method="online")[0]=="online"
    assert ("original_clean_reviewed","original") in cohorts("keep","verified_original_trace")
    assert ("original_clean_screen_only","original") in cohorts("keep","automatic_unreviewed")
    assert "original_clean_reviewed" not in dict(cohorts("cut","verified_original_trace"))
    with pytest.raises(ValueError):mod.intervals(dict(start=0,donor_stop=7,receiver_start=4,end=9))


def test_report_keeps_unmatched_items_out_of_every_clock_comparison(tmp_path, monkeypatch):
    from offline_interval_report import install_report
    import receiver_self_ratio
    phase="offline_timed"
    rdir=tmp_path/"reports"/phase
    sdir=tmp_path/"stages"/phase
    rdir.mkdir(parents=True)
    sdir.mkdir(parents=True)
    def write(path, rows):
        with path.open("w",newline="") as f:
            w=csv.DictWriter(f,list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    manifest=[]
    rows=[]
    def leaf(folder,key):
        return tmp_path/(digest(list(key))+".json")
    outcomes = [("measured", True, True), ("different_donor_output", False, None),
                ("measured", False, False), ("measured", False, None)]
    for idx,(state,correct,same) in enumerate(outcomes):
        pk=f"i{idx}"
        rawid=f"r{idx}"
        key=(phase,"offline",pk,17,"p","r",25,"off_B","s"+pk)
        manifest.append(dict(row_digest=rawid,source_ref="s"+pk))
        base=dict(phase=phase,method="offline",item=pk,seed=17,provider="p",receiver="r",level=25,arm="off_B",
                  dataset="aime2025",original_record=rawid,original_delivered=True,cut_delivered=True)
        for p in ("original","cut","solo_full","solo_off"):
            base.update({p+"_correct":correct, p+"_generated":10, p+"_read":30, p+"_seconds":3})
        rows.append(base)
        m=dict(state=state,correct=correct,generated=12,seconds=4,input_tokens=20)
        if same is not None:
            m["same_receiver_output"] = same
        leaf("",key).write_text(json.dumps(dict(key=list(key),original_record=rawid,
             review="verified_original_trace",action="keep",roles={"original":m,"screened":m})))
    write(sdir/"paired-results.csv",manifest)
    write(rdir/"items.csv",rows)
    a=NS(ROOT=tmp_path,N=tmp_path,Q=tmp_path,leaf=leaf,past=NS(raw_file=lambda p:json.loads(p.read_text())),
         require=lambda ok,msg:ok or (_ for _ in ()).throw(ValueError(msg)))
    reports=NS(export=lambda phase,strict:17)
    install_report(a,reports)
    assert reports.export(phase,True)==17
    with (rdir/"offline-boundary-summary.csv").open(encoding="utf-8-sig") as f: groups=list(csv.DictReader(f))
    timed=[r for r in groups if r["population"]=="paired_continuous_clock" and r["cohort"]=="screened_reviewed"]
    assert len(timed)==3 and all((r["compared"],r["clock_measured"],r["clock_output_matched"],r["correct"])
                                 ==("1","3","1","1") for r in timed)
    whole=[r for r in groups if r["population"]=="all_delivered" and r["cohort"]=="screened_reviewed"]
    assert len(whole)==3 and all((r["compared"],r["correct"])==("4","1") for r in whole)
    def with_controls(audit, raw):
        for row in raw:
            yield dict(row, own_review=row["review"], own_delivered=True, own_wall_seconds=8,
                       own_correct=True, own_generated=5)
    monkeypatch.setattr(receiver_self_ratio, "comparison_rows", with_controls)
    receiver_self_ratio.export(a,rdir,True)
    with (rdir/"receiver-own-ratio-summary.csv").open(encoding="utf-8-sig") as f:
        own = [r for r in csv.DictReader(f) if r["cohort"] == "screened_reviewed"]
    assert {r["sample"]:r["paired"] for r in own} == {
        "same_delivered_items":"4", "same_continuously_timed_items":"1"}

    from refresh_offline_reports import refresh
    live = tmp_path/"verified-live"
    live.mkdir()
    original_input = (rdir/"items.csv").read_bytes()
    original_summary = (rdir/"offline-boundary-summary.csv").read_bytes()
    assert refresh(a,live) == {"compared_conditions":4, "final":False}
    assert (live/"offline-boundary-summary.csv").read_bytes() == original_summary
    assert (rdir/"items.csv").read_bytes() == original_input
    with pytest.raises(ValueError, match="incomplete"):
        refresh(a,live,complete=True)

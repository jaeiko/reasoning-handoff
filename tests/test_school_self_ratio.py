from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments/school_gpu_20261129/continuous_time"))
import receiver_self_ratio as own
import school_phase_order as order
import school_token_ratios as token
import archived_fixed_requests as archived


@pytest.mark.parametrize("action",["cut","keep"])
def test_own_prefix_uses_receiver_as_both_models_and_is_reused(tmp_path,monkeypatch,action):
    item = {"id":"a/7","dataset":"aime2025"}
    cache = {}
    calls = []
    tok = NS(decode=lambda v, **kw: "".join(map(chr,v)))
    s = dict(record_digest="a",trace_tokens=8,stop="natural",cuts={"50":{"text":"1234","n":4,"cost":{"seconds":0.4}}},
             token_us=[100000*i for i in range(1,9)],stages=[dict(model="8b",generation={"ids":list(map(ord,"12345678"))})])
    def read(role,key):
        assert role=="sources" and key==("offline","a/7","8b","full")
        return s
    def save(path,record):
        path.touch()
        cache[path]=dict(record,record_digest="result")
    def leaf(role,key,suffix):
        if role == "receiver_self_packets":
            return tmp_path/("packet-"+str(key[-2])+".gz")
        assert key[1:] == ("a/7",17,"8b",50,"off_B")
        return tmp_path/"saved.gz"
    def fresh(a,solve,instance,it,donor,arm,source,n,text,*,receiver_key):
        assert donor==receiver_key=="8b" and arm=="off_B" and text=="1234"[:n]
        calls.append(n)
        return dict(state="measured",seconds=9,receiver_raw=dict(status="completed",evaluation={"correct":True},
                                                                  stages=[{"prompt":"checked"}],seconds=0.5))
    a=NS(N=tmp_path,ROOT=tmp_path,study=NS(source_key=lambda m,it,k,l:(m,it["id"],k,l),solve=None,stage_counts=lambda s:(10,2)),
         past=NS(raw_file=cache.__getitem__,save_trial=save),leaf=leaf,references=lambda:{},
         decision=lambda *args:dict(action=action,cut_char=2,review="test"),exposure_audit=None,
         exact_cut=lambda ids,text,n,decode:(n,decode(ids[:n])), preserve=lambda _:nullcontext(),
         packet=lambda *args:(0,"wrapped","checked"),check_request=lambda *args:None)
    monkeypatch.setattr(own.clock,"fresh",fresh)
    inst=NS(root=tmp_path,store=NS(read=read),models={"8b":NS(tokenizer=tok)},configs={"aime2025":{}})
    with pytest.raises(ValueError,match="missing"):
        own.ensure(a,inst,item,"8b",50,True)
    rec=own.ensure(a,inst,item,"8b",50,False)
    assert rec["roles"]["original"]["generated"]==6
    assert own.ensure(a,inst,item,"8b",50,True)==rec
    assert calls==([4,2] if action=="cut" else [4])


def test_ten_steps_waits_for_ordinary_continuation(tmp_path):
    base=tmp_path/"bidirectional-followup-integrity-v7"
    def complete(path,n):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(dict(finished=True,rows=n)))
    fixed=base/"priority-1129/stages/fixed_receiver_on/status.json"
    calls=[]
    def runner(argv,cwd,check):
        assert argv[-2:]==["phase","fixed_receiver_on"] and check
        calls.append(argv)
        complete(fixed,1400)
    with pytest.raises(RuntimeError,match="incomplete"):
        order.enter(tmp_path,"ten_steps",runner)
    for stage,n in [("aime_online",180),("offline_timed",800),("mmlupro_online_off",420)]:
        complete(base/"stages"/stage/"status.json",n)
    order.enter(tmp_path,"ten_steps",runner)
    order.enter(tmp_path,"ten_steps",runner)
    assert len(calls)==1
    complete(fixed,1399)
    with pytest.raises(ValueError):
        order.enter(tmp_path,"ten_steps",runner)


def test_percentage_selects_original_token_count_even_mid_sentence(tmp_path):
    ids=list(range(20))
    modes=[]
    def cut(seq,tok,ratio,mode):
        modes.append(mode)
        n=int(len(seq)*ratio) if mode=="token" else 2
        return {"tokens":n,"text":str(seq[:n])}
    row={"record_digest":"r","trace_tokens":20,"cuts":{"25":dict(n=5,text=str(ids[:5]),cost={"output":5,"seconds":0.5})},
         "key":["offline","i",17,"8b","full"],"stop":"closed","stages":[{"generation":{"ids":ids}}],
         "token_us":[100000*i for i in range(1,21)]}
    study=NS(cut_trace=cut,Study=type("Study",(),{"source":lambda *args:row}),RATIOS=(25,),NoUsablePrefixError=ValueError)
    m=NS(study=study,leaf=lambda *args:tmp_path/"receipt",past=NS(write=lambda p,v:p.write_text(json.dumps(v))),
         digest=lambda v:"digest",require=lambda ok,msg: None if ok else pytest.fail(msg))
    token.install(m)
    assert study.cut_trace(ids,None,0.25,"sentence_budget")["tokens"]==5
    inst=study.Study()
    inst.models={"8b":NS(tokenizer=None)}
    inst.source({"id":"i"},"8b","offline","full")
    summary=json.loads((tmp_path/"receipt").read_text())
    assert summary["ratios"]["25"]==dict(target=5,delivered=5,actual_percent=25,timestamp_us=500000,unicode_adjustment=0)
    assert modes==["token","token"]


def test_archive_reuse_rejects_changed_seed_prompt_budget_and_score():
    model=NS(tokenizer=NS(encode=lambda *a,**k:[1,2]))
    item=dict(id="a/1",dataset="aime2025",answer="16")
    evaluation=dict(answer="016",correct=True,output_contract_valid=True)
    stage=dict(name="receiver_solve",model="8b",prompt="P",sampling={},seed=111,input_tokens=2,
               request_seconds=0.3,thinking_budget=None,budget=32,
               generation=dict(input_tokens=2,output_tokens=1,ids=[71]))
    r=dict(stages=[stage],evaluation=evaluation,record_digest="authentic")
    a=NS(study=NS(other=lambda _: "8b",case_seed=lambda *args:111),
         ctl=NS(evaluate_output=lambda *args:evaluation.copy()),packet=lambda *args:(0,"wrapped","P"),
         require=lambda ok,msg:None if ok else (_ for _ in ()).throw(ValueError(msg)))
    inst=NS(models={"8b":model},configs={"aime2025":{"sampling":{},"answer_tokens":32}})
    raw,_=archived.receiver_result(a,inst,item,"4b","proof",r)
    assert raw["archive_record"]=="authentic" and raw["seconds"]==0.3
    for k,v in (("seed",112),("prompt","P "),("budget",31),("thinking_budget",2048),
                ("request_seconds",float("inf")),("request_seconds",-1)):
        assert archived.receiver_result(a,inst,item,"4b","proof",dict(r,stages=[dict(stage,**{k:v})])) is None
    with pytest.raises(ValueError,match="rescoring"):
        archived.receiver_result(a,inst,item,"4b","proof",dict(r,evaluation=dict(evaluation,correct=False)))


def test_archived_online_trace_is_the_emitted_prefix_plus_optional_end_marker():
    tok=NS(encode=lambda text,**kw:[0],decode=lambda ids,**kw:"".join(map(chr,ids)))
    m=NS(tokenizer=tok,spec=NS(closing="</think>"))
    a=NS(ctl=NS(find_sequence=lambda seq,close:seq.index(0) if 0 in seq else -1),
         require=lambda ok,msg:None if ok else (_ for _ in ()).throw(ValueError(msg)))
    saved={"ids":[65,66],"text":"AB","natural_close":True}
    record={"stages":[{"generation":{"ids":[65,66,0]}}],"donor_thought":saved}
    assert archived.original_thought(a,m,record)==([65,66],True)
    record["stages"][0]["generation"]["ids"].append(68)
    with pytest.raises(ValueError):
        archived.original_thought(a,m,record)


@pytest.mark.parametrize(("emitted","natural","finish","valid"), [
    (1024,False,"length",True), (237,True,"think_closed",True), (237,False,"length",False),
    (1025,True,"think_closed",False), (512,False,"eos",False)])
def test_archived_online_source_requires_actual_cutoff_or_model_closure(monkeypatch,emitted,natural,finish,valid):
    item = dict(id="m/1",dataset="mmlupro")
    stage = dict(budget=1024,request_seconds=3,generation=dict(ids=[7]*emitted,output_tokens=emitted,
                 input_tokens=10,finish_reason=finish))
    model = NS(tokenizer=None,spec=None)
    a = NS(ctl=NS(think_prompt=lambda *args:"question"),question_prompt=lambda *args:"",
           study=NS(cut_trace=lambda ids,*args:dict(text="text",tokens=len(ids)),cost=lambda *args:args),
           exposure_audit=None,decision=lambda *args:{"action":"keep"})
    monkeypatch.setattr(archived,"verified_stage",lambda *args:True)
    monkeypatch.setattr(archived,"original_thought",lambda *args:([7]*(emitted-int(natural)),natural))
    monkeypatch.setattr(archived,"receiver_result",lambda *args:True)
    record = dict(stages=[stage,{}],record_digest="r",observed_wall_seconds=4)
    instance = NS(models={"p":model},configs={"mmlupro":{}})
    assert (archived.clean_online_source(a,instance,item,"p",1024,record) is not None) == valid


@pytest.mark.parametrize(("total","reusable"), [(5.45,True),(5.2,False),(None,False),(float("inf"),False)])
def test_bad_archive_clock_falls_through_to_normal_execution(tmp_path,total,reusable):
    item = dict(id="m/1",dataset="mmlupro")
    record = dict(condition={"answer_transition":"stop_instruction"},status="completed",
                  stages=[{"request_seconds":5},{"request_seconds":.3}],observed_wall_seconds=total)
    target = tmp_path/"mmlupro"/"records"/"key.json"
    target.parent.mkdir(parents=True)
    target.touch()
    ns = NS(study=NS(other=lambda _: "r"),ctl=NS(case=lambda *args,**kw:{}),digest=lambda _:"key",
            past=NS(raw_file=lambda _:record),require=lambda match,msg:None if match else pytest.fail(msg))
    assert (archived.historical(ns,NS(archive=tmp_path),item,"p","online",1024) is not None) == reusable

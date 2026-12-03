"""Reuse a verified historical B request. The original receipt keeps its original timestamp."""
from math import isfinite


def valid_seconds(seconds):
    return type(seconds) in (int, float) and isfinite(seconds) and seconds > 0


def sequential_clock(stages, elapsed):
    durations = [stage.get("request_seconds") for stage in stages]
    return valid_seconds(elapsed) and all(valid_seconds(t) for t in durations) and sum(durations) <= elapsed


def historical(a, instance, item, provider, method, level):
    receiver = a.study.other(provider)
    if method == "online":
        cond = a.ctl.case(item,17,"online",receiver,0,provider,donor_budget=level)
    elif method == "offline":
        cond = a.ctl.case(item,17,"offline_trace",receiver,0,provider,level/100)
    else:
        return None
    cond["answer_transition"]="stop_instruction"
    path = instance.archive/item["dataset"]/"records"/(a.digest(cond)+".json")
    if not path.is_file():
        return None
    record = a.past.raw_file(path)
    a.require(record["condition"]==cond,"historical condition identity changed")
    stages=record.get("stages") or []
    if record["status"]!="completed" or len(stages)!=(2 if method=="online" else 1):
        return None
    if method=="online" and not sequential_clock(stages, record.get("observed_wall_seconds")):
        return None
    if record.get("quality_flags"):
        return None
    return record


def verified_stage(a, stage, who, item, model, cfg, prompt, name):
    generation=stage["generation"]
    return (stage["model"]==who and stage["name"]==name and stage["prompt"]==prompt and
            stage["sampling"]==cfg["sampling"] and stage["seed"]==a.study.case_seed(17,item["id"],who) and
            stage["input_tokens"]==generation["input_tokens"]==len(model.tokenizer.encode(prompt,add_special_tokens=False))
            and len(generation["ids"])==generation["output_tokens"] and valid_seconds(stage.get("request_seconds")))


def receiver_result(a, instance, item, provider, text, record):
    target=a.study.other(provider)
    model=instance.models[target]
    cfg=instance.configs[item["dataset"]]
    stage=record["stages"][-1]
    budget,wrapped,prompt=a.packet(model,item,"off_B",text)
    if not verified_stage(a,stage,target,item,model,cfg,prompt,"receiver_solve"):
        return None
    if stage["thinking_budget"] is not None or stage["budget"]!=cfg["answer_tokens"] or budget!=0:
        return None
    e=record["evaluation"]
    rescored=a.ctl.evaluate_output(stage["generation"],item,True,True)
    a.require(rescored["output_contract_valid"] and
              all(rescored[k]==e[k] for k in ("answer","correct","output_contract_valid")),
              "rescoring the historical response text changed its outcome")
    predicted,gold=str(e.get("answer")).strip(),str(item["answer"]).strip()
    valid=(int(predicted)==int(gold) if item["dataset"]=="aime2025" and predicted.isdigit() and gold.isdigit()
           else predicted==gold)
    a.require(bool(e["correct"])==valid,"historical receiver score disagrees with its actual answer")
    return dict(status="completed",evaluation=e,answer_evaluation=record.get("answer_evaluation"),
                stages=[stage],flags=[],observations=record.get("observations",[]),additional_trace=None,
                seconds=stage["request_seconds"],archive_record=record["record_digest"]),wrapped


def original_thought(a, model, record):
    stage=record["stages"][0]
    emitted=stage["generation"]["ids"]
    stop=model.tokenizer.encode(model.spec.closing,add_special_tokens=False)
    pos=a.ctl.find_sequence(emitted,stop)
    natural=pos>=0
    ids=emitted[:pos] if natural else emitted
    saved=record["donor_thought"]
    a.require((not natural or pos+len(stop)==len(emitted)) and ids==saved["ids"] and
              natural==saved["natural_close"] and
              model.tokenizer.decode(ids,skip_special_tokens=False)==saved["text"],
              "archived donor text differs from the tokens it emitted")
    return ids,natural


def clean_online_source(a, instance, item, provider, cap, record):
    stage=record["stages"][0]
    model=instance.models[provider]
    cfg=instance.configs[item["dataset"]]
    prompt=a.ctl.think_prompt(model.tokenizer,model.spec,a.question_prompt(item,3),"")
    if stage["budget"]!=cap or not verified_stage(a,stage,provider,item,model,cfg,prompt,"donor_thought"):
        return None
    gen=stage["generation"]
    ids,natural=original_thought(a,model,record)
    if not ids or gen["output_tokens"] > cap:
        return None
    if not natural and (gen["finish_reason"] != "length" or gen["output_tokens"] != cap):
        return None
    cut=a.study.cut_trace(ids,model.tokenizer,1.0,"token")
    if receiver_result(a,instance,item,provider,cut["text"],record) is None:
        return None
    if a.decision(cut["text"],item,a.exposure_audit,None)["action"]!="keep":
        # A new donor pass supplies missing timestamps before the exposure.
        return None
    cost=a.study.cost(gen["input_tokens"],gen["output_tokens"],stage["request_seconds"])
    return dict(stages=[stage],cuts={str(cap):dict(n=cut["tokens"],text=cut["text"],cost=cost)},
                stop="natural" if natural else "planned_budget",full_cost=cost,
                source_origin="verified_historical_online_request",archive_record=record["record_digest"],
                archived_pipeline_seconds=record["observed_wall_seconds"])


def install(a, native_receive):
    previous_source,previous_receive=a.study.Study.source,a.study.Study.receive
    def source(instance,item,provider,method,level):
        if item["dataset"]=="mmlupro" and method=="online":
            key=a.study.source_key("online",item,provider,level)
            if not instance.store.path("sources",key).exists():
                past=historical(a,instance,item,provider,method,level)
                saved=clean_online_source(a,instance,item,provider,level,past) if past else None
                if saved is not None:
                    return instance.store.save("sources",key,saved)
        return previous_source(instance,item,provider,method,level)

    def receive(instance,phase,method,item,provider,level,arm,point,full_cost,ref,reason):
        args=(instance,phase,method,item,provider,level,arm,point,full_cost,ref,reason)
        if phase not in ("offline_timed","mmlupro_online_off") or arm!="off_B" or not (point or {}).get("text"):
            return previous_receive(*args)
        receiver=a.study.other(provider)
        key=(phase,method,item["id"],17,provider,receiver,level,arm,ref)
        if instance.store.path("results",key).exists() or a.leaf("decisions",key).exists():
            return previous_receive(*args)
        past=historical(a,instance,item,provider,method,level)
        saved=receiver_result(a,instance,item,provider,point["text"],past) if past else None
        if saved:
            raw,wrapped=saved
            original_solve=a.study.solve
            def reuse(m,it,cfg,budget,prefix):
                a.require(m is instance.models[receiver] and it["id"]==item["id"] and budget==0
                          and cfg==instance.configs[it["dataset"]] and prefix==wrapped,
                          "attempted to reuse a different receiver request")
                return raw
            # Import the actual older answer before retrospective exposure review. It must
            # never receive a new timestamp or be claimed as a prospective trial.
            a.study.solve=reuse
            try:
                native_receive(*args)
            finally:
                a.study.solve=original_solve
            rec=instance.store.read("results",key)
            a.require(rec["receiver_raw"]["archive_record"]==past["record_digest"],"historical answer lost its source")
            evidence=dict(key=list(key),archived=past["record_digest"],result=rec["record_digest"],
                          receiver_request_seconds=raw["seconds"],generated=raw["stages"][0]["generation"]["output_tokens"],
                          original_end_to_end_seconds=past["observed_wall_seconds"] if method=="online" else None)
            a.past.write(a.leaf("verified_historical_requests",key),dict(evidence,record_digest=a.digest(evidence)))
        return previous_receive(*args)
    a.study.Study.source,a.study.Study.receive=source,receive

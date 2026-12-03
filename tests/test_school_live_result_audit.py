from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/school_gpu_20261129/continuous_time"))
from choice_context import refine
from live_result_audit import Audit, human_report, matched, offline_outcomes, queue_fields, scored, token_counts, verify_times
from report_elapsed import annotate, clock_for_match, summary_time


def decision(text, spans):
    evidence = []
    for fragment, pattern, context in spans:
        at = text.index(fragment)
        evidence.append(dict(start_char=at,end_char=at+len(fragment),pattern=pattern,context=context))
    return {"screen_policy":"choice_context_v2","action":"cut","cut_char":min(x["start_char"] for x in evidence),
            "evidence":evidence}


@pytest.mark.parametrize("text,letter", [
    ("First, I need to recall the law.", "I"),
    ("I’m thinking.", "I"),
    ("The choices are A through J.", "A"),
    ("The variables A, B, C are in registers.", "B"),
    ("The force is N * I * B * A, in SI units.", "A"),
    ("Use HA ⇌ H+ + A⁻.", "A⁻"),
])
def test_descriptive_mentions_do_not_cut(text, letter):
    at = text.index(letter)
    result = {"screen_policy":"choice_context_v2","evidence":[dict(start_char=at,end_char=at+1,
              pattern="standalone_option_label",context="unreviewed_mention")]}
    assert refine(text,result)["cut_char"] is None


def test_explicit_choice_survives_earlier_pronoun_and_overlapping_evidence():
    text = "I think the answer is I."
    marks = decision(text, [("I","standalone_option_label","unreviewed_mention"),
                            ("answer is I","answer_selection","selection")])
    assert refine(text,marks)["cut_char"] == text.index("answer")
    text = "The answer is I think this is right."
    marks = decision(text,[("I","standalone_option_label","unreviewed_mention"),("answer is I","answer_selection","selection")])
    assert refine(text,marks)["cut_char"] == text.index("answer")
    frozen = {"review":"verified_original_trace","cut_char":9,"action":"cut"}
    assert refine(text,frozen) is frozen


def test_raw_answer_cost_and_time():
    item = {"answer":"016","dataset":"aime2025"}
    stage = {"generation":{"text":"<answer>75</answer></think>\n<answer>16</answer>","ids":[12,17],
                           "output_tokens":2,"input_tokens":800},"input_tokens":800}
    raw = {"status":"completed","stages":[stage],"evaluation":{"correct":True,"answer":"16"}}
    assert scored(raw,item) and token_counts([stage]) == (800,2)
    with pytest.raises(ValueError, match="official"):
        scored(raw,dict(item,answer="15"))
    stage["generation"]["output_tokens"] += 800
    with pytest.raises(ValueError, match="emitted"):
        token_counts([stage])
    row = dict(marks=dict(start=100,donor_stop=160,receiver_start=170,end=200), donor_seconds=60e-9,
               handoff_seconds=10e-9, receiver_seconds=30e-9, seconds=100e-9)
    verify_times(row)
    with pytest.raises(ValueError, match="wrong measured"):
        verify_times(dict(row,seconds=60))


def test_replay_changes_need_review_while_an_empty_screened_prefix_is_a_non_delivery():
    key = ["offline_timed", "offline", "aime2025/test/14", 17, "qwen3_8b", "qwen3_4b", 50, "off_B", "digest"]
    roles = {"original":{"state":"measured", "same_receiver_output":True}, "screened":{"state":"not_delivered"}}
    assert offline_outcomes(key, roles) == dict(key=key, status="checked", outcomes={"original":"measured", "screened":"not_delivered"})
    for row, expected in [({"state":"measured", "same_receiver_output":False}, "different_receiver_output"),
                          ({"state":"different_donor_output"}, "different_donor_output"),
                          ({"state":"receiver_not_dispatched"}, "receiver_not_dispatched")]:
        outcome = offline_outcomes(key, dict(roles, original=row))
        assert outcome["status"] == "needs_review" and outcome["outcomes"]["original"] == expected
    with pytest.raises(ValueError, match="unknown offline"):
        offline_outcomes(key, dict(roles, original={"state":"unrecognized"}))


def test_self_ratio_control_checks_original_time_and_output_count(tmp_path):
    from types import SimpleNamespace
    key = ["receiver-self-ratio-v1", "aime2025/test/14", 17, "m4", 25, "off_B"]
    ids = [1,2,3,4]
    source = dict(record_digest="src",trace_tokens=4,token_us=[10,20,30,40],cuts={"25":{"n":1,"text":"1"}},
                  stages=[{"generation":{"ids":ids}}])
    stage = dict(model="m4", seed=4, prompt="question + 1",input_tokens=15,
                 generation={"ids":[9],"output_tokens":1,"input_tokens":15,"text":"<answer>8</answer>"})
    receiver = dict(status="completed", stages=[stage], evaluation=dict(answer="8",correct=True))
    clock = dict(state="measured", seconds=1.,donor_seconds=.5,handoff_seconds=.25,receiver_seconds=.25,
                 marks=dict(start=0,donor_stop=500000000,receiver_start=750000000,end=1000000000), generated=2,receiver_raw=receiver)
    packet = dict(key=[key[0],key[1],17,"m4","off_B","src",1,"1"],record_digest="packet",result=dict(measurement=clock))
    entry = dict(raw="packet",raw_digest="packet",prefix_tokens=1,original_boundary_seconds=.00001,answer_tokens=1,
                 correct=True,generated=2,measurement={"state":"measured","seconds":1.})
    row = dict(key=key,source="src",decision={"action":"keep"},roles={"original":entry,"screened":{"same_as":"original"}})
    path=tmp_path/"control"
    audit=Audit.__new__(Audit)
    audit.a=SimpleNamespace(ROOT=tmp_path,past=SimpleNamespace(raw_file=lambda p: {path:row,tmp_path/"packet":packet}[p]),
        study=SimpleNamespace(source_key=lambda *args: "key",case_seed=lambda *args:4),leaf=lambda *args:path,
        sha=lambda text:text,packet=lambda *args:(0,"1","question + 1"))
    audit.items={key[1]:{"id":key[1],"dataset":"aime2025","answer":"8"}}
    audit.store=SimpleNamespace(read=lambda *args:source)
    audit.model=lambda m: SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda values,**kw:"".join(map(str,values))))
    assert audit.own_ratio(path)["outcomes"] == {"original":"measured","screened":"measured"}
    entry["original_boundary_seconds"] = .00004
    with pytest.raises(ValueError, match="wrong control boundary"):
        audit.own_ratio(path)
    entry.update(original_boundary_seconds=.00001,generated=17)
    with pytest.raises(ValueError, match="wrong control boundary"):
        audit.own_ratio(path)


def test_cohort_excludes_unmatched_items_and_rejects_duplicates():
    rows, controls = [], {}
    metrics = dict(donor_output=5,receiver_output=2,generated=7,donor_seconds=2,receiver_seconds=1,seconds=3,
                   correct=True)
    for model in ("4B","8B"):
        controls[model] = {i:metrics for i in ("one","two")}
        for i in controls[model]:
            for arm, roles, cap in (("solo",["solo"],None),("off_B",["original","preanswer"],8192)):
                if (model,i,arm) != ("4B","two","solo"):
                    rows.append(dict(metrics,item=i,receiver=model,arm=arm,roles=roles,cap=cap,status="measured"))
    assert matched(rows,controls,8192)["items"] == ["one"]
    assert len(matched(rows,controls,8192)["rows"]) == 8
    capped = {(m,8192):dict(v) for m,v in controls.items()}
    strict = matched(rows,controls,8192,{"one"},capped)
    assert len(strict["rows"]) == 10
    summary = dict(at="2026-12-02T22:01:00",counts={"aime":{"measured":4}},planned=8,unloaded=0,
                   queue="running",stage="aime_wall_all",errors={})
    assert "같은 토큰 상한" in human_report(summary,{8192:strict}).decode()
    with pytest.raises(ValueError, match="duplicate"):
        matched(rows+[rows[0]],controls,8192)


def test_use_observed_clock_only_for_identical_requests(monkeypatch):
    stage = dict(model="4B",prompt="q",seed=4,sampling={"temp":1},budget=9,thinking_budget=None,
                 generation={"ids":[1,4]},request_seconds=5)
    rx = dict(stage,model="8B",prompt="q+trace",request_seconds=.3)
    archived = dict(stages=[stage,rx],observed_wall_seconds=5.45)
    assert clock_for_match(archived,[stage],[rx]) == 5.45
    with pytest.raises(ValueError, match="end-to-end clock"):
        clock_for_match(dict(archived, observed_wall_seconds=5.2),[stage],[rx])
    assert clock_for_match(archived,[dict(stage,generation={"ids":[1,5]})],[rx]) is None
    assert clock_for_match(archived,[stage],[dict(rx,prompt="q+different")]) is None
    key = ("mmlupro_online_off","online","mmlupro/0",17,"4B","8B",256,"off_B","ref")
    monkeypatch.setattr("report_elapsed.archival_elapsed", lambda key, record:5.45)
    row = dict(original_seconds=5.3,cut_seconds=5.3)
    pair = dict(original_delivered=True,original_record="old",action="keep",corrected_delivered=True)
    annotate(row,key,pair)
    assert row["original_seconds"] == row["cut_seconds"] == 5.45
    assert row["original_model_seconds"] == 5.3 and summary_time([row],"cut")[1] == 5.45
    shorter = dict(original_seconds=5.3,cut_seconds=1.2,cut_time_basis="measured_token_timestamp_plus_receiver")
    annotate(shorter,key,dict(pair,action="cut"))
    assert shorter["cut_seconds"] == 1.2 and summary_time([shorter,row],"cut") == ("mixed_or_missing",None)


def test_queue_completion_has_no_required_stage_and_an_interruption_is_visible(tmp_path):
    status = {"pid":42,"state":"completed"}
    assert queue_fields(status,tmp_path) == dict(queue="completed",stage=None,supervisor_alive=False,needs_attention=False)
    running = dict(status,state="running",stage="offline_timed")
    assert queue_fields(running,tmp_path)["needs_attention"]
    (tmp_path/"42").mkdir()
    assert not queue_fields(running,tmp_path)["needs_attention"]

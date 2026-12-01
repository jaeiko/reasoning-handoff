"""Check the exact installed Qwen prompts on CPU, including a mid-sentence transfer."""
import sys
from pathlib import Path
from types import SimpleNamespace


def check(root):
    sys.path.insert(0,str(root/"b-only-1130-v1"))
    import b_only_run
    from transformers import AutoTokenizer
    a, _, _ = b_only_run.bind()
    import continue_saved
    from offline_interval_report import write_csv
    import records_report, future_checks, offline_intervals, receiver_self_ratio, school_token_ratios
    a.install()
    future_checks.install(a,records_report)
    offline_intervals.install(a,records_report)
    receiver_self_ratio.install(a,records_report)
    school_token_ratios.install(a)
    data = a.base.setup()[0]
    phrase = "Considering the limited time by the user, I have to give the solution based on the thinking directly now."
    a.require(a.ctl.STOP_INSTRUCTION == phrase, "the professor's exact sentence changed")
    rows = []
    for key in a.study.MODEL_KEYS:
        spec = a.study.MODELS[key]
        tokenizer = AutoTokenizer.from_pretrained(spec.repo,revision=spec.revision,local_files_only=True,
                                                  trust_remote_code=False)
        m = SimpleNamespace(spec=spec,tokenizer=tokenizer)
        text = "This is the first step. " + " Now substitute the value in the expression"*25
        ids = tokenizer.encode(text,add_special_tokens=False)
        for pct in a.study.RATIOS:
            cut = a.study.cut_trace(ids,tokenizer,pct/100,"sentence_budget")
            a.require(cut["tokens"] == len(ids)*pct//100 and cut["token_ids"] == ids[:cut["tokens"]],
                      "installed worker does not use the original token ratio")
            for dataset in ("aime2025","mmlupro"):
                item = data[dataset][0]
                for arm in ("off_B","on"):
                    budget, _, prompt = a.packet(m,item,arm,cut["text"])
                    tail = prompt.rsplit("<think>\n",1)[1]
                    a.require(tail.startswith(cut["text"]) and
                        ((arm == "off_B" and budget == 0 and tail.count(phrase)==1 and
                          tail.endswith(phrase+"\n</think>\n\n")) or
                         (arm == "on" and budget == "full" and tail==cut["text"]+"\n" and "</think>" not in tail)),
                        "installed receiver prompt does not match its mode")
                    rows.append(dict(model=key,dataset=dataset,percent=pct,arm=arm,prompt_sha=a.sha(prompt),
                                     trace_tokens=len(ids),sent=cut["tokens"]))
    a.require(continue_saved.ORIGINS[continue_saved.FIXED] == ("aime_online","offline_timed","mmlupro_online_off"),
              "ordinary continuation has an unmet dependency")
    write_csv(root/"protocol-audit-1201-v1"/"verified-prompts.csv",rows)


if __name__ == "__main__":
    check(Path(sys.argv[1]))

"""Verify legacy requests on the school host, then add vetted reuse to the fixed-cut worker."""
import argparse
from collections import Counter
import fcntl
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from activate_offline_intervals import encoded, h, put, read

HERE=Path(__file__).resolve().parent


def preflight(a):
    from transformers import AutoTokenizer
    from archived_fixed_requests import historical, receiver_result, clean_online_source, original_thought
    import future_checks
    data,cfg,_,_=a.base.setup()
    models={k:SimpleNamespace(spec=a.study.MODELS[k],tokenizer=AutoTokenizer.from_pretrained(
        a.study.MODELS[k].repo,revision=a.study.MODELS[k].revision,local_files_only=True,
        trust_remote_code=False)) for k in a.study.MODEL_KEYS}
    instance=SimpleNamespace(archive=a.base.ARCHIVE,models=models,configs=cfg)
    a.decision=future_checks.future_decision
    counts=Counter()
    for ds,items in data.items():
        for it in items:
            for p in a.study.MODEL_KEYS:
                receiver=a.study.other(p)
                oldsolo=a.ctl.baseline(it,17,p)
                f=instance.archive/ds/"records"/(a.digest(oldsolo)+".json")
                full=a.past.raw_file(f)
                trace=full.get("receiver_thought") or {}
                for method,levels in [("offline",a.study.RATIOS)]+([("online",a.study.CAPS[ds])] if ds=="mmlupro" else []):
                    for level in levels:
                        r=historical(a,instance,it,p,method,level)
                        if r is None:
                            continue
                        if method=="online":
                            ids,_=original_thought(a,models[p],r)
                            ratio=1.0
                        else:
                            ids=trace.get("ids") or []
                            ratio=level/100
                        if not ids:
                            continue
                        try:
                            cut=a.study.cut_trace(ids,models[p].tokenizer,ratio,"token")
                        except a.study.NoUsablePrefixError:
                            continue
                        saved=receiver_result(a,instance,it,p,cut["text"],r)
                        if saved:
                            counts[(ds,method,"receiver")]+=1
                        if method=="online" and clean_online_source(a,instance,it,p,level,r) is not None:
                            counts[(ds,method,"entire_request")]+=1
    a.require(counts["aime2025","offline","receiver"]==68 and counts["mmlupro","offline","receiver"]==171
              and counts["mmlupro","online","receiver"]>0, "reuse evidence differs from this school's archives")
    return {"/".join(k):v for k,v in sorted(counts.items())}


def apply(root):
    active=root/"paired-dispatch-1130-r1"
    saved=root/"protocol-audit-1201-v1"
    sys.path.insert(0,str(active))
    from deployment import verify
    sys.path.insert(0,str(root/"b-only-1130-v1"))
    import b_only_run
    with (saved/"install.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        parent=read(saved/"activation.json")
        manifest,worker=active/"release.json",active/"worker.py"
        release=verify()
        target=active/"archived_fixed_requests.py"
        content=(HERE/target.name).read_bytes()
        result_file=saved/"archive-reuse.json"
        if result_file.exists():
            result=read(result_file)
            if h(manifest.read_bytes())!=result["active_release"] or h(content)!=h(target.read_bytes()):
                raise ValueError("archive-reuse implementation changed")
            return result
        status=read(root/"b-only-1130-v1"/"status.json")
        if status["stage"]!="aime_wall_all" or h(manifest.read_bytes())!=parent["active_release"] or target.exists():
            raise ValueError("current stage or already-verified release changed")
        os.kill(status["pid"],0)
        a,_,_=b_only_run.bind()
        # Check source and receiver code before modifying the active worker.
        sys.path.insert(0,str(HERE))
        counts=preflight(a)
        old,oldrelease=worker.read_bytes(),manifest.read_bytes()
        s=old.decode()
        anchors={"    audit.install()":"    native_receive=audit.study.Study.receive\n    audit.install()",
                 "    if phase == 'offline_timed':":"    if phase in ('offline_timed','mmlupro_online_off'):\n        from archived_fixed_requests import install as install_reuse\n        install_reuse(audit,native_receive)\n    if phase == 'offline_timed':"}
        for lhs,rhs in anchors.items():
            # Only the top-level branch has exactly four leading spaces.
            lines=s.splitlines(keepends=True)
            if lines.count(lhs+"\n")!=1:raise ValueError("unexpected worker layout")
            s="".join(rhs+"\n" if l==lhs+"\n" else l for l in lines)
        compile(s,str(worker),"exec")
        put(saved/"before-reuse-worker.py",old);put(saved/"before-reuse-release.json",oldrelease)
        try:
            put(target,content);put(worker,s.encode());release["overlay"].update({target.name:h(content),
                worker.name:h(s.encode())});put(manifest,encoded(release));verify()
            result=dict(active_release=h(manifest.read_bytes()),parent_release=h(oldrelease),
                        counts=counts,live_pid=status["pid"],at=a.study.now(),effective_order=parent["effective_order"])
            put(result_file,encoded(result))
            return result
        except BaseException:
            put(worker,old);put(manifest,oldrelease);target.unlink(missing_ok=True);verify()
            raise


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("root",type=Path)
    print(apply(parser.parse_args().root))

"""Install time provenance in the school report without changing a GPU request or raw score."""
import fcntl
import os
from pathlib import Path
import sys

from activate_offline_intervals import encoded, h, put, read
from activate_online_continuation_clock import replace_one

HERE = Path(__file__).resolve().parent


def activate(root):
    audit = root / "paired-dispatch-1130-r1"
    school = root / "b-only-1130-v1"
    log = root / "choice-review-1202-v1"
    sys.path.insert(0,str(audit))
    from deployment import verify
    report, module, manifest = audit/"records_report.py", audit/"report_elapsed.py", audit/"release.json"
    receipt = log/"report-time.json"
    src = (HERE/module.name).read_bytes()
    with (log/"install.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        release = verify()
        if receipt.exists():
            if module.read_bytes() != src or "from report_elapsed import" not in report.read_text():
                raise ValueError("the school time columns have changed")
            return read(receipt)
        st = read(school/"status.json")
        os.kill(st["pid"],0)
        if st["stage"] != "aime_wall_all" or st["state"] != "running" or module.exists():
            raise ValueError("unexpected school state")
        original, original_manifest = report.read_bytes(), manifest.read_bytes()
        anchor = "        comparisons.append(common)"
        summary = "mean_seconds=mean(samples) if samples and len(samples)==len(both) else None"
        changed = replace_one(original,anchor,"        annotate(common,key,pair)\n"+anchor)
        changed = replace_one(changed,"import csv\n","import csv\nfrom report_elapsed import annotate, summary_time\n")
        changed = replace_one(changed,"            summary.append(", "            time_basis, seconds = summary_time(both,role)\n            summary.append(")
        changed = replace_one(changed,summary,"time_basis=time_basis,mean_seconds=seconds")
        compile(changed,str(report),"exec")
        put(log/"before-time-report.py",original)
        put(log/"before-time-release.json",original_manifest)
        try:
            put(module,src)
            put(report,changed)
            release["overlay"].update({report.name:h(changed),module.name:h(src)})
            put(manifest,encoded(release))
            verify()
            from records_report import annotate
            from report_elapsed import annotate as expected
            if annotate is not expected or read(school/"status.json")["pid"] != st["pid"]:
                raise ValueError("different school entry point")
            record = dict(release=h(manifest.read_bytes()),pid=st["pid"],phase=st["stage"],
                          original="verified observed end-to-end when both archived requests match",
                          cutoff="own measured segments",mixed_averages="withheld")
            put(receipt,encoded(record))
            return record
        except BaseException:
            put(report,original)
            put(manifest,original_manifest)
            module.unlink(missing_ok=True)
            verify()
            raise


if __name__ == "__main__":
    print(activate(Path(sys.argv[1]).resolve()),flush=True)

"""모든 집계를 실행해 화면과 results.txt에 쓴다. 문서와 다른 값이 있으면 종료 코드가 1이다."""
import contextlib
import io

import logiqa_dataset
import new_options
import gain_by_coverage
import finished_drafts
import rule_replay
from common import HERE, finish

out = io.StringIO()
try:
    with contextlib.redirect_stdout(out):
        for module in (logiqa_dataset, new_options, gain_by_coverage, finished_drafts, rule_replay):
            module.main()
            print()
        finish()
finally:
    print(out.getvalue(), end="")
    (HERE / "results.txt").write_text(out.getvalue(), encoding="utf-8")

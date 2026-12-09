"""Short probe of candidate review cues before the full run (results are diagnostic only, never pooled).

The 12/9 canary showed that cue v1 made the 8B receiver close its thinking at the first token on all
seven 4B prefixes of AIME Q9. This probe gives each candidate cue a small thinking budget on a few
saved prefixes and records whether the receiver keeps thinking and what it starts with.
"""
import fcntl
import json
import sys

import review_continue as rc
import study

BUDGET = 200
ITEMS = ('aime2025/test/9', 'aime2025/test/0', 'aime2025/test/1')
CELLS = (('online', 8192), ('offline', 50))
V2 = {
    rc.SMALL: ("\n\nWait, the reasoning so far was written by a smaller model, so it may contain mistakes. "
               "Before going further, let me re-check its approach and key calculations step by step, fix "
               "anything that is wrong, and then continue from there. First,"),
    rc.LARGE: ("\n\nThe reasoning so far was written by a stronger model, so its approach is most likely "
               "right. I will keep that approach, re-check only the last step, and then continue from "
               "where it stopped. Checking the last step:"),
}
NOTES = {
    # Added to the receiver's user turn, before the pinned answer-format instruction.
    rc.SMALL: ("Note: the reasoning already in your thinking was started by a smaller model (Qwen3-4B) and may "
               "contain mistakes. Before continuing it, check its approach and key calculations, fix any error "
               "you find, and then finish the solution."),
    rc.LARGE: ("Note: the reasoning already in your thinking was started by a stronger model (Qwen3-8B). Keep "
               "its approach, check only its last step, and then finish the solution."),
}
NONE = {rc.SMALL: '', rc.LARGE: ''}
CANDIDATES = {
    'v1': dict(cue=rc.CUES, note=NONE),
    'v2': dict(cue=V2, note=NONE),
    'v3': dict(cue={
        rc.SMALL: ("\n\nWait, before going further I should double-check the work so far, because the earlier "
                   "steps may contain mistakes. Let me re-verify the approach and the key calculations step by "
                   "step, fix anything that is wrong, and then continue. First,"),
        rc.LARGE: ("\n\nThe approach so far looks sound, so I will keep it. Let me double-check only the last "
                   "step and then continue from where I stopped. The last step"),
    }, note=NONE),
    'u1': dict(cue=NONE, note=NOTES),
    'u2': dict(cue=V2, note=NOTES),
}
# The user's proposed wording (12/9): check the direction against the problem, keep it if right,
# otherwise find the error, redo from there and answer. v4 ends mid-sentence, v4s ends with a period.
V4 = {
    rc.SMALL: ("\n\nBefore continuing, let me first check whether the reasoning so far has been heading in the "
               "right direction for this problem, checking each step carefully. If it is correct, I will take "
               "it over and continue from where it stopped. If it is wrong, I will find where it went wrong, "
               "redo the reasoning from that point, and then give the answer. Checking it against the problem, "
               "first,"),
    rc.LARGE: ("\n\nBefore continuing, let me first briefly check whether the reasoning so far has been heading "
               "in the right direction for this problem; it is most likely right. If it is correct, I will take "
               "it over and continue from where it stopped. If it is wrong, I will find where it went wrong, "
               "redo the reasoning from that point, and then give the answer. Checking it against the problem, "
               "first,"),
}
CANDIDATES['v4'] = dict(cue=V4, note=NONE)
CANDIDATES['v4s'] = dict(cue={k: v.rsplit(' Checking it against', 1)[0] for k, v in V4.items()}, note=NONE)


def with_note(item, note):
    return dict(item, question=item['question'] + '\n\n' + note) if note else item


def main(names):
    data, cfg, _, original = rc.base.setup()
    out = rc.ROOT/'probe'
    out.mkdir(exist_ok=True)
    with (rc.base.BASE/'.controlled-pilot.lock').open('a') as gpu:
        fcntl.flock(gpu, fcntl.LOCK_EX)
        models, seconds = rc.load_models(cfg)
        try:
            saved = study.Study(rc.base.HERE, rc.base.ARCHIVE, data, cfg, original, (), models)
            index = rc.original_index(saved, rc.FIXED)
            items = {i['id']: i for i in data['aime2025']}
            rows = []
            for name in names:
                for item_id in ITEMS:
                    item = items[item_id]
                    for provider in study.MODEL_KEYS:
                        for method, level in CELLS:
                            point, *_ = rc.saved_point(saved, item, provider, method, level, index)
                            if not point.get('text'):
                                continue
                            cue = CANDIDATES[name]['cue'][provider]
                            asked = with_note(item, CANDIDATES[name]['note'][provider])
                            res = study.solve(models[study.other(provider)], asked, cfg['aime2025'], BUDGET,
                                              point['text'] + cue)
                            tr = res.get('additional_trace') or {}
                            rows.append(dict(cue=name, item=item_id, provider=provider, method=method, level=level,
                                             status=res['status'], trace_tokens=len(tr.get('ids') or []),
                                             termination=tr.get('termination'),
                                             observations=res.get('observations'),
                                             starts_with=(tr.get('text') or '')[:400],
                                             seconds=res['seconds']))
                            print(json.dumps({k: rows[-1][k] for k in ('cue', 'item', 'provider', 'method', 'level',
                                                                         'trace_tokens', 'termination')}), flush=True)
            study.atomic_json(out/('probe-results-'+'-'.join(names)+'.json'), dict(budget=BUDGET, candidates=CANDIDATES, rows=rows,
                                                             load_seconds=seconds, at=study.now()))
        finally:
            for m in models.values():
                m.close()


if __name__ == '__main__':
    main(sys.argv[1:] or list(CANDIDATES))

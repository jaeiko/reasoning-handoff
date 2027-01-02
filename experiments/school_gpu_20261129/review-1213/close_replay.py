"""Close the receiver's thinking where it ended the message (1/2, after the ten-step run of steps-v6).

What went wrong. In the reviewed requests of steps-v6, 137 of 1,757 receiver requests ended the whole message
inside the open thinking: the receiver wrote its answer as '<answer>X</answer>' in the thinking, as the question
asks for the final response, and then the end of the message, without '</think>'. The pinned answer grammar
starts only once the thinking is closed (contracts.FiniteAnswerGrammar: "ON remains free until the model closes
thinking"), so the solver found no answer and scored the request as a quality failure: termination 'incomplete',
flags receiver:invalid_or_unclosed_thought and invalid_final_answer. 98 of them are the 4B receiving the 8B's
steps on MMLU-Pro (14% of 700); the 8B receiving the 4B's AIME steps has 31 of 209. With the same receivers, cue
and items, the careful_run.py requests of 12/18, whose prefixes were not written in ten steps, had none.

The rule. An end of the message inside the open thinking is read as the end of the thinking, as steps_run.py
version 6 reads it for the provider: the thinking is closed there with '</think>' and the pinned grammar asks
for the answer. A request that closed its thinking itself never meets the rule and keeps its record as it is.
One that did not is asked again as it stood when the model ended the message: the same prompt and seed, the
receiver's own thinking up to its last token before the end of the message, then '</think>' forced as the first
new token (ThinkCloser); only the answer is sampled. Nothing of steps-v6 is changed; the new records live in
steps-v6-close/ and name the record they complete. The rule-bound score of steps-v6 stays the reported one; the
closed score is reported beside it, and so is a plain count of the '<answer>' written inside the thinking.

    python -u review-1213/close_replay.py check              # no model: the records and their rebuilt requests
    python -u review-1213/close_replay.py run qwen3_4b
    python -u review-1213/close_replay.py report
"""
import argparse
import fcntl
import gzip
import json
import re
import sys
import traceback
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import steps_run as sr

gr, cr, study, ctl, rs, base = sr.gr, sr.cr, sr.study, sr.ctl, sr.rs, sr.base
require, other = sr.require, sr.other
AIME, MMLU = sr.AIME, sr.MMLU

SOURCE = HERE/'steps-v6'
STORE = HERE/'steps-v6-close'
VERSION = 1  # raise it when the rebuilt request or the rule changes what a record means
RULE = ("a reviewed request of steps-v6 whose receiver ended the message inside the open thinking is asked "
        "again with the same prompt and seed and the receiver's own thinking up to its last token before the "
        "end of the message; '</think>' is forced as the first new token and only the answer is sampled")
ANSWER = re.compile(r'<answer>\s*(.*?)\s*</answer>', re.DOTALL)  # the plain count only; never a score of a record


def ended_in_thinking(rec):
    """A sent reviewed request whose receiver never closed its thinking (the grammar never started)."""
    return bool(rec.get('sent')) and rec.get('status') == 'quality_failure' and rec.get('termination') == 'incomplete'


def stops_of(tokenizer):
    """The texts of the tokens that end a message: every special token of the tokenizer but '</think>'."""
    end = tokenizer.encode(sr.THINK_END, add_special_tokens=False)
    require(len(end) == 1, "'</think>' is not one token")
    ids = {i for i in list(getattr(tokenizer, 'all_special_ids', [])) + [tokenizer.eos_token_id] if isinstance(i, int)}
    out = {tokenizer.decode([i], skip_special_tokens=False) for i in ids - set(end)}
    require(bool(out) and all(out), 'no end of a message among the special tokens')
    return out


def own_text(rec, tokenizer, stops):
    """The receiver's thinking before its end of the message, and its tokens; the round trip is checked."""
    text = rec['text']
    ends = [s for s in stops if text.endswith(s)]
    require(len(ends) == 1, 'the receiver text does not end with one end of the message')
    own = text[:-len(ends[0])]
    ids = tokenizer.encode(own, add_special_tokens=False)
    require(tokenizer.decode(ids, skip_special_tokens=False) == own and len(ids) + 1 == rec['output_tokens'],
            'the receiver text does not give back its own tokens')
    require(sr.THINK_END not in own and not any(s in own for s in stops), 'the receiver text holds a control token')
    return own, len(ids)


def rebuild(rec, source, item, tokenizer, spec, stops):
    """The request of `rec` as it stood when the receiver ended the message; every part is checked against it."""
    require(source['record_digest'] == rec['provider_record'] and source['provider'] == rec['provider']
            and rec['receiver'] == other(rec['provider']), 'not the provider run of this record')
    point = next((p for p in sr.points(source, tokenizer, item) if p['step'] == rec['step']), None)
    require(point is not None and point['action'] == 'keep' and point['prefix_sha'] == rec['prefix_sha'],
            'the step of this record is not the one handed over')
    cue = cr.CUES[sr.CUE][rec['provider']]
    require(cue == rec['cue_text'] and rec['cue'] == sr.CUE and rec['seam'] == 'direct', 'another cue or seam')
    pinned = ctl.think_prompt(tokenizer, spec, study.question_prompt(item, 3), point['text'] + cue)
    require(rs.sha_text(pinned[:-1]) == rec['prompt_sha'], 'the rebuilt request is not the request of the record')
    own, n = own_text(rec, tokenizer, stops)
    return dict(prefix=point['text'] + cue + own, own=own, own_tokens=n, planned=pinned[:-1] + own)


class ThinkCloser:
    """Forces '</think>' as the first new token of one generation and leaves every later token alone.

    The request already holds the receiver's own thinking up to the token before its end of the message, so the
    forced token stands where that end of the message stood; the pinned grammar then asks for the answer.
    """

    def __init__(self, tokenizer):
        end = tokenizer.encode(sr.THINK_END, add_special_tokens=False)
        require(len(end) == 1, "'</think>' is not one token")
        self.end_id = end[0]
        self.prefix_size = None  # set by sr.force_steps from the generation's input
        self.forced = 0

    def __call__(self, input_ids, scores):
        if self.prefix_size is not None and input_ids.shape[-1] == self.prefix_size:
            self.forced += 1
            scores[:] = float('-inf')
            scores[:, self.end_id] = 0
        return scores


def close(models, cfg, item, receiver, rec, source):
    """One closed request: the rebuilt request, '</think>' forced, the answer of the pinned grammar."""
    model = models[receiver]
    r = rebuild(rec, source, item, model.tokenizer, model.spec, stops_of(model.tokenizer))
    closer = ThinkCloser(model.tokenizer)
    with sr.force_steps(model, closer):
        row = gr.generate(models, cfg, item, receiver, r['prefix'], None, 'direct')
    require(closer.prefix_size is not None and closer.forced == 1, 'the closer did not see the generation once')
    require(row['sent'] and row['trace_tokens'] == 0 and row['termination'] == 'natural'
            and row['prompt_sha'] == rs.sha_text(r['planned']),
            'the forced close is not the first new token of the rebuilt request')
    return dict(row, provider=rec['provider'], step=rec['step'], prefix_sha=rec['prefix_sha'],
                completes=rec['record_digest'], original_key=rec['key'], original_prompt_sha=rec['prompt_sha'],
                own_tokens=r['own_tokens'], own_sha=rs.sha_text(r['own']), forced_close=closer.forced)


def plan():
    """(plan, fingerprint) of the closed records; bound to the fingerprint of the steps-v6 records."""
    _, source = sr.plan()
    require(study.read_json(SOURCE/'protocol.json')['fingerprint'] == source,
            'steps-v6 was not made by the plan of steps_run.py as it is now')
    p = dict(version=VERSION, source=SOURCE.name, source_fingerprint=source, rule=RULE, closer=ThinkCloser.__doc__,
             files={n: study.sha(HERE.parent/n) for n in sr.PINNED + ('review-1213/steps_run.py',)})
    p = json.loads(json.dumps(p))
    return p, study.digest(p)


def records(model):
    p, fingerprint = plan()
    manifest = STORE/'protocol.json'
    if manifest.exists():
        require(study.read_json(manifest)['fingerprint'] == fingerprint,
                'the plan or the pinned files of this folder changed; use a new folder')
    else:
        STORE.mkdir(parents=True, exist_ok=True)
        study.atomic_json(manifest, dict(plan=p, fingerprint=fingerprint))
    return sr.Records(STORE/model, fingerprint)


def closed_key(rec):
    return ('closed', VERSION) + tuple(rec['key'])


def source_rows(model, role):
    """Every record of one role of one model in steps-v6, read back through its checked store."""
    _, fingerprint = sr.plan()
    store = sr.Records(SOURCE/model, fingerprint)
    out = []
    for path in sorted((SOURCE/model/role).glob('*.json.gz')):
        with gzip.open(path, 'rt', encoding='utf8') as f:
            key = json.load(f)['key']
        out.append(store.read(role, tuple(key)))
    return out


def chosen(model):
    """The reviewed records of this receiver that ended inside the thinking, with their provider runs."""
    providers = {(r['dataset'], r['item']): r for r in source_rows(other(model), 'provider')}
    return [(rec, providers[(rec['dataset'], rec['item'])]) for rec in source_rows(model, 'reviewed')
            if ended_in_thinking(rec)]


def items_by_id():
    data, cfg, _, _ = base.setup()
    return {i['id']: i for d in (AIME, MMLU) for i in data[d]}, cfg


def run(model):
    require(model in study.MODEL_KEYS, 'unknown model')
    root = STORE/model
    root.mkdir(parents=True, exist_ok=True)
    with (root/'worker.lock').open('a') as single:
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        store = records(model)
        gr.state(root, 'preparing', model=model)
        items, cfg = items_by_id()
        todo = chosen(model)
        with (base.BASE/'.controlled-pilot.lock').open('a+') as gpu:  # a shared lock on NFS needs a readable file
            gr.state(root, 'waiting_for_gpu_lock', model=model, todo=len(todo))
            fcntl.flock(gpu, fcntl.LOCK_SH)
            gr.state(root, 'loading_model', model=model, todo=len(todo))
            models, seconds = gr.load(cfg, [model])
            made, failures = Counter(), []
            try:
                for rec, source in todo:
                    key = closed_key(rec)
                    if store.read('closed', key) is not None:
                        continue
                    gr.state(root, 'running', model=model, todo=len(todo), generated=dict(made), failures=failures,
                             item=rec['item'], step=rec['step'], load_seconds=seconds)
                    try:
                        store.save('closed', key, close(models, cfg, items[rec['item']], model, rec, source))
                    except Exception as error:  # a failed check or request; nothing is saved for it
                        failures.append(dict(item=rec['item'], step=rec['step'], error=repr(error)[:300]))
                        continue
                    made[rec['dataset']] += 1
                gr.state(root, 'completed_with_failures' if failures else 'completed', model=model, todo=len(todo),
                         generated=dict(made), failures=failures)
            except BaseException as error:
                gr.state(root, 'failed', model=model, error=repr(error), detail=traceback.format_exc())
                raise
            finally:
                for m in models.values():
                    m.close()


def lenient(rec):
    """The plain count: the scored answer, or else the last '<answer>' written inside the thinking."""
    if rec.get('predicted') is not None or not ended_in_thinking(rec):
        return bool(rec.get('correct'))
    found = ANSWER.findall(rec.get('text') or '')
    if not found:
        return False
    if rec['dataset'] == AIME:
        a, g = found[-1].strip(), str(rec['gold']).strip()
        return a.isdigit() and g.isdigit() and int(a) == int(g)
    return found[-1].strip().upper() == str(rec['gold']).strip().upper()


def outcomes(rec, closed):
    """(rule-bound, closed, plain count) of one reviewed record; closed is None while its request is missing."""
    strict = bool(rec.get('correct'))
    if not ended_in_thinking(rec):
        return strict, strict, strict
    done = closed.get(rec['record_digest'])
    return strict, None if done is None else bool(done['correct']), lenient(rec)


def summary(reviewed, closed):
    """Counts by direction, dataset and step: n, rule-bound, closed, plain count, ended in thinking, missing."""
    cells = defaultdict(lambda: Counter())
    for rec in reviewed:
        s, c, p = outcomes(rec, closed)
        for step in ('all', rec['step']):
            k = (rec['provider'] + '>' + rec['receiver'], rec['dataset'], step)
            cells[k].update(n=1, rule=s, closed=bool(c), plain=p, ended=ended_in_thinking(rec), missing=c is None)
    return {'|'.join(map(str, k)): dict(v) for k, v in sorted(cells.items(), key=lambda kv: tuple(map(str, kv[0])))}


def report():
    reviewed, closed = [], {}
    for m in study.MODEL_KEYS:
        reviewed += source_rows(m, 'reviewed')
        if (STORE/m/'closed').is_dir():
            _, fingerprint = plan()
            store = sr.Records(STORE/m, fingerprint)
            for path in sorted((STORE/m/'closed').glob('*.json.gz')):
                with gzip.open(path, 'rt', encoding='utf8') as f:
                    key = json.load(f)['key']
                row = store.read('closed', tuple(key))
                closed[row['completes']] = row
    out = dict(at=study.now(), closed_records=len(closed), cells=summary(reviewed, closed))
    study.atomic_json(STORE/'report.json', out)
    for k, v in out['cells'].items():
        if k.endswith('|all'):
            print(k, json.dumps(v))


def chain(tok, item, planned):
    """The closer after the pinned answer grammar on the real tokens of a rebuilt request, with the end of the
    message as the model's choice: '</think>' comes first, then only the grammar's answer tokens."""
    import torch
    from handoff.contracts import FiniteAnswerGrammar
    from transformers import LogitsProcessorList
    ids = tok(planned, return_tensors='pt', add_special_tokens=False)['input_ids']
    grammar = FiniteAnswerGrammar(tok, ctl.answer_domain(item), ids.shape[-1],
                                  tok.encode(sr.THINK_END, add_special_tokens=False), True)
    closer = ThinkCloser(tok)
    closer.prefix_size = ids.shape[-1]
    processors = LogitsProcessorList([grammar, closer])
    scores = torch.zeros((1, len(tok)))
    scores[0, tok.eos_token_id] = 10.0  # the model wanted to end the message here
    first = processors(ids, scores)
    require(int(first.argmax()) == closer.end_id and int(torch.isfinite(first).sum()) == 1, 'no forced close')
    ids = torch.cat([ids, torch.tensor([[closer.end_id]])], dim=-1)
    after = processors(ids, torch.zeros((1, len(tok))))
    allowed = set(torch.nonzero(torch.isfinite(after[0])).flatten().tolist())
    require(allowed == {t for t in grammar.trie if t is not None} and closer.forced == 1,
            'after the forced close the grammar does not ask for the answer')


def check():
    """No model: which records ended inside the thinking, and whether each request can be rebuilt exactly."""
    from transformers import AutoTokenizer
    items, _ = items_by_id()
    out = {}
    for m in study.MODEL_KEYS:
        spec = study.MODELS[m]
        tok = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)
        stops = stops_of(tok)
        todo, ok, bad, own = chosen(m), Counter(), Counter(), []
        for rec, source in todo:
            try:
                r = rebuild(rec, source, items[rec['item']], tok, spec, stops)
                chain(tok, items[rec['item']], r['planned'])
            except Exception as error:
                bad[str(error)[:80]] += 1
                continue
            ok[rec['dataset']] += 1
            own.append(r['own_tokens'])
        out[m] = dict(ended_in_thinking=len(todo), rebuilt=dict(ok), failed=dict(bad),
                      own_tokens=sorted(own)[::max(1, len(own) // 8)] if own else [])
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['check', 'run', 'report'])
    parser.add_argument('model', nargs='?', choices=study.MODEL_KEYS)
    args = parser.parse_args()
    if args.action == 'check':
        check()
    elif args.action == 'report':
        report()
    else:
        require(args.model is not None, 'name the model')
        run(args.model)

"""Ten steps, handed over in the format of careful_run.py (12/18).

Why this exists. The ten-step stage of study.py never ran: the supervisor ran the ordinary continuation
first and was stopped on 12/9. Read against the rules of the runs since 12/13, its code would hand over
in the old way: the receiver's thinking after a line break (the seam that gate_run.py removed, where the
receiver often closed its thinking at once), no review cue by provider, and the answer screening only as
a flag after delivery. It also stopped the provider at its tenth step, so the provider's own answer under
the ten-step request was never scored. This file runs the stage again with the current handoff and leaves
study.py, boundaries.py and every earlier record as they are.

Version 2 (12/21). Version 1 put the ten-step request after the question, as study.py did. Its first 18
provider runs (12/21, both models) held no 'Step N:' line and no '[END STEP N]' line in the thinking, so no
step could be handed over, and the run was stopped. A short pilot (steps_pilot.py, 2 models x 3 items, 2,500
tokens) found the same for the request in a system message (0 of 12 runs wrote a marker), while a thinking
that starts with 'Step 1:' wrote the 'Step N:' lines in every run but often left out '[END STEP N]'. So
version 2 asks in the system message, starts the thinking with 'Step 1:', and ends step n where the line of
step n+1 begins, whether or not '[END STEP n]' was written. Version 1 records stay in their own folder.

Version 3 (12/21). Version 2 wrote the ten steps in about 80% of the AIME runs, but as a short outline: the
median thinking was 1,317 (4B) and 3,075 (8B) tokens against about 12,500 for the same items solved alone,
and 10 and 14 of 30 AIME answers were right against 21 and 23 alone. The steps were summaries, not work. So
version 3 keeps the form of version 2 and asks, in the system message, that every step be a real stage of the
solution, thought through at length, with its calculations written out and checked before the step closes.

Version 4 (12/21). Version 3 brought the thinking close to the solo length (AIME median 8,080 tokens for 4B
and 13,052 for 8B against 16,244 and 15,375 alone on the same 10 items) and 4 and 7 of 10 AIME answers were
right (2 and 4 in version 2, 8 and 9 alone). But on AIME 3 of 10 (4B) and 6 of 10 (8B) runs wrote only the
line 'Step 1:' and solved the whole item inside it (two 4B runs reached the token limit there), so they held
no step to hand over; MMLU-Pro wrote the ten steps in 10 of 10 runs. So version 4 keeps careful work inside a
step and asks to spread the solution over all ten steps, to close a step once its stage is done, and to take
any second look in a later step.

Version 5 (12/22). Version 4 wrote fewer complete runs on AIME (4 of 10 for 4B and 2 of 10 for 8B, against 6
and 3 in version 3), again mostly a lone 'Step 1:' holding the whole solution, and 4 and 5 of 10 answers were
right. A request alone does not keep Qwen3's thinking in ten steps. So version 5 keeps the request of version 3
(every step thought through at length), says more firmly that all ten steps must be written, and holds the
form while the thinking is generated (StepForcer): the number of every step line is the next one, a step 1 to 9
that has taken STEP_CAP tokens is closed at its next line break, and the thinking cannot end before step 10
holds some work; when the model would end it, the open step is closed and the next one opened instead. Every
token that the model wrote itself is kept as it was sampled, and every intervention is recorded with the run.

Version 6 (12/22). In the first version 5 runs, two 4B runs reached step 10 and then ended the whole message
inside the thinking (3,501 and 9,551 tokens, far below the budget): the thinking was never closed, so the
pinned solver kept no trace and no step. So version 6 masks every special token of the tokenizer inside the
thinking, the ends of the message among them, and when one of them is the most likely token after step 10
holds some work, it closes the thinking ('</think>') as the model meant to end. Version 5 records stay in
their own folder.

What is generated, for one model, item by item (AIME 2025 30 items, MMLU-Pro 70 items):

  provider  the model solves the item with the ten-step request SYSTEM as the system message, the question
            as the user message (the prompt of every solver), and a thinking that starts with 'Step 1:'.
            StepForcer holds the thinking in ten steps while it is generated (version 5 on).
            Thinking on, budget 'full', seed 17, sampling of the runs. It is not stopped at a step: it
            finishes and its answer is scored. A token clock records the time of every token. Step n (1 to 9)
            is the provider's exact token prefix, 'Step 1:' included, up to the line break before the line
            'Step n+1:'; step 10 is the whole thinking once 'Step 10:' was written. A line 'Step k:' with
            another number than the next one is listed as a format error and the search goes on.
  reviewed  the other model's closed steps: the question (without the step request, as in every receiver
            request), the provider's reasoning up to step n in the open thinking, then the review cue of
            careful_run.py for that provider, and nothing after it. Thinking on, budget 'full', seed 17.
  immediate the same step answered at once, as the off_B arm of study.py's step stage: the step in a closed
            thinking with study.py's stop instruction, budget 0. A short secondary measure of how far step n
            already decides the answer.

Screening. AIME keeps 정답 노출 전: a step whose prefix already holds the official answer as a number
(measurement.exposure, detector 7, every match) is not handed over and is recorded as `exposed`. There is no
adjudicated review for these new traces, so every match counts, as screening.py does for unreviewed cuts.
MMLU-Pro hands over every closed step, as the main runs hand over its original cuts; its flags are recorded.

One process serves one model on its own GPU: first its provider runs, then, once the other model's provider
runs are saved, its reviewed requests. The records live in their own folder, bound to a fingerprint that
names the plan, the cue and the pinned files.

    python -u review-1213/steps_run.py check
    python -u review-1213/steps_run.py run qwen3_8b [--datasets aime2025 mmlupro] [--items 8 10] [--store steps-v6]
                                                    [--tasks provider reviewed immediate]
"""
import argparse
import contextlib
import fcntl
import itertools
import json
import re
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import careful_run as cr

gr = cr.gr
cal, rs, base, study, ctl = gr.cal, gr.rs, gr.base, gr.study, gr.ctl
require, other = gr.require, gr.other
AIME, MMLU = gr.AIME, gr.MMLU
import boundaries  # pinned; on the path through study.py

STORE = HERE/'steps-v6'
TASKS = ('provider', 'reviewed', 'immediate')
CUE = 'user'
STEPS = range(1, 11)
PINNED = cr.PINNED + ('boundaries.py', 'measurement/exposure.py', 'review-1213/careful_run.py')
VERSION = 6  # raise it when a request or the screening changes what a record means
SYSTEM = (  # the ten-step request, as the system message (study.py's request, with every step to be real work)
    "Inside your reasoning, you must solve this problem in exactly ten numbered steps, Step 1 to Step 10, in "
    "this order, and you must write all ten. Each step is one real stage of the solution, not a plan, an outline "
    "or a summary. Within each step, think it through for as long as it needs: explore the idea, write out every "
    "calculation, check it, and correct any mistake before you close the step. A step may take many paragraphs. "
    "Start each step on a new line with 'Step N:' and finish its work on a new line with '[END STEP N]', using "
    "the actual number from 1 to 10 in both places, then go on to the next step. Do not end your reasoning "
    "before Step 10 is written: pace the work so that the solution unfolds over all ten steps. A step that runs "
    "very long is closed for you and the next step is opened; carry on with the work there. Give your final "
    "answer after finishing the reasoning. Keep the final answer or option label out of the numbered steps."
)
START = 'Step 1:'  # the provider's thinking starts here
STEP_CAP = 3000  # tokens of a step 1..9 after which it is closed at its next line break
GRACE = 300  # tokens more without a line break, after which it is closed where it stands
THINK_END = '</think>'
LABEL = re.compile(r'(?i)[ \t]*(?:\*\*)?step[ \t]+')  # a line that is opening a step (boundaries.OPEN)
WAIT_SECONDS = 60


def plan():
    """(plan, fingerprint) of the records of this stage."""
    p = dict(version=VERSION, cue=CUE, wording=cr.CUES[CUE], wording_digest=cr.cue_digest(CUE),
             step_request=boundaries.STEP_REQUEST, system=SYSTEM, start=START,
             provider="the ten-step request SYSTEM as the system message, the question, a thinking started "
                      "with 'Step 1:' and held in ten steps by StepForcer; thinking on, budget 'full', seed 17, "
                      'not stopped at a step; its answer is scored; every token is timed',
             forcing=dict(cap=STEP_CAP, grace=GRACE, rules=StepForcer.__doc__),
             steps="step n < 10 is the exact token prefix, 'Step 1:' included, up to the line break before the "
                   "line 'Step n+1:'; step 10 is the whole thinking once 'Step 10:' was written",
             reviewed='the question without the step request, step n of the other model in the open thinking, '
                      "then careful_run.py's cue of that provider; thinking on, budget 'full', seed 17",
             immediate="step n in a closed thinking with study.py's stop instruction, budget 0 (the off_B arm)",
             screening={AIME: '정답 노출 전: a step whose prefix holds the official answer (exposure detector 7, '
                              'every match) is not handed over',
                        MMLU: 'every closed step is handed over; exposure flags are recorded'},
             files={n: study.sha(HERE.parent/n) for n in PINNED})
    p = json.loads(json.dumps(p))
    return p, study.digest(p)


class Records:
    """Provider runs and reviewed requests of one model."""

    def __init__(self, root, fingerprint):
        self.root = root
        self.files = study.Files(root, fingerprint)
        self.written_by = study.sha(Path(__file__).resolve())

    def read(self, role, key):
        return self.files.read(role, key)

    def save(self, role, key, data):
        return self.files.save(role, key, dict(data, written_by=self.written_by))


def records(home, model):
    p, fingerprint = plan()
    manifest = home/'protocol.json'
    if manifest.exists():
        require(study.read_json(manifest)['fingerprint'] == fingerprint,
                'the plan or the pinned files of this folder changed; use a new folder')
    else:
        home.mkdir(parents=True, exist_ok=True)
        study.atomic_json(manifest, dict(plan=p, fingerprint=fingerprint))
    return Records(home/model, fingerprint)


def provider_key(dataset, item_id, provider):
    return ('provider', dataset, item_id, provider, 17)


def reviewed_key(dataset, item_id, receiver, step, prefix_sha):
    return ('reviewed', CUE, cr.cue_digest(CUE), dataset, item_id, receiver, step, prefix_sha, 17)


def immediate_key(dataset, item_id, receiver, step, prefix_sha):
    return ('immediate', 'stop_instruction', dataset, item_id, receiver, step, prefix_sha, 17)


def provider_prompt(tokenizer, spec, question):
    """The solver's prompt (ctl.think_prompt) with SYSTEM as a system message and the thinking started by START."""
    base = tokenizer.apply_chat_template([{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': question}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
    suffix = '<think>\n\n</think>\n\n'
    require(spec.family == 'qwen3' and base.endswith(suffix), 'not the verified Qwen3 template')
    return base[:-len(suffix)] + '<think>\n' + START


def text_of(ids, k, tokenizer):
    """What the provider had written after k thinking tokens: START and the decoded tokens."""
    return START + tokenizer.decode(ids[:k], skip_special_tokens=False)


def find_steps(ids, tokenizer):
    """[(step, tokens)] of the provider's steps, and the format errors [(number, tokens)].

    Step n < 10 ends at a token after which the text ends with a line break and the rest of the thinking starts
    with the line 'Step n+1:' (boundaries.OPEN). Step 10 ends with the thinking, once 'Step 10:' was found.
    """
    whole = text_of(ids, len(ids), tokenizer)
    found, errors, begins = [], [], 0  # begins: where the line of the open step starts in the text

    def worked(text):  # the open step has some work after its 'Step n:'
        return bool(re.search(r'\w', text[boundaries.OPEN.match(text, begins).end():]))

    for k in range(1, len(ids) + 1):
        if len(found) == 9:
            break
        if '\n' not in tokenizer.decode(ids[k - 1:k], skip_special_tokens=False):
            continue
        text = text_of(ids, k, tokenizer)
        if not (text.endswith('\n') and whole.startswith(text)):
            continue
        opening = boundaries.OPEN.match(whole, len(text))
        if opening is None:
            continue
        if int(opening[1]) != len(found) + 2 or not worked(text):
            errors.append((int(opening[1]), k))
            continue
        found.append((len(found) + 1, k))
        begins = len(text)
    if len(found) == 9 and worked(whole):
        found.append((10, len(ids)))
    return found, [list(e) for e in errors]


def make_clock(model):
    return boundaries.TokenClock(model)


class StepForcer:
    """Holds the provider's thinking in ten steps while it is generated (a logits processor, version 5).

    Before each token, in this order: (1) tokens queued by a rule below are forced one by one; (2) when the
    last line of the text is a step label without its number ('Step '), the number of the next step and ':'
    are forced, once the open step holds some work; (3) a step 1 to 9 that has taken STEP_CAP tokens is closed at its next line break, or where it
    stands once GRACE more tokens came without one: '[END STEP n]' (unless the model wrote it), a blank line and
    'Step n+1:' are forced; (4) the end of thinking and every special token (the ends of the message among
    them) are masked until step 10 holds some work; when one of them is the most likely token and the open step
    holds some work, the step is closed and the next one opened as in (3) instead; (5) once step 10 holds some
    work, the end of thinking is free, the special tokens stay masked, and when one of them is the most likely
    token the thinking is closed ('</think>' forced), as the model meant to end. Once the thinking is closed, or
    when another processor forces the token (the pinned BoundedThought at the thinking budget), nothing is
    changed. Every other token is the model's own sample. Every intervention is listed in `events`.
    """

    def __init__(self, tokenizer, cap=STEP_CAP, grace=GRACE):
        self.tokenizer, self.cap, self.grace = tokenizer, cap, grace
        end = tokenizer.encode(THINK_END, add_special_tokens=False)
        require(len(end) == 1, 'the end of thinking is not one token')
        self.end_id = end[0]
        eos = tokenizer.eos_token_id
        specials = {i for i in list(getattr(tokenizer, 'all_special_ids', [])) + [eos] if isinstance(i, int)}
        self.stops = sorted(specials - {end[0]})  # ends of the message and other special tokens
        require(bool(self.stops), 'no end of message is known')
        self.blocked = sorted({end[0], *self.stops})
        self.prefix_size, self.seen, self.text, self.closed = None, 0, START, False
        self.step, self.step_start, self.label_end, self.worked = 1, 0, len(START), False
        self.queue, self.events, self.forced_tokens = [], [], 0

    def __call__(self, input_ids, scores):
        n = input_ids.shape[-1] - self.prefix_size
        require(n in (self.seen, self.seen + 1), 'the step forcer missed a generated token')
        if n == self.seen + 1:
            token = int(input_ids[0, -1])
            self.seen = n
            self.text += self.tokenizer.decode([token], skip_special_tokens=False)
            self.closed = self.closed or token == self.end_id
            if not self.worked and len(self.text) > self.label_end:
                self.worked = bool(re.search(r'\w', self.text[self.label_end:]))
        if self.closed:
            return scores
        if int((scores[0] > float('-inf')).sum()) <= 1:  # another processor forces this token
            self.queue.clear()
            return scores
        if self.queue:
            return self.force(scores)
        top = int(scores[0].argmax())
        if self.step == 10 and self.worked:
            if top in self.stops:
                self.events.append(dict(kind='close', step=10, at=n, tokens=1, model_agreed=False))
                self.queue = [self.end_id]
                return self.force(scores)
            scores[:, self.stops] = float('-inf')
            return scores
        line = self.text[self.text.rfind('\n') + 1:]
        if self.step < 10 and self.worked and LABEL.fullmatch(line):
            return self.open(scores, n, 'number', f'{self.step + 1}:', top)
        length = n - self.step_start
        if (self.step < 10 and self.worked and length >= self.cap
                and (self.text.endswith('\n') or length >= self.cap + self.grace)):
            return self.open(scores, n, 'cap', self.closing() + f'Step {self.step + 1}:', top)
        if self.step < 10 and self.worked and top in self.blocked:
            return self.open(scores, n, 'end', self.closing() + f'Step {self.step + 1}:', top)
        scores[:, self.blocked] = float('-inf')
        return scores

    def closing(self):
        """The text that closes the open step before the next line 'Step n+1:'."""
        lead = '' if self.text.endswith('\n') else '\n'
        if self.text.rstrip().endswith(f'[END STEP {self.step}]'):
            return lead + ('' if self.text.endswith('\n\n') else '\n')
        return lead + f'[END STEP {self.step}]\n\n'

    def open(self, scores, n, kind, text, top):
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        require(bool(ids) and self.tokenizer.decode(ids, skip_special_tokens=False) == text,
                'forced text does not round-trip')
        self.events.append(dict(kind=kind, step=self.step + 1, at=n, tokens=len(ids), model_agreed=top == ids[0]))
        self.step += 1
        self.step_start, self.label_end, self.worked = n + len(ids), len(self.text) + len(text), False
        self.queue = list(ids)
        return self.force(scores)

    def force(self, scores):
        token = self.queue.pop(0)
        scores[:] = float('-inf')
        scores[:, token] = 0.0
        self.forced_tokens += 1
        return scores


@contextlib.contextmanager
def force_steps(model, forcer):
    """Adds the forcer to the logits processors of the one generation made inside (as boundaries.observe adds
    its clock to the stopping criteria)."""
    inner = model.model
    original, had = inner.generate, 'generate' in vars(inner)

    def generate(*args, **kwargs):
        require(forcer.prefix_size is None, 'one generation per step forcer')
        forcer.prefix_size = kwargs['input_ids'].shape[-1]
        kwargs['logits_processor'].append(forcer)
        return original(*args, **kwargs)
    inner.generate = generate
    try:
        yield
    finally:
        if had:
            inner.generate = original
        else:
            del inner.generate


def provider_run(models, cfg, item, provider):
    """The provider solves the item with the ten-step request; the solver's prompt is put back afterwards."""
    model = models[provider]
    question = study.question_prompt(item, 3)
    planned = provider_prompt(model.tokenizer, model.spec, question)
    usual = ctl.think_prompt(model.tokenizer, model.spec, question)
    require(planned.endswith(usual[usual.index('<|im_start|>user'):] + START) and planned.count(SYSTEM) == 1,
            "the ten-step request is not the solver's prompt with the system message and the started step")
    pinned = ctl.think_prompt
    ctl.think_prompt = lambda tokenizer, spec, q, pre='': (
        planned if q == question and pre == '' else pinned(tokenizer, spec, q, pre))
    clock = make_clock(model)
    forcer = StepForcer(model.tokenizer)
    try:
        with force_steps(model, forcer):
            res = study.solve(model, item, cfg[item['dataset']], 'full', '', clock=clock)
    finally:
        ctl.think_prompt = pinned
    require(forcer.prefix_size is not None, 'the step forcer did not see the provider generation')
    row = dict(dataset=item['dataset'], item=item['id'], provider=provider, seed=17, budget='full',
               gold=item['answer'], status=res['status'], seconds=res['seconds'], flags=res.get('flags'),
               observations=res.get('observations'), prompt_sha=rs.sha_text(planned),
               forced=forcer.events, forced_tokens=forcer.forced_tokens, forced_steps=forcer.step)
    if not res['stages']:
        return dict(row, sent=False, cause=res.get('cause'), predicted=None, correct=False, steps=[],
                    format_errors=[], ids=[], token_us=[])
    require(len(res['stages']) == 1, 'thinking and answer are one request in the pinned solver')
    st = res['stages'][0]
    gen = st['generation']
    require(st['prompt'] == planned and st['model'] == provider
            and st['seed'] == study.case_seed(17, item['id'], model.spec.key),
            'provider request is not the ten-step request with the seed of the runs')
    tr = res.get('additional_trace') or {}
    ids = list(tr.get('ids') or [])
    ticks = list(clock.ticks_us)
    require(gen['ids'][:len(ids)] == ids and len(ticks) == len(gen['ids'])
            and all(a <= b for a, b in itertools.pairwise(ticks)),
            'the trace is not the start of the generation, or the token clock is not one tick per token')
    found, errors = find_steps(ids, model.tokenizer)
    steps = [dict(step=s, tokens=k, seconds=ticks[k - 1] / 1e6) for s, k in found]
    return dict(row, sent=True, cause=None, predicted=res['evaluation'].get('answer'),
                correct=bool(res['status'] == 'completed' and res['evaluation'].get('correct')),
                input_tokens=gen['input_tokens'], output_tokens=gen['output_tokens'], trace_tokens=len(ids),
                termination=tr.get('termination'), natural_close=tr.get('natural_close'),
                steps=steps, format_errors=errors, ids=ids, token_us=ticks,
                speed=gr.rc.generation_metrics(res['stages']), sampling=st['sampling'])


def points(row, tokenizer, item):
    """Step n of a provider run: its exact text, the provider's time to it and the screening decision."""
    out = []
    for s in row['steps']:
        text = text_of(row['ids'], s['tokens'], tokenizer)
        audit = study.exposure_audit(text, item['answer'], item['kind'])
        exposed = any(e['matches_gold'] for e in audit['evidence'])
        action = 'exposed' if exposed and item['dataset'] == AIME else 'keep'
        out.append(dict(step=s['step'], tokens=s['tokens'], seconds=s['seconds'], text=text,
                        prefix_sha=rs.sha_text(text), action=action, gold_surface=audit['gold_surface_match'],
                        gold_selection=audit['gold_selection_candidate']))
    return out


def reviewed(models, cfg, item, receiver, point, source):
    """One request: step n of the provider, the cue of that provider, and nothing after the cue."""
    provider = source['provider']
    require(receiver == other(provider) and point['action'] == 'keep', 'unknown receiver or a screened step')
    cue = cr.CUES[CUE][provider]
    row = gr.generate(models, cfg, item, receiver, point['text'] + cue, None, 'direct')
    return dict(row, provider=provider, step=point['step'], prefix_sha=point['prefix_sha'],
                prefix_tokens=point['tokens'], provider_seconds=point['seconds'],
                provider_record=source['record_digest'], prefix_tail=point['text'][-300:], cue=CUE, cue_text=cue)


def immediate(models, cfg, item, receiver, point, source):
    """Step n answered at once: study.py's off_B request (stop instruction, closed thinking, budget 0)."""
    provider = source['provider']
    require(receiver == other(provider) and point['action'] == 'keep', 'unknown receiver or a screened step')
    prefix = ctl.receiver_prefix({'kind': 'online', 'receiver_budget': 0, 'answer_transition': 'stop_instruction'},
                                 point['text'])
    res = study.solve(models[receiver], item, cfg[item['dataset']], 0, prefix)
    row = dict(dataset=item['dataset'], item=item['id'], receiver=receiver, provider=provider, seed=17, budget=0,
               gold=item['answer'], step=point['step'], prefix_sha=point['prefix_sha'], prefix_tokens=point['tokens'],
               provider_seconds=point['seconds'], provider_record=source['record_digest'], status=res['status'],
               seconds=res['seconds'], flags=res.get('flags'))
    if not res['stages']:
        return dict(row, sent=False, cause=res.get('cause'), predicted=None, correct=False)
    st = res['stages'][0]
    require(('<think>\n' + prefix + '\n' in st['prompt']) and st['prompt'].endswith('\n</think>\n\n')
            and st['model'] == receiver, 'the immediate request did not keep the step in a closed thinking')
    inp, out = gr.rc.stage_counts(res['stages'])
    return dict(row, sent=True, cause=None, predicted=res['evaluation'].get('answer'),
                correct=bool(res['status'] == 'completed' and res['evaluation'].get('correct')),
                input_tokens=inp, output_tokens=out, prompt_sha=rs.sha_text(st['prompt']))


def work(store, others, models, cfg, dataset, items, model, only=None, load_seconds=None, tasks=TASKS):
    """What this model writes for one dataset, item by item; a saved record is not generated again.

    `others` is the store of the other model, read for its provider runs. A request that fails a check is not
    saved and is listed in the status; several failures in a row stop the run (gate_run.work).
    """
    require(bool(tasks) and all(t in TASKS for t in tasks), 'unknown task')
    ids = [i['id'] for i in items]
    require(only is None or all(i in ids for i in only), 'unknown item')
    chosen = [i for i in items if only is None or i['id'] in only]
    made, failures, row_of_failures, waiting = Counter(), [], [0], []

    def attempt(role, key, build, item_id, task):
        if store.read(role, key) is not None:
            return
        gr.state(store.root, 'running', model=model, dataset=dataset, item=item_id, task=task,
                 items=len(chosen), generated=dict(made), failures=failures, load_seconds=load_seconds, only=only)
        try:
            store.save(role, key, build())
        except Exception as error:  # a failed check or a failed request; nothing is saved for it
            failures.append(dict(item=item_id, task=task, error=repr(error)[:300]))
            row_of_failures[0] += 1
            require(row_of_failures[0] < gr.MAX_FAILURES_IN_A_ROW,
                    'several requests failed in a row: ' + repr(error)[:300])
            return
        row_of_failures[0] = 0
        made[role] += 1

    if 'provider' in tasks:
        for item in chosen:
            attempt('provider', provider_key(dataset, item['id'], model),
                    lambda: provider_run(models, cfg, item, model), item['id'], 'provider')
    screened = Counter()
    if 'reviewed' in tasks or 'immediate' in tasks:
        provider = other(model)
        for item in chosen:
            source = others.read('provider', provider_key(dataset, item['id'], provider))
            if source is None:
                waiting.append(item['id'])
                continue
            for point in points(source, models[model].tokenizer, item):
                screened[point['action']] += 1
                if point['action'] != 'keep':
                    continue
                if 'reviewed' in tasks:
                    attempt('reviewed', reviewed_key(dataset, item['id'], model, point['step'], point['prefix_sha']),
                            lambda: reviewed(models, cfg, item, model, point, source), item['id'],
                            f"reviewed step {point['step']}")
                if 'immediate' in tasks:
                    attempt('immediate', immediate_key(dataset, item['id'], model, point['step'], point['prefix_sha']),
                            lambda: immediate(models, cfg, item, model, point, source), item['id'],
                            f"immediate step {point['step']}")
    return dict(items=len(chosen), generated=dict(made), screened=dict(screened), waiting=waiting,
                failures=failures)


def providers_done(root, datasets, only=None):
    """True once a model's folder holds the marker that its provider runs of these datasets and items are saved."""
    path = root/'providers-done.json'
    if not path.exists():
        return False
    s = study.read_json(path)
    return set(datasets) <= set(s['datasets']) and (s['only'] is None or (only is not None and set(only) <= set(s['only'])))


def run(model, datasets=(AIME, MMLU), only=None, folder=None, tasks=TASKS):
    require(model in study.MODEL_KEYS and bool(datasets) and all(d in (AIME, MMLU) for d in datasets),
            'unknown model or dataset')
    home = folder or STORE
    root = home/model
    root.mkdir(parents=True, exist_ok=True)
    with (root/'worker.lock').open('a') as single:
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        store, others = records(home, model), records(home, other(model))
        gr.state(root, 'preparing', model=model, datasets=list(datasets))
        data, cfg, _, _ = base.setup()
        chosen = {d: None if only is None else [gr.ITEM_ID[d] % n for n in only] for d in datasets}
        with (base.BASE/'.controlled-pilot.lock').open('a+') as gpu:  # a shared lock on NFS needs a readable file
            gr.state(root, 'waiting_for_gpu_lock', model=model)
            fcntl.flock(gpu, fcntl.LOCK_SH)
            gr.state(root, 'loading_model', model=model)
            models, seconds = gr.load(cfg, [model])
            try:
                done = {}
                if 'provider' in tasks:
                    for d in datasets:
                        done[d] = work(store, others, models, cfg, d, data[d], model, chosen[d], seconds,
                                       ('provider',))
                    study.atomic_json(root/'providers-done.json', dict(datasets=list(datasets), only=only, at=study.now(),
                                                                      done=done))
                after = tuple(t for t in ('reviewed', 'immediate') if t in tasks)
                if after:
                    while not providers_done(others.root, datasets, only):
                        gr.state(root, 'waiting_for_other_provider', model=model, done=done)
                        time.sleep(WAIT_SECONDS)
                    for d in datasets:
                        done[d] = dict(done.get(d, {}), received=work(
                            store, others, models, cfg, d, data[d], model, chosen[d], seconds, after))
                whole = only is None and set(tasks) == set(TASKS)
                failed = any(v.get('failures') or (v.get('received') or {}).get('failures') for v in done.values())
                gr.state(root, ('completed_with_failures' if failed else 'completed') if whole else 'part_done',
                         model=model, done=done, only=only, tasks=list(tasks))
            except BaseException as error:
                gr.state(root, 'failed', model=model, error=repr(error), detail=traceback.format_exc())
                raise
            finally:
                for m in models.values():
                    m.close()


def check(datasets=(AIME, MMLU)):
    """No model: the plan, and how many provider runs and step requests the run can ask at most."""
    p, fingerprint = plan()
    data, _, _, _ = base.setup()
    out = dict(fingerprint=fingerprint, version=p['version'], cue=CUE)
    for d in datasets:
        out[d] = dict(items=len(data[d]), provider_runs=2 * len(data[d]), most_reviewed=2 * 10 * len(data[d]),
                      most_immediate=2 * 10 * len(data[d]))
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['check', 'run'])
    parser.add_argument('model', nargs='?', choices=study.MODEL_KEYS)
    parser.add_argument('--datasets', nargs='+', choices=[AIME, MMLU], default=[AIME, MMLU])
    parser.add_argument('--items', nargs='+', type=int, default=None, help='only these item numbers of each dataset')
    parser.add_argument('--store', default=STORE.name, help='folder of the records, under review-1213/')
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
    args = parser.parse_args()
    if args.action == 'check':
        check(args.datasets)
    else:
        require(args.model is not None, 'name the model')
        run(args.model, tuple(args.datasets), args.items, HERE/args.store, tuple(args.tasks))

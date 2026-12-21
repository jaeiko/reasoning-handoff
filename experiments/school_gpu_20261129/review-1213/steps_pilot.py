"""Does the provider write the ten-step markers?  A short pilot of prompt forms, before the ten-step stage.

The 12/21 provider runs of steps_run.py (18 runs, request in the user message) held no 'Step N:' and no
'[END STEP N]' line in the thinking, so no step could be handed over.  This compares, on a few items and with a
short budget, how often each form produces steps that boundaries.StepBoundaries accepts:

  user     the question with boundaries.STEP_REQUEST, thinking opened (steps_run.py's request)
  user+    the same, with the thinking started by 'Step 1:'
  system   the request as a system message, the question alone, thinking opened
  system+  the same, with the thinking started by 'Step 1:'

Only counts are written; no model text.  Usage: steps_pilot.py MODEL OUT.json [N_AIME] [N_MMLU] [TOKENS]
"""
import fcntl
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import steps_run as sr

boundaries, study, ctl, gr, base = sr.boundaries, sr.study, sr.ctl, sr.gr, sr.base
REQUEST = boundaries.STEP_REQUEST
START = 'Step 1:'


def prompts(tokenizer, spec, question):
    user = ctl.think_prompt(tokenizer, spec, question + REQUEST)
    sr.require(user.endswith('<think>\n'), 'thinking is not open')
    system = tokenizer.apply_chat_template(
        [{'role': 'system', 'content': REQUEST.strip()}, {'role': 'user', 'content': question}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True)
    system = system if system.endswith('<think>\n') else system + '<think>\n'
    return {'user': user, 'user+': user + START, 'system': system, 'system+': system + START}


def count(text):
    detector = boundaries.StepBoundaries()
    steps = []
    for m in re.finditer(r'\n', text + '\n'):  # every line end is a point where a step may close
        if (s := detector.check(text[:m.start()])) is not None:
            steps.append(s)
    think = text.split('</think>', 1)[0]
    return {'valid_steps': len(steps), 'last_step': steps[-1] if steps else 0, 'errors': len(detector.errors),
            'open_lines': len(boundaries.OPEN.findall(think)), 'end_lines': len(boundaries.END.findall(think)),
            'closed_thinking': '</think>' in text}


def main():
    model_key, out = sys.argv[1], Path(sys.argv[2])
    n_aime, n_mmlu, tokens = (int(a) for a in (sys.argv[3:6] + ['3', '2', '3000'][len(sys.argv[3:6]):]))
    sr.require(not out.exists(), 'the output exists; use a new file')
    data, cfg, _, _ = base.setup()
    rows = []
    with (base.BASE/'.controlled-pilot.lock').open('a+') as gpu:
        fcntl.flock(gpu, fcntl.LOCK_SH)
        models, _ = gr.load(cfg, [model_key])
        model = models[model_key]
        import torch
        from transformers import set_seed
        try:
            for dataset, n in ((sr.AIME, n_aime), (sr.MMLU, n_mmlu)):
                for item in data[dataset][:n]:
                    question = study.question_prompt(item, 3)
                    sampling = cfg[dataset]['sampling'] if 'sampling' in cfg[dataset] else cfg['sampling']
                    for form, prompt in prompts(model.tokenizer, model.spec, question).items():
                        start = prompt[prompt.rindex('<think>\n') + len('<think>\n'):]
                        ids = model.tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to(model.device)
                        set_seed(study.case_seed(17, item['id'], model.spec.key))
                        with torch.inference_mode():
                            gen = model.model.generate(**ids, do_sample=True, max_new_tokens=tokens,
                                                       temperature=sampling['temperature'], top_p=sampling['top_p'],
                                                       top_k=sampling['top_k'])
                        new = gen[0, ids['input_ids'].shape[-1]:].tolist()
                        text = start + model.tokenizer.decode(new, skip_special_tokens=False)
                        rows.append(dict(model=model_key, dataset=dataset, item=item['id'], form=form,
                                         generated=len(new), **count(text)))
                        print(json.dumps(rows[-1]), flush=True)
        finally:
            model.close()
    study.atomic_json(out, dict(tokens=tokens, rows=rows))


if __name__ == '__main__':
    main()

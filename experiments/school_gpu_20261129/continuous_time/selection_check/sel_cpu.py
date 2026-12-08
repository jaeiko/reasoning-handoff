"""CPU check of MMLU-Pro receivers on corrected cuts (choice_selection_v1).

One forward pass per prompt: prompt + '<answer' then the label token. Records the
most likely label and P(gold) at the run's temperature 0.6 over the item's labels.
GPU runs sampled with a seed; this CPU check is a stable proxy, not a replay.
"""
import gzip, json, os, re, sys, time
os.chdir('/home/work/urp-trade-off/handoff-restart-20261126-v2')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(int(os.environ.get('THREADS', '6')))
REPO = {'qwen3_4b': ('Qwen/Qwen3-4B', '1cfa9a7208912126459214e8b04321603b3df60c'),
        'qwen3_8b': ('Qwen/Qwen3-8B', 'b968826d9c46dd6066d109eabc6255188de91218')}
OUT = os.environ.get('OUT', 'claude-check/sel_cpu.jsonl')
done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        r = json.loads(line); done.add((r['pair'], r['variant']))
reqs = [json.loads(l) for l in open(os.environ.get('REQ', 'claude-check/sel_requests.jsonl'))]
log = open('claude-check/sel_cpu.log', 'a')
def L(*a):
    print(time.strftime('%H:%M:%S'), *a, file=log, flush=True)
jobs = []
for r in reqs:
    if 'old_prompt' in r:
        old_prompt = r['old_prompt']
    else:
        pr = json.load(open('paired-dispatch-1130-r1/pairs/%s.json' % r['pair']))
        old_prompt = json.load(gzip.open('paired-dispatch-1130-r1/' + pr['receiver_file']))['raw']['stages'][0]['prompt']
    jobs.append((r, 'new_cut', r['prompt']))
    jobs.append((r, 'old_cut', old_prompt))
jobs.sort(key=lambda j: (j[0]['receiver'], j[1] != 'new_cut'))
model = None; current = None
for r, variant, prompt in jobs:
    if (r['pair'], variant) in done:
        continue
    if r['receiver'] != current:
        model = None
        repo, rev = REPO[r['receiver']]
        tok = AutoTokenizer.from_pretrained(repo, revision=rev)
        model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, torch_dtype=torch.float32).eval()
        current = r['receiver']; L('loaded', current)
        ref = tok.encode('<answer>H</answer>', add_special_tokens=False)
        assert ref == [27, 9217, 60500, 522, 9217, 29], ref
    user = prompt.split('<|im_start|>assistant')[0]
    labels = re.findall(r'(?m)^\(([A-Z])\)[ \t]', user)
    cand = {}
    for x in labels:
        ids = tok.encode('<answer>%s</answer>' % x, add_special_tokens=False)
        assert ids[:2] == [27, 9217] and len(ids) == 6, (x, ids)
        cand[x] = ids[2]
    ids = tok.encode(prompt, add_special_tokens=False) + [27, 9217]
    t0 = time.time()
    with torch.inference_mode():
        logits = model(torch.tensor([ids])).logits[0, -1]
    sub = torch.tensor([logits[cand[x]].item() for x in labels])
    p = torch.softmax(sub / 0.6, 0)
    best = labels[int(p.argmax())]
    row = dict(pair=r['pair'], variant=variant, key=r['key'], receiver=r['receiver'], gold=r['gold'],
               argmax=best, correct=best == r['gold'], p_gold=float(p[labels.index(r['gold'])]),
               input_tokens=len(ids) - 2, seconds=time.time() - t0)
    with open(OUT, 'a') as f:
        f.write(json.dumps(row) + '\n')
    L(variant, r['pair'][:8], len(ids), round(row['seconds'], 1), best, r['gold'])
L('finished')

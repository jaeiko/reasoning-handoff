"""Turn the recorded token counts of the handoff runs into latencies under vLLM.

The handoff runs were timed on Hugging Face transformers, where Qwen3-4B and Qwen3-8B decoded at
about the same speed. vllm_speed.py measured both models under vLLM on the same GPU. This script
takes the per-run token counts of rep-audit.json (one line per run, written by handoff_audit.py)
and prices them with the measured vLLM curves:

  provider   the question prompt, then the provider's tokens up to the cut
  receiver   the question prompt plus the received prefix, then the receiver's own tokens
  alone      each model alone from the question prompt, with the tokens it wrote alone

The question prompt length is one number per dataset (the median of the saved receiver requests,
given on the command line); it changes a run by well under a second. Nothing here reads model
output or changes a record; the recorded HF seconds are put beside the vLLM ones unchanged.

    python vllm_latency.py --speed qwen3_4b=speed-qwen3_4b.json qwen3_8b=speed-qwen3_8b.json \
        --audit rep-audit.json --question aime2025=150 mmlupro=330 --out vllm-latency.json
"""
import argparse
import json
from collections import Counter, defaultdict
from statistics import mean

from vllm_speed import predict


def parse_pairs(values, cast):
    out = {}
    for value in values:
        key, _, rest = value.partition('=')
        if not key or not rest:
            raise ValueError('expected key=value, got ' + value)
        out[key] = cast(rest)
    return out


def priced(row, curves, question):
    """vLLM seconds of one audited run, or None when a count it needs is missing."""
    provider, receiver = row['direction'].split('->')
    q = question[row['dataset']]
    alone, provider_alone, got = row.get('alone') or {}, row.get('provider_alone') or {}, row['receiver']
    counts = (row.get('prefix_tokens'), got.get('tokens'), alone.get('tokens'), provider_alone.get('tokens'))
    if any(n is None for n in counts):
        return None
    prefix, received, solo, provider_solo = counts
    give = predict(curves[provider], q, prefix) if prefix > 0 else 0.0
    take = predict(curves[receiver], q + prefix, max(received, 1))
    return {
        'provider': give, 'receiver': take, 'handoff': give + take,
        'receiver_alone': predict(curves[receiver], q, max(solo, 1)),
        'provider_alone': predict(curves[provider], q, max(provider_solo, 1)),
        'hf_provider': row['donor_seconds'], 'hf_receiver': got['seconds'],
        'hf_handoff': row['donor_seconds'] + got['seconds'],
        'hf_receiver_alone': alone['seconds'], 'hf_provider_alone': provider_alone['seconds'],
        'tokens': {'provider': prefix, 'receiver': received, 'receiver_alone': solo,
                   'provider_alone': provider_solo},
    }


def summarize(rows, curves, question):
    groups, skipped = defaultdict(list), Counter()
    for row in rows:
        if 'direction' not in row:
            continue
        p = priced(row, curves, question)
        key = (row['dataset'], row['direction'])
        if p is None:
            skipped[key] += 1
            continue
        groups[key].append(p)
    out = []
    for (dataset, direction), runs in sorted(groups.items()):
        means = {k: mean(r[k] for r in runs) for k in runs[0] if k != 'tokens'}
        tokens = {k: mean(r['tokens'][k] for r in runs) for k in runs[0]['tokens']}
        big = 'provider_alone' if direction.startswith('qwen3_8b') else 'receiver_alone'
        out.append({'dataset': dataset, 'direction': direction, 'runs': len(runs),
                    'skipped': skipped[(dataset, direction)], 'mean_seconds': means, 'mean_tokens': tokens,
                    'vllm_handoff_over_8b_alone': means['handoff'] / means[big],
                    'hf_handoff_over_8b_alone': means['hf_handoff'] / means['hf_' + big]})
    return out


def speeds(curve):
    """Tokens per second of decode and seconds of prefill at each measured context."""
    return [{'context': p['context'], 'prefill_seconds': p['prefill_seconds'],
             'decode_tokens_per_second': 1 / p['decode_seconds_per_token']} for p in curve]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--speed', nargs='+', required=True, help='model=speed json from vllm_speed.py')
    parser.add_argument('--audit', required=True, help='rep-audit.json, one JSON object per line')
    parser.add_argument('--question', nargs='+', required=True, help='dataset=question prompt tokens')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    files = parse_pairs(args.speed, str)
    measured = {}
    for k, v in files.items():
        with open(v) as f:
            measured[k] = json.load(f)
    curves = {k: m['curve'] for k, m in measured.items()}
    question = parse_pairs(args.question, int)
    with open(args.audit) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    result = {'question_tokens': question,
              'engines': {k: {x: m[x] for x in ('vllm', 'torch', 'gpu', 'load_seconds', 'max_model_len',
                                                'gpu_memory_utilization', 'validation')}
                          for k, m in measured.items()},
              'speeds': {k: speeds(c) for k, c in curves.items()},
              'groups': summarize(rows, curves, question)}
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=1)
    for g in result['groups']:
        s = g['mean_seconds']
        print(g['dataset'], g['direction'], g['runs'], round(s['handoff'], 1), round(s['provider_alone'], 1),
              round(s['receiver_alone'], 1), round(g['vllm_handoff_over_8b_alone'], 3),
              round(g['hf_handoff_over_8b_alone'], 3))


if __name__ == '__main__':
    main()

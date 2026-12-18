"""Measure prefill and per-token decode time of Qwen3-4B and Qwen3-8B under vLLM.

The handoff experiments ran on Hugging Face transformers at batch size 1. There the two models
decoded at about the same speed, so the recorded wall times cannot show a smaller model being
faster. This script measures the same two models under vLLM on the same GPU, one request at a
time, so that the recorded token counts can be turned into latencies for a serving engine.

For each context length c it times a request with c prompt tokens and 1 output token (prefill),
and a request with c prompt tokens and 1 + D output tokens. The decode time per token at
context c is the difference divided by D. Every output length is forced (ignore_eos), so the
measurement does not depend on what the model writes. A final long generation checks that the
per-token curve, summed over contexts, reproduces a measured long request.

Nothing here reads or changes experiment records. Run it in its own virtual environment:

    python vllm_speed.py bench --model qwen3_8b --out speed-qwen3_8b.json
"""
import argparse
import itertools
import json
import math
import platform
import statistics
import time

MODELS = {
    'qwen3_4b': ('Qwen/Qwen3-4B', '1cfa9a7208912126459214e8b04321603b3df60c'),
    'qwen3_8b': ('Qwen/Qwen3-8B', 'b968826d9c46dd6066d109eabc6255188de91218'),
}
CONTEXT_LIMIT = 40960
CONTEXTS = (16, 1024, 2048, 4096, 8192, 16384, 24576, 32768, 38912)
SAMPLING = {'temperature': 0.6, 'top_p': 0.95, 'top_k': 20}
FILLER = ('Let me compute the sum carefully. First, the number of ways to choose two of the '
          'points is 15, and each pair gives one chord, so we check each case in turn and '
          'verify the result against the constraint before moving on. ')


def prompt_ids(base, length):
    """Exactly `length` token ids, cycling through `base`."""
    if length < 1 or not base:
        raise ValueError('need a positive length and a non-empty base')
    reps = length // len(base) + 1
    return (list(base) * reps)[:length]


def summarize(context, prefill_runs, total_runs, decode):
    """Median prefill time and per-token decode time at one context length.

    The D decode steps run at contexts c+1 .. c+D, so their mean time is placed at c + (D+1)/2.
    """
    prefill = statistics.median(prefill_runs)
    total = statistics.median(total_runs)
    return {'context': context, 'decode_tokens': decode,
            'decode_context': context + (decode + 1) / 2,
            'prefill_seconds': prefill, 'total_seconds': total,
            'decode_seconds_per_token': (total - prefill) / decode,
            'prefill_runs': list(prefill_runs), 'total_runs': list(total_runs)}


def interpolate(points, x):
    """Piecewise-linear value at x from sorted (x, y) points, flat outside the measured range."""
    if x <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in itertools.pairwise(points):
        if x <= x1:
            return y0 + (x - x0) / (x1 - x0) * (y1 - y0)
    return points[-1][1]


def predict(curve, prompt, generated):
    """Seconds for `prompt` prompt tokens then `generated` output tokens, from a measured curve.

    The first output token comes with the prefill. The other generated - 1 tokens are decode steps
    at contexts prompt+1 .. prompt+generated-1, summed exactly over the piecewise-linear curve.
    """
    if generated < 1:
        raise ValueError('generated must be at least 1')
    pre = sorted((p['context'], p['prefill_seconds']) for p in curve)
    dec = sorted((p['decode_context'], p['decode_seconds_per_token']) for p in curve)
    seconds = interpolate(pre, prompt)
    a, end = prompt + 1, prompt + generated
    while a < end:
        b = end
        for x, _ in dec:
            if a < x and math.ceil(x) < end:
                b = math.ceil(x)
                break
        # contexts a .. b-1 lie on one linear piece, so their sum is n times the mean of the ends
        seconds += (b - a) * (interpolate(dec, a) + interpolate(dec, b - 1)) / 2
        a = b
    return seconds


def measure(run, base, contexts, decode, reps, validate):
    """Time every context with `run(ids, n) -> seconds`, then one long validation request."""
    run(prompt_ids(base, 64), 32)  # warm-up, not recorded
    curve = []
    for c in contexts:
        if c + 1 + decode > CONTEXT_LIMIT:
            raise ValueError(f'context {c} + {decode + 1} output tokens exceeds {CONTEXT_LIMIT}')
        ids = prompt_ids(base, c)
        prefill = [run(ids, 1) for _ in range(reps)]
        total = [run(ids, 1 + decode) for _ in range(reps)]
        curve.append(summarize(c, prefill, total, decode))
    check = None
    if validate:
        prompt, n = validate
        measured = run(prompt_ids(base, prompt), n)
        expected = predict(curve, prompt, n)
        check = {'prompt': prompt, 'generated': n, 'measured_seconds': measured,
                 'predicted_seconds': expected, 'relative_error': (expected - measured) / measured}
    return curve, check


def vllm_runner(key, gpu_mem, max_len, local_dir=None):
    import os

    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    repo, revision = MODELS[key]
    if local_dir:
        # A cached snapshot directory: its name must be the pinned revision.
        if os.path.basename(os.path.normpath(local_dir)) != revision:
            raise ValueError(f'{local_dir} is not the pinned snapshot {revision}')
        source = {'model': local_dir, 'tokenizer': local_dir}
    else:
        source = {'model': repo, 'revision': revision, 'tokenizer_revision': revision}
    started = time.perf_counter()
    llm = LLM(**source, dtype='bfloat16', max_model_len=max_len, gpu_memory_utilization=gpu_mem,
              max_num_seqs=1, enable_prefix_caching=False, seed=0)
    load = time.perf_counter() - started
    tokenizer = llm.get_tokenizer()
    base = tokenizer.encode(FILLER, add_special_tokens=False)

    def run(ids, n):
        params = SamplingParams(max_tokens=n, min_tokens=n, ignore_eos=True, seed=0, **SAMPLING)
        t = time.perf_counter()
        out = llm.generate([TokensPrompt(prompt_token_ids=ids)], params, use_tqdm=False)
        seconds = time.perf_counter() - t
        if len(out[0].outputs[0].token_ids) != n:
            raise RuntimeError(f'asked for {n} tokens, got {len(out[0].outputs[0].token_ids)}')
        return seconds

    meta = {'engine': 'vllm', 'vllm': vllm.__version__, 'torch': torch.__version__,
            'gpu': torch.cuda.get_device_name(0), 'repo': repo, 'revision': revision,
            'loaded_from': 'snapshot directory' if local_dir else 'hub', 'load_seconds': load,
            'gpu_memory_utilization': gpu_mem, 'max_model_len': max_len}
    return run, base, meta


def bench(args):
    run, base, meta = vllm_runner(args.model, args.gpu_mem, args.max_model_len, args.local_dir)
    started = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    curve, check = measure(run, base, args.contexts, args.decode, args.reps,
                           (args.validate_prompt, args.validate) if args.validate else None)
    result = dict(meta, model=args.model, started=started, python=platform.python_version(),
                  batch_size=1, sampling=SAMPLING, decode_tokens=args.decode, reps=args.reps,
                  curve=curve, validation=check)
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=1)
    for p in curve:
        print(p['context'], round(p['prefill_seconds'], 4), round(1 / p['decode_seconds_per_token'], 1))
    if check:
        print('validation', round(check['measured_seconds'], 1), round(check['predicted_seconds'], 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    b = sub.add_parser('bench')
    b.add_argument('--model', choices=sorted(MODELS), required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--contexts', type=int, nargs='+', default=list(CONTEXTS))
    b.add_argument('--decode', type=int, default=256)
    b.add_argument('--reps', type=int, default=3)
    b.add_argument('--validate', type=int, default=16384, help='output tokens of the check; 0 skips it')
    b.add_argument('--validate-prompt', type=int, default=512)
    b.add_argument('--gpu-mem', type=float, default=0.92)
    b.add_argument('--max-model-len', type=int, default=CONTEXT_LIMIT)
    b.add_argument('--local-dir', help='cached snapshot directory named by the pinned revision')
    args = parser.parse_args()
    bench(args)


if __name__ == '__main__':
    main()

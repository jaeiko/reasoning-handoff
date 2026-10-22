"""가중치 다운로드 없이 고정 revision의 실제 토크나이저를 검증한다."""

import argparse
import json

from transformers import AutoTokenizer

from handoff.core import MODELS, atomic_json, make_prompt, parse_trace


parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="+", default=list(MODELS))
parser.add_argument("--output", default="runs/template_check.json")
args = parser.parse_args()
results = []
for key in args.models:
    spec = MODELS[key]
    tokenizer = AutoTokenizer.from_pretrained(
        spec.repo, revision=spec.revision, trust_remote_code=False
    )
    on = make_prompt(tokenizer, spec, "Compute 1 + 1.", True)
    off = make_prompt(tokenizer, spec, "Compute 1 + 1.", False)
    injected = make_prompt(tokenizer, spec, "Compute 1 + 1.", False, "The sum is two.")
    assert on != off
    assert injected.rstrip().endswith(spec.closing)
    opening = "" if on.rstrip().endswith(spec.opening.rstrip()) else spec.opening
    synthetic = opening + "A test trace.\n" + spec.closing + "<answer>2</answer>"
    parsed = parse_trace(tokenizer.encode(synthetic, add_special_tokens=False), tokenizer, spec, on)
    assert parsed["status"] == "complete", parsed
    assert parsed["answer_text"] == "<answer>2</answer>"
    results.append(
        {
            "model": key,
            "repo": spec.repo,
            "revision": spec.revision,
            "on_suffix": on[-100:],
            "off_suffix": off[-100:],
            "injected_suffix": injected[-120:],
            "passed": True,
            "scope": "tokenizer_and_template_only_no_generation",
        }
    )
    print(key, "OK", flush=True)
atomic_json(args.output, results)
print(json.dumps({"output": args.output, "count": len(results)}, ensure_ascii=False))

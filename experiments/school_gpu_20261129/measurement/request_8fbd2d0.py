from handoff.controlled import ContextBudgetError, IntegrityError, context_limit, digest, now, time

def request(journal, model, prompt, budget, seed, config, stage, *, domain=None, stop_think=False,
            thinking_budget=None):
    tokenizer = model.tokenizer
    n_input = len(tokenizer.encode(prompt, add_special_tokens=False))
    if budget < 1 or n_input + budget > context_limit(model):
        raise ContextBudgetError("입력과 예약 출력이 문맥 한도를 초과합니다")
    journal.active["pending_stage"] = {"name": stage, "prompt": prompt, "prompt_digest": digest(prompt),
                                       "budget": budget, "seed": seed, "model": model.spec.key,
                                       "sampling": config["sampling"], "input_tokens": n_input,
                                       "started_at_utc": now(), "thinking_budget": thinking_budget}
    journal.checkpoint()
    started = time.perf_counter()
    options = {"thinking_budget": thinking_budget} if thinking_budget is not None else {}
    output = model.generate(prompt, budget, seed, config["sampling"], stop_think=stop_think,
                            answer_domain=domain, thinking=thinking_budget is not None, fit_context=False,
                            prefill_chunk_size=config["prefill_chunk_size"], **options)
    elapsed = time.perf_counter() - started
    if (type(output["input_tokens"]) is not int or type(output["output_tokens"]) is not int
            or output["input_tokens"] != n_input or output["output_tokens"] != len(output["ids"])
            or output["output_tokens"] > budget
            or tokenizer.decode(output["ids"], skip_special_tokens=False) != output["raw_text"]):
        raise IntegrityError("실제 생성 토큰·입력 길이·예산 또는 원문이 일치하지 않습니다")
    journal.active["stages"].append({**journal.active["pending_stage"], "generation": output,
                                     "request_seconds": elapsed if journal.backend != "mock" else None})
    journal.active["pending_stage"] = None
    journal.checkpoint()
    return output

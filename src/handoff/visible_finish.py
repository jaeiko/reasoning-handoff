"""One visible calculation, followed by a finite answer, in one model request."""
import time

from .backend import ContextBudgetError
from .contracts import FiniteAnswerGrammar, answer_domain
from .core import evaluate_output


INSTRUCTION = ("Use one short line of arithmetic to finish the calculation. On the next line give "
               "the final answer in <answer>VALUE</answer>. For choices, VALUE is the option label.")


def validate_work(*, lines, work_limit):
    if type(lines) is not int or type(work_limit) is not int or (lines, work_limit) not in {(1, 96), (3, 192)}:
        raise ValueError("Expected one line / 96 visible tokens or three lines / 192 visible tokens")


class CalculationFormat:
    def __init__(self, tokenizer, domain, input_size, *, lines, work_limit, penalty):
        validate_work(lines=lines, work_limit=work_limit)
        self.tokenizer = tokenizer
        self.input_size = input_size
        self.lines = lines
        self.work_limit = work_limit
        self.penalty = penalty
        self.answer_start = None
        self.forced = False
        self.newline, = tokenizer.encode("\n", add_special_tokens=False)
        self.opening = tokenizer.encode("<answer>", add_special_tokens=False)
        self.grammar = FiniteAnswerGrammar(tokenizer, domain, input_size, [], False)

    def __call__(self, input_ids, scores):
        output = input_ids[0, self.input_size:]
        if self.penalty:
            scores[0, output.unique()] -= self.penalty
        if self.answer_start is None and len(output):
            size = input_ids.shape[-1]
            last_id = output[-1].item()
            if self.forced:
                self.answer_start = size
            elif "\n" in self.tokenizer.decode([last_id], skip_special_tokens=False):
                work = self.tokenizer.decode(output.tolist(), skip_special_tokens=False)
                if work.count("\n") >= self.lines or work.endswith("\n\n"):
                    self.answer_start = size
            elif last_id == self.opening[-1] and output[-len(self.opening):].tolist() == self.opening:
                self.answer_start = size - len(self.opening)
        if self.answer_start is not None:
            self.grammar.start = self.answer_start
            return self.grammar(input_ids, scores)
        if len(output) >= self.work_limit:
            self.forced = True
            masked = scores.new_full(scores.shape, float("-inf"))
            masked[:, self.newline] = 0
            return masked
        scores[:, self.tokenizer.all_special_ids] = float("-inf")
        return scores


class CompleteAnswer:
    def __init__(self, rules):
        self.rules = rules

    def __call__(self, input_ids, scores, **kwargs):
        return self.rules.answer_start is not None and self.rules.grammar.completed(input_ids)


def generate(model, prompt, item, seed, config, *, lines=1, work_limit=96):
    validate_work(lines=lines, work_limit=work_limit)
    import torch
    from transformers import LogitsProcessorList, StoppingCriteriaList, set_seed
    from .controlled import context_limit

    start = time.perf_counter()
    tok = model.tokenizer
    inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    size = inputs["input_ids"].shape[-1]
    sampling = config["sampling"]
    rules = CalculationFormat(tok, answer_domain(item), size, lines=lines, work_limit=work_limit,
                              penalty=sampling.get("presence_penalty", 0.0))
    budget = work_limit + 1 + rules.grammar.max_answer_tokens
    if size + budget > context_limit(model):
        raise ContextBudgetError("Receiver context cannot fit the source plus the declared visible calculation")
    chunk = config["prefill_chunk_size"]
    options = {"prefill_chunk_size": chunk} if size > chunk else {}
    set_seed(seed)
    torch.cuda.synchronize(model.device)
    with torch.inference_mode():
        output = model.model.generate(
            **inputs, do_sample=True, max_new_tokens=budget, temperature=sampling["temperature"],
            top_p=sampling["top_p"], top_k=sampling["top_k"], repetition_penalty=1.0,
            logits_processor=LogitsProcessorList([rules]), stopping_criteria=StoppingCriteriaList([CompleteAnswer(rules)]),
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id, **options,
        )
    torch.cuda.synchronize(model.device)
    elapsed = time.perf_counter() - start
    ids = output[0, size:].tolist()
    cut = rules.answer_start - size if rules.answer_start is not None else len(ids)
    work = tok.decode(ids[:cut], skip_special_tokens=False).strip()
    answer = tok.decode(ids[cut:], skip_special_tokens=False)
    end = "answer_closed" if rules.answer_start is not None and rules.grammar.completed(output) else "length"
    result = evaluate_output({"text": answer, "raw_text": answer, "finish_reason": end}, item, True, True)
    clean = (0 < len([s for s in work.splitlines() if s.strip()]) <= lines
             and "<answer>" not in work and "</answer>" not in work)
    result.update(correct=bool(result["correct"] and clean),
                  output_contract_valid=bool(result["output_contract_valid"] and clean))
    generation = {"ids": ids, "raw_text": tok.decode(ids, skip_special_tokens=False), "input_tokens": size,
                  "output_tokens": len(ids), "visible_work": work, "visible_tokens": cut, "answer_raw_text": answer,
                  "forced_work_end": rules.forced, "finish_reason": end}
    return generation, result, elapsed

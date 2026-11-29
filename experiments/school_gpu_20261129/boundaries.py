"""Live observation of existing Hugging Face generation, without editing its sampled tokens."""
import contextlib
import random
import re
import time

STEP_REQUEST = (
    "\n\nInside your reasoning, solve this problem in exactly ten substantive, numbered steps. "
    "Write each step only when doing the actual work, not as a list of planned topics. "
    "Start each step on a new line with 'Step N:' and finish its work on a new line with "
    "'[END STEP N]', using the actual number from 1 to 10 in both places. "
    "Then proceed to the next step. Give your final answer after finishing the reasoning. "
    "Keep the final answer or option label out of the numbered steps."
)
OPEN = re.compile(r'(?im)^[ \t]*(?:\*\*)?step[ \t]+(10|[1-9])[ \t]*:(?:\*\*)?[ \t]*')
END = re.compile(r'(?im)^[ \t]*\[end[ \t]+step[ \t]+(10|[1-9])\][ \t]*(?=\r?\n|$)')


class StepBoundaries:
    def __init__(self):
        self.previous = 0
        self.completed = 0
        self.errors = []

    def check(self, text):
        """Accept one newly completed, nonempty step before reading any subsequent text."""
        fresh = text[self.previous:]
        ends = list(END.finditer(fresh))
        if not ends:
            return None
        latest = ends[-1]
        if fresh[latest.end():].strip():
            return None
        start, end = self.previous, self.previous + latest.end()
        seq = int(latest[1])
        opens = list(OPEN.finditer(fresh[:latest.start()]))
        valid = (len(ends) == 1 and len(opens) == 1 and int(opens[0][1]) == seq
                 and seq == self.completed + 1)
        body = fresh[opens[0].end():latest.start()].strip() if len(opens) == 1 else ''
        if not valid or not re.search(r'[\w\d]', body):
            event = (seq, start, end)
            if event not in self.errors:
                self.errors.append(event)
            return None
        self.previous, self.completed = end, seq
        return seq


class TokenClock:
    def __init__(self, model, on_step=None):
        self.model = model
        self.on_step = on_step
        self.prefix_size = None
        self.started = None
        self.ticks_us = []
        self.receiver_pause = 0.0
        self.detector = StepBoundaries()
        self.close_token_ids = set()
        if on_step:
            # Use token pieces containing ']' (including fused ]\n), not an assumed single token ID.
            vocab = model.tokenizer.get_vocab()
            self.close_token_ids = {n for piece,n in vocab.items() if ']' in piece}

    def start(self):
        self.started = time.perf_counter()

    def __call__(self, input_ids, scores, **kwargs):
        n = input_ids.shape[-1] - self.prefix_size
        if n != len(self.ticks_us) + 1:
            raise RuntimeError('missing or duplicate generated-token observation')
        if self.model.device.startswith('cuda'):
            self.model.torch.cuda.synchronize(self.model.device)
        elapsed = time.perf_counter() - self.started - self.receiver_pause
        self.ticks_us.append(round(1e6 * elapsed))
        if self.on_step and int(input_ids[0,-1]) in self.close_token_ids:
            # Pause donor accounting only for the separately timed receiver work and disk checkpoint.
            ids = input_ids[0,self.prefix_size:].tolist()
            text = self.model.tokenizer.decode(ids, skip_special_tokens=False)
            step = self.detector.check(text)
            if step is not None:
                before = time.perf_counter()
                with preserve_sampling(self.model.torch):
                    self.on_step(step, ids, text, elapsed)
                self.receiver_pause += time.perf_counter() - before
                if step == 10:
                    return True
        return False


@contextlib.contextmanager
def preserve_sampling(torch):
    import numpy as np
    a, b = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            yield
    finally:
        np.random.set_state(b)
        random.setstate(a)


@contextlib.contextmanager
def observe(model, clock):
    inner = model.model
    original = inner.generate
    had_override = 'generate' in vars(inner)
    def instrument(*args, **kwargs):
        clock.prefix_size = kwargs['input_ids'].shape[-1]
        kwargs['stopping_criteria'].append(clock)
        return original(*args, **kwargs)
    inner.generate = instrument
    try:
        clock.start()
        yield
    finally:
        if had_override:
            inner.generate = original
        else:
            del inner.generate

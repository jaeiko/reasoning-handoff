"""Observe a cumulative timestamp when each real output token becomes available."""

import contextlib
import time


class TokenClock:
    def __init__(self, model):
        self.model = model
        self.prefix_size = None
        self.started = None
        self.ticks_us = []

    def start(self):
        self.started = time.perf_counter()

    def __call__(self, input_ids, scores, **kwargs):
        n = input_ids.shape[-1] - self.prefix_size
        if n != len(self.ticks_us) + 1:
            raise RuntimeError("Missing or duplicate token timestamp")
        if self.model.device.startswith("cuda"):
            self.model.torch.cuda.synchronize(self.model.device)
        self.ticks_us.append(round((time.perf_counter() - self.started) * 1_000_000))
        return False


@contextlib.contextmanager
def observe(model, clock):
    inner = model.model
    original = inner.generate
    had_override = "generate" in vars(inner)

    def instrument(*args, **kwargs):
        clock.prefix_size = kwargs["input_ids"].shape[-1]
        kwargs["stopping_criteria"].append(clock)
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

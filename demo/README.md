# LogiQA demo

Two terminal programs, shown on slides 15 and 18 of the final presentation.

| Program | What it shows | Needs |
|---|---|---|
| `live_handoff.py` | One LogiQA question, live. Qwen3-1.7B drafts, the draft is cut at a token cap, and Qwen3-4B finishes the same draft twice: answering right away and keeping on reasoning | NVIDIA GPU with about 9 GB of free memory |
| `replay_all.py` | The 600 saved A100 handoffs (Qwen3-4B ↔ 8B), replayed fast. Nothing is generated | The saved run records |

`live_handoff.py` uses the prompts, cuts, sampling and seeds of the experiment code in `src/handoff`. It only adds the display.

## Run it

From the repository root, after installing the package and a CUDA build of PyTorch:

```bash
python -m handoff.cli prepare --dataset logiqa --partition pilot --seed 20261022 --limit 100 --output data/pilot_logiqa_100.jsonl

HF_HUB_OFFLINE=0 python demo/live_handoff.py        # the first run downloads the two models
python demo/live_handoff.py --item 7303 --cap 256   # another question, another cap
python demo/replay_all.py --seconds 30
```

On Windows PowerShell, set the variable first: `$env:HF_HUB_OFFLINE = "0"`.

`replay_all.py` reads the records described in [`experiments/logiqa_option_coverage`](../experiments/logiqa_option_coverage/README.md#records). They are not in this repository. Logs of the live demo go to `demo/logs/`.

One question with one seed shows the process, not the accuracy.

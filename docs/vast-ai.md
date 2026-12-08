# Vast.ai: Qwen3 4B·8B LogiQA 100

This runs on one or two rented GPUs. The exposure detector is fixed to **v6**: the pipeline stops before any generation if it is not. It covers generation, audit, summary and the v6 exposure-detector candidates. Judging the candidates happens offline after download ([offline-exposure-judgment.md](offline-exposure-judgment.md)).

## 1. Rent an instance

| Item | Value |
|---|---|
| GPU | **A100 80GB ×2** (recommended) or ×1. With two GPUs, offline and online run at once, so the run finishes in about half the time for about the same total cost. An H100 is faster. |
| Driver | `CUDA ≥ 12.8` in the offer filter (otherwise setup stops) |
| Disk | **≥ 80 GB** (venv about 10 GB, both models about 25 GB, plus results) |
| Image | Any Ubuntu 22.04/24.04 image with SSH, e.g. the PyTorch or CUDA template. Setup creates its own Python 3.12 venv, so the image's Python does not matter. |
| Launch | SSH |

## 2. Clone

The repository is private. Use a fine-grained token with read access to `jaeiko/reasoning-handoff`. The commands below take the token out of the saved remote URL.

```bash
cd /workspace
read -rs GITHUB_TOKEN   # paste the token, press Enter
git clone -b feat/offline-exposure-judgment \
  "https://x-access-token:${GITHUB_TOKEN}@github.com/jaeiko/reasoning-handoff.git"
cd reasoning-handoff
git remote set-url origin https://github.com/jaeiko/reasoning-handoff.git
unset GITHUB_TOKEN
```

## 3. Setup (about 10–20 minutes)

```bash
bash scripts/vast_setup.sh
```

This installs uv, git and tmux if they are missing. It creates `.venv` with Python 3.12, installs the pinned torch build that matches the driver, then runs the tests, `doctor` and `preflight`. It stops on the first error.

## 4. Run

```bash
bash scripts/vast_run.sh            # 100 items, label vast_qwen3_4b_8b_logiqa100_fg
bash scripts/vast_status.sh         # progress (records / planned), GPU use
tail -f runs/vast_qwen3_4b_8b_logiqa100_fg.offline.log
```

The run is detached (`setsid nohup`), so closing SSH does not stop it.

With **two GPUs**, GPU 0 runs the offline part (solo → handoff) and GPU 1 runs the online part (both models resident) at the same time. The parts write separate folders and logs (`runs/<label>.offline.log`, `runs/<label>.online.log`) and need no merging. With one GPU, both parts run in order into `runs/<label>.log`.

Steps:

1. Prepare the data: the same seeded 100 LogiQA dev items as the local run.
2. Solo: 400 records.
3. Offline handoff and self (force answer): 1000 records.
4. Offline receiver free generation (`handoff_fg`, `self_fg`): 1000 records on the very same saved donor cuts. See below.
5. Online in both directions with both models resident: 1000 records.
6. Audit and summarize.
7. `export-candidates` and `conditional-accuracy`. Without judgments, every group with candidates is `pending_judgment`.

Each log ends with `=== DONE` or `=== FAILED`.

If the run fails or the instance restarts, run `bash scripts/vast_run.sh` again. Saved records are skipped. Resume on the same GPU split. The run fingerprint includes the GPU, so a **different** instance needs a new label: `bash scripts/vast_run.sh 100 vast_..._b`.

### Receiver free generation

The default config `configs/pilot_qwen3_4b_8b_v2_fg.json` is `pilot_qwen3_4b_8b_v2.json` plus `"receiver_free_generation": true`. It adds two offline conditions next to the force-answer `handoff` and `self`:

| Condition | Receiver prompt | Generation |
|---|---|---|
| `handoff` / `self` (unchanged) | prefix inside a **closed** thinking block, thinking OFF | at most `receiver_max_new_tokens` (2048) |
| `handoff_fg` / `self_fg` | thinking ON, the **same** saved cut inside an **open** thinking block; nothing appended after it | sampling `on`, at most `provider_max_new_tokens` (32768) new tokens, shortened only by the model's context limit |

Each `_fg` record points to the same solo donor record (`source_record_digest`) and stores the same `prefix` as its force-answer pair. It also stores the continued thought (`continuation`) and grades only the answer after the receiver closes thinking. A receiver that never closes thinking is an incomplete failure, not a retry. Exposure candidates are shared: one judgment of a prefix covers both receivers.

Free generation is thinking ON with up to 32k tokens, so this stage takes about as long as the solo stage or longer. To run the old force-answer-only design, pass the old config and its own label: `bash scripts/vast_run.sh 100 vast_qwen3_4b_8b_logiqa100 configs/pilot_qwen3_4b_8b_v2.json`.

The code change alters the run fingerprint. A folder started with earlier code cannot be resumed with this code; use a new label (the default label now ends in `_fg`).

## 5. Download, then destroy

```bash
bash scripts/vast_pack_results.sh   # results/<label>-<time>.tar.gz + .sha256
```

From your own PC, use the SSH port and host shown in the Vast console:

```bash
scp -P <PORT> root@<HOST>:/workspace/reasoning-handoff/results/<file>.tar.gz .
```

Check the sha256 before you destroy the instance. A destroyed instance's disk is gone. A stopped instance still bills for storage.

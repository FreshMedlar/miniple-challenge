# The box checklist — everything done once per rented instance

One page, in order, for a fresh vast.ai 3090. Nothing survives recycle/destroy
on these instances (`workspace_is_volume: false`), so "once" means **once per
instance, before the long job starts**. Details and reasoning live in
`docs/VAST_3090.md`; this file is the do-list. Check items off in order — the
later steps assume the earlier ones passed.

Budget ~35–50 min wall before the GPU does useful work: ~12 min provision
(clone + pinned install), ~15 min pilot-stream rebuild, a few minutes of checks.

---

## 0. Before renting (laptop, no GPU billed)

- [ ] **Push the work.** `scripts/vast_provision.sh` now defaults to this
      fork's `main` (`FreshMedlar/miniple-challenge`), so the box runs this
      repo's latest code — including `tracking.py`, `scripts/watch_run.py`, the
      `--wandb` flags and the scaled-vehicle checkpoint/resume. Those only
      reach the box once committed and pushed, and the box logs the commit SHA
      it resolved.
- [ ] If you deliberately want the course release instead, say so explicitly:
      `REPO_URL=https://github.com/spindro/miniple-challenge.git REPO_REF=v1.1.0`
      (that ref has no monitoring code).
- [ ] Have `WANDB_API_KEY` to hand (from your W&B account). Never paste it into
      a tracked file, a log, a report or the chat.
- [ ] SSH key works without a passphrase:
      `ssh-keygen -y -P "" -f ~/.ssh/id_ed25519 >/dev/null && echo OK`
- [ ] Fresh run directory name chosen, e.g. `scaling/runs/nano-control-lr162`
      (one directory per arm; a second run in the same directory overwrites
      `summary.json`).

## 1. Rent

- [ ] 1× RTX 3090, 24 GB, exclusive offer, on-demand (not interruptible),
      duration ≥ 12 h, disk ≥ 60 GB (80 GB comfortable).
- [ ] Image `vastai/base-image:cuda-12.8.1-cudnn-devel-ubuntu24.04-py312-2026-11-20`
      (Python 3.12 is asserted by `scripts/install.sh`; the flash-attn wheel is
      cp312-only).
- [ ] Launch mode **"Jupyter-python notebook + SSH"** — SSHD-only mode failed
      silently on the first rental (`docs/VAST_3090.md` §10).
- [ ] Host driver ≥ 570.26 preferred, ≥ 525.60.13 works (cu128 wheels bundle
      their runtime).

## 2. First contact — one attempt, then follow §10

```bash
ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 \
    -p <ssh port> root@<host> 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv'
```

- [ ] Expect `NVIDIA GeForce RTX 3090, 24576 MiB, <driver>`. If it fails, do
      **not** poll: §10 has the one-restart → Jupyter+SSH → different-host order.
- [ ] Note that the external ssh port changes on every restart; re-copy it.
- [ ] The `vastai/base-image` login is `user`; the §10 probe uses `root`, which
      also works on that image. Use one consistently for the whole session.

## 3. Provision the environment

```bash
# from the laptop: 5 KB in, nothing published
scp -P <ssh port> scripts/vast_provision.sh user@<host>:/workspace/
ssh -p <ssh port> user@<host> 'bash /workspace/vast_provision.sh'
```

Defaults are this fork's `main`; override `REPO_URL`/`REPO_REF` to pin another
ref. An existing checkout is fast-forwarded (`UPDATE_REPO=1`), never
force-reset.

The script is idempotent and runs §3's CPU work only: clone (or reuse), pick
Python 3.12, `scripts/install.sh`, `check_starter.py`,
`verify_artifacts.py --checkpoints none`, the CPU unit tests, then print
torch/CUDA/GPU. It never trains and never prepares a corpus.

- [ ] Expect `PASS` from `check_starter` and `install.sh`'s
      `torch 2.8.0, flash_attn 2.8.3.post1, NVIDIA GeForce RTX 3090` line.
- [ ] Expect a `checkout: <sha> on main (...)` log line — copy that SHA into
      the run ledger, and take the dirty-tree warning seriously if it appears.
- [ ] Wrap the network-touching steps in a retry loop if the egress resets
      (pip/github/HF all hit transient TLS errors on this host class):
      `for i in 1 2 3; do <cmd> && break; sleep 20; done`

## 4. Verify the environment

```bash
cd /workspace/miniple-challenge && source .venv/bin/activate
bash scripts/debug.sh                 # torch/CUDA/BF16 + data + model config
python -m unittest discover -s tests -v
```

- [ ] `debug.sh` prints a GPU name, `BF16: True`, and `Data OK`. Note
      `debug.sh` defaults to `DATA_DIR=data/ultrafineweb_3b`; pass
      `DATA_DIR=data/ultrafineweb_pilot` until that corpus exists.
- [ ] CPU tests: all pass except, at most, the known local-`tokenizers` gap
      (it should not appear inside the `.venv`).
- [ ] Model config sanity: the parameter count matches the arm you intend to
      run (screening full-scale is 152,392,240; nano screening 7,170,376).

## 5. W&B, once per box

```bash
python -c 'import wandb; print(wandb.__version__)'   # installed via requirements.txt
export WANDB_API_KEY=<key>     # or: wandb login --relogin
export WANDB_MODE=online       # per-run --wandb online is the explicit form
```

- [ ] `import wandb` succeeds. If it does not, `pip install wandb` (with the
      retry loop) — the mirror degrades to a warning, but you lose ring 2.
- [ ] Keep the key in the environment or `~/.netrc` only. It must not reach
      `metrics.jsonl`, `train.log`, the harvest, or this repo.

## 6. The data stream your run needs — rebuild, never upload

`/data/` is gitignored, so the box has none. The student's uplink measured
~20 KB/s: an upload would cost 5–8 h.

**Pilot stream** (`scaling/train_scaled.py`, the nano/control/P0–P4 vehicles).
Pin the preparation versions first or the shuffle bytes change — recorded run:
numpy 2.2.6, tokenizers 0.23.2, pyarrow 24.0.0, fsspec 2026.4.0, datasets 5.0.1.

```bash
pip install 'numpy==2.2.6' 'tokenizers==0.23.2' 'pyarrow==24.0.0' 'fsspec==2026.4.0'
python -u prepare_data.py --out-dir data/ultrafineweb_pilot \
  --stage1-tokens 200000000 --decay-tokens 20000000 \
  --mix-start-tokens 180000000 --val-tokens 5000000 --seed 1337 \
  --validation-reference baselines/validation/val_l2.bin \
  --tokenizer-json baselines/validation/tokenizer.json
sha256sum data/ultrafineweb_pilot/*.bin
```

- [ ] `stage1_l2.bin`, `decay_l2.bin`, `decay_l3_qa.bin`, `val_l2.bin` match
      the recorded hashes in `docs/VAST_3090.md` §8 (`decay_l3_style.bin` too,
      once it finishes). ~15 min, ~600k tok/s; the two L3 parquet fetches need
      retry budget.
- [ ] Runs that consume only `stage1_l2.bin` (nano, control, P0) are gated by
      that one hash — start on it, do not wait for the L3 files.
- [ ] **Mismatch → stop and fix the environment**, or label every number a
      different-data run. Never use a mismatched stream silently.
- [ ] `data/ultrafineweb_3b` is only for an authorized full run and is
      *prepared* on the box (~2.25 h), not uploaded.

## 7. Smoke-test the monitoring before trusting it (2 min)

```bash
cd /workspace/miniple-challenge && source .venv/bin/activate
python scaling/train_scaled.py --size nano --tokens 4096 --micro-batch 2 \
  --grad-accum 2 --seq-len 64 --eval-tokens 2048 --log-tokens 1024 \
  --eval-sequences 2 --out-dir /tmp/wbcheck --wandb online
python scripts/watch_run.py /tmp/wbcheck; echo "watchdog exit=$?"
```

- [ ] A point appears in the W&B UI under project `miniple`, run `wbcheck`.
      This is the first live check of `tracking.py` (it is otherwise only
      CPU-tested against a stub).
- [ ] `watchdog exit=0` and the line shows `step=`, `tokens=`, `loss=`,
      `tok/s=`.
- [ ] **Screening cached decoding, first GPU run** (it is CPU-verified only):
      keep a copy of the checkpoint you are about to train from or use a probe,
      then compare cached generation against the fresh-window path for the same
      prefix and confirm the logits agree to ~1e-3 in BF16. This is where
      `torch.compile(fullgraph=True)` and CUDA-graph capture of the scatter
      write get their first real test.
- [ ] Delete `/tmp/wbcheck` afterwards; it is not a result.

## 8. Launch the long run, detached

All output goes to files: a local SSH call dies at ~300 s and strands any
remote chain whose stdout is a pipe.

```bash
cd /workspace/miniple-challenge && source .venv/bin/activate
nohup bash -c 'python -u scaling/train_scaled.py --size <nano|full> \
  --tokens <budget> --lr <peak> --muon-lr <muon peak> --micro-batch <mb> \
  --grad-accum <ga> --eval-tokens 2000000 --eval-sequences 32 \
  --save-weights --wandb online --wandb-project miniple \
  --wandb-run-name <arm-name> --out-dir scaling/runs/<arm-name>' \
  > scaling/runs/<arm-name>/console.log 2>&1 &
```

- [ ] `--wandb-run-name` equals the out-dir name (it is the W&B run id).
- [ ] **Checkpoint cadence.** `--checkpoint-minutes` (default 20) writes
      `<out-dir>/latest.pt` with weights, optimizer, loader positions, RNG and
      schedule. Size it against what you can afford to lose — 20 min on a 10 h
      arm is ~3%; `0` disables it. The end state is always written, and
      `--save-weights` still produces the weights-only `model.pt`.
- [ ] Record seed 1337, token budget, LR pair, mb×ga, commit SHA and start time
      in `scaling/runs/<arm-name>/` notes — this is the ledger entry.
- [ ] Exactly one run per out-dir. Two processes in one directory corrupt the
      record.

## 9. Gates before leaving it unattended

- [ ] `tail -3 scaling/runs/<arm-name>/metrics.jsonl` shows `train` records
      advancing and a `validation` record with a finite CE.
- [ ] `wandb` run is live and shows ≥ 2 logged steps.
- [ ] `python scripts/watch_run.py scaling/runs/<arm-name>` exits 0.
- [ ] `nvidia-smi` shows only your PID, no other compute processes; note peak
      VRAM from the log.
- [ ] The process is detached and survives a dropped SSH session:
      `ssh ... 'pgrep -f "[t]rain_scaled" && tail -1 .../console.log'`.
- [ ] `df -h /workspace` has room for the final `model.pt` and the W&B store.
- [ ] From the laptop, ring 3 runs against a synced copy:
      `rsync -az -e "ssh -p <port>" user@<host>:/workspace/miniple-challenge/scaling/runs/<arm>/ ./sync/<arm>/`
      then `python3 scripts/watch_run.py sync/<arm> --interval 300`.
      A stale record there is the alert; do not trust `pgrep -f` (it
      self-matches the ssh command line).

## 10. If the box dies: resume

```bash
cd /workspace/miniple-challenge && source .venv/bin/activate
nohup bash -c 'python -u scaling/train_scaled.py <exactly the same args> \
  --resume scaling/runs/<arm>/latest.pt' >> scaling/runs/<arm>/console.log 2>&1 &
```

- [ ] Re-run the **provisioning** first (step 3) so the checkout, the venv and
      the pilot stream are back; then resume.
- [ ] Same `--out-dir` and the same geometry/budget/LRs/seed/compile mode.
      A change is refused by name (`Resume mismatch for --lr: …`) rather than
      replayed wrongly — that refusal is the feature, do not work around it.
- [ ] Confirm the `resume` record in `metrics.jsonl` and `start_step` in
      `summary.json`; the wall clock and tok/s in that summary cover the
      resumed segment only, so quote whole-run throughput from token counts and
      timestamps, labelled as a resumed run.

## 11. End of session

- [ ] `SSH_PORT=<port> bash scripts/harvest_run.sh user@<host>:/workspace/miniple-challenge/scaling/runs/<arm>`
      → `artifacts/<arm>/` with the host environment record and SHA256 manifest.
- [ ] Commit only the small records (`metrics.jsonl`, `summary.json`,
      `manifest.json`, `losses.png/svg`, `_host/*`); weights and `wandb/` stay
      out (`.gitignore` already covers `*.pt` and `wandb/`).
- [ ] Harvest **before** destroy: nothing survives recycle/destroy.
- [ ] Append the session to `docs/EXPERIMENT_LOG.md`, update `STATUS.md`.

---

## Do not, on a rented host

- Run the full 3B recipe — no allocation is granted (`STATUS.md`, P5).
- Change GPU clocks, power limits or fan policy on someone else's instance.
- Kill or disturb another user's compute; `scripts/train.sh` waits behind it
  rather than competing.
- Put the API key, the SSH endpoint or the instance ID into tracked files,
  logs, reports or chat.
- Upload the corpus or the prepared streams instead of rebuilding them.
- Leave the box running with no job and no record of the budget spent.

# Session handoff — rented RTX 3090 (P0–P4)

**Transient working note, not part of the scientific record.** The scientific
state lives in `STATUS.md` (current situation) and `docs/EXPERIMENT_LOG.md`
(dated history); this file exists so a different agent can take over the live
rental without re-deriving anything. Delete it once the instance is destroyed.

Handoff written: 2026-12-02 ~14:35 UTC.

---

## 1. The live instance

| Item | Value |
|---|---|
| vast.ai instance id | `63706103` |
| Public IP | `198.44.98.101` (dynamic) |
| SSH | `ssh -p 10673 root@198.44.98.101` — **external 10673 → 22/tcp** |
| Auth | key only, from this machine: `~/.ssh/id_ed25519`, passphrase-free (required for `BatchMode`) |
| Launch mode | **Jupyter + SSH** (not SSH-only — that mode failed on the previous instance) |
| Image | `vastai/base-image:cuda-12.8.1-cudnn-devel-ubuntu24.04-py312-2026-11-20` |
| Disk | 60 GB overlay |
| GPU | **RTX 3090**, 24576 MiB, driver **595.91.07**, no other compute PIDs |
| Host | 80 vCPU, 377 GiB RAM, RTT from the student's machine ~260 ms |
| Python | `python3` 3.12.3, `/venv/main/bin/python` 3.12.16 |

The exact endpoint is also in `artifacts/session_endpoint.txt`, which is
gitignored on purpose: this repository is public and the string identifies a
billed host.

Always connect with:

```bash
ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 \
    -p 10673 root@198.44.98.101 '<command>'
```

Drop the `-L 8080:localhost:8080` forward the student's line carries — it fails
locally ("Address already in use") and nothing here needs it.

## 2. In flight when this was written

**Provisioning** — `nohup bash /workspace/vast_provision.sh > /workspace/provision.log`,
started with `REPO_URL=https://github.com/FreshMedlar/miniple-challenge.git
REPO_REF=main`, so the box clones the student's fork (not upstream `v1.1.0`) and
gets `screening_fused.py`, the probe harness and the harvest script. At 14:34Z
it was inside `scripts/install.sh`, downloading `torch-2.8.0+cu128` (889 MB) and
`nvidia-cudnn-cu12` (707 MB). Transient `SSLEOFError` retries against
`download.pytorch.org` resolved on their own; do not "fix" them.

**Data transfer** — `data/ultrafineweb_pilot` (439 MB) is being pushed with one
rsync stream **per file** (5 streams). A single-stream rsync managed only
~20 KB/s on this link (ETA 5–8 h), so it was abandoned. Watch it with:

```bash
ssh -p 10673 root@198.44.98.101 'du -sh /workspace/miniple-challenge/data/ultrafineweb_pilot'
```

Check whether either is still running:

```bash
ssh -p 10673 root@198.44.98.101 \
  'tail -3 /workspace/provision.log; pgrep -af "install.sh|pip install|rsync" | head; \
   ls /workspace/miniple-challenge/.venv/bin/python; du -sh /workspace/miniple-challenge/data'
```

## 3. What to do next, in order

`docs/VAST_3090.md` §8 is the authoritative runbook. Condensed:

1. Wait for `install.sh` to finish, then confirm it passed:
   `tail -20 /workspace/provision.log` — the script ends with a version report
   (torch / CUDA / flash-attn / GPU / bf16). A failure prints `FAILED: …`.
2. `cd /workspace/miniple-challenge && source .venv/bin/activate && bash scripts/debug.sh`
   — expect torch, CUDA True, GPU name, BF16 True, data OK.
3. **P0** — three compile arms at the full preset via `scaling/train_scaled.py`
   (`off`, `reduce-overhead`, `max-autotune`) plus the `train.py`
   `max-autotune-no-cudagraphs` arm; ~4M tokens each.
4. **P1** — `--size full --screening` at descending `--micro-batch` until it
   fits; keep every OOM log.
5. **P2/P3** — `python scripts/probe_screening_core.py --backend triton
   --device cuda --full --json scaling/runs/timing/full-screening-p2p3/probe.json`
   (exit codes: 0 pass, 1 environment, 3 flips to investigate, 4 gate missed).
6. **P4** — same-session eager vs fused pair, ≥1.25× steady tok/s gate.
7. Before destroying anything: `SSH_PORT=10673 bash scripts/harvest_run.sh
   root@198.44.98.101:/workspace/miniple-challenge/runs/<name>` (from the
   student's checkout).

Then update `STATUS.md`, append to `docs/EXPERIMENT_LOG.md`, and tell the
student the measured numbers.

## 4. Hard-won environment facts

- **`workspace_is_volume: False`** (`vast-capabilities`): nothing on this box
  survives *recycle* or *destroy*. Only **stop/start** keeps it. Harvest before
  destroying, always.
- **sshd is slow to appear** relative to the container's other services. The
  first instance (`63703410`, SSH-only mode) never got an sshd at all —
  portal/Tensorboard/Syncthing answered, `→22` refused forever. This instance
  (Jupyter+SSH) looked dead too and produced a live sshd a few minutes later.
  **Never conclude "dead" from one probe**: wait for a banner
  (`SSH-2.0-OpenSSH_9.6p1…`) or retry once before acting.
- **Probe the external ports on the instance card**, not container-side numbers
  (`1111`, `8080`). Probing the wrong ones is what produced a misleading
  "everything refused" earlier.
- The host ships an agent guide at `/etc/vast_agents/base.md` (also
  `/etc/vast-agents-guide.md`) — worth reading: supervisor owns services, never
  stop `caddy` / `instance_portal` / `tunnel_manager`, Jupyter is
  platform-managed in this launch mode (not under `supervisorctl`), and
  external ports are fixed at creation. `vast-capabilities` prints a live JSON
  manifest.
- `HF_HOME` = `${WORKSPACE}/.hf_home`.

## 5. Rules that still bind

- **P0–P4 only.** No 3B-token run: it is gated on P2–P4 passing and on the
  professor's allocation (`STATUS.md`, P5).
- Same-session matched pairs only; cross-host and cross-session throughput
  numbers are context, not evidence.
- Don't change another user's GPU settings, clocks or power limits.
- `train.py` now writes `init.pt` before the first update (diff: commit
  `3c3a26c`) — a disclosed software difference from the control revision
  `ab78ea3`, no change to the training math.
- The student pays while the instance runs. Stop it when idle; do not destroy
  it without harvesting.

## 6. Still unverified on hardware

- `scripts/vast_provision.sh` on a real host (in progress as of this handoff).
- The remote environment capture in `scripts/harvest_run.sh`.
- The `init.pt` write inside `train.py`'s `main()` (verified at function level
  on CPU only).
- The Triton branch of `scripts/probe_screening_core.py` and the real
  threshold-flip count.

## 7. Data: what travels which way, and the fallback

Two directions, and only one is slow:

**Downloaded on the instance, over the host's own internet** (measured 7.7–9.6
MB/s, no problem): the 7.7 GiB Docker image at creation, the 89 MB git clone,
and pip — `torch 2.8.0+cu128` 889 MB, `nvidia-cudnn-cu12` 707 MB, plus cublas /
nccl / nvrtc / triton and the flash-attn wheel, ~3–4 GB total. Nothing to do
about it and nothing to optimise.

**Pushed from the student's machine over SSH, on the student's uplink** (the
bottleneck): the 5 KB provisioning script, and `data/ultrafineweb_pilot` at
439 MB. That directory is gitignored and no server hosts it, so the only route
is the student's upload. **Measured on 2026-12-02: ~20 KB/s single stream
(ETA 5–8 h), five parallel streams killed by `Broken pipe`, and a 20 MiB `scp`
probe ended in `Connection reset by peer`.** Treat the upload as unavailable
for this session.

**Decision for P0/P1/P4 (2026-12-02): use the frozen validation stream that the
git clone already delivered.** `baselines/validation/val_l2.bin` is 5,000,001
real UltrafineWeb L2 tokens (10 MB) and
`scaling/train_scaled.py --train-file` accepts it directly. The token loader
wraps with a random re-entry when it runs past the end, so it feeds unlimited
steps.

This is a **throughput/VRAM probe only**, and must be labelled as such
everywhere: training on the frozen validation bytes makes any loss from those
runs meaningless, and none of their losses or CEs may be reported as a result.
P2/P3 need no data at all (random probes plus one real batch). What is lost is
comparability with the 2026-11-28/12-01 pilot numbers, which used the pilot
stream; within-session eager-vs-fused pairs — the actual P4 gate — stay valid.

Rejected alternatives, for the record: retrying the upload (measured
non-viable), and rebuilding the pilot stream on the box from Hugging Face with
`prepare_data.py` (fast download, but 2.25 h of CPU in the reference record and
different shuffle bytes, so it buys no comparability either). If the student
later gets the pilot bytes up from a faster network, the command is
`rsync -az -e "ssh -p <port>" data/ultrafineweb_pilot root@<host>:/workspace/miniple-challenge/data/`.

---

## 7b. Correction — the right way to get the pilot stream on the box

**The upload attempt above was a mistake in route, not just in outcome.** The
stream should never cross the student's uplink: it is a deterministic function
of pinned data revisions plus seeds, so it is *rebuilt* on the instance using
the instance's own (fast) download, and then verified byte-for-byte against the
student's local copy. Treat this as the preferred method and the upload as the
last resort.

The exact recipe is recorded in the local `data/ultrafineweb_pilot/metadata.json`
(read it, do not guess): `stage1_tokens=200000000`, `decay_tokens=20000000`,
`mix_start_tokens=180000000`, `val_tokens=5000000`, `seed=1337`, with the
default pinned `l2_revision=02c85641e3d19a854be2e09139c25adaa9518063` and
`l3_revision=bc3b1ba986fcaef6871b9790a413b16267c2de0f`, `shuffle-buffer 20000`,
`encode-batch-size 128`, `datasets==5.0.1` from the venv.

```bash
cd /workspace/miniple-challenge && source .venv/bin/activate
python -u prepare_data.py --out-dir data/ultrafineweb_pilot \
  --stage1-tokens 200000000 --decay-tokens 20000000 \
  --mix-start-tokens 180000000 --val-tokens 5000000 --seed 1337 \
  --validation-reference baselines/validation/val_l2.bin \
  --tokenizer-json baselines/validation/tokenizer.json
```

**Then prove it, do not assume it.** The expected SHA256 of the student's local
files (2026-12-02) is:

```
b2492f8ff6416904f27edbe814b07ec6e974b7e0e47dbe611981855dd182b42d  decay_l2.bin
abb59095534e3bc3426416773c578598f7f4aaece08abb854992c2d258b63066  decay_l3_qa.bin
af3108ab2cdbf4c4115671696f3c901b77f1163c0f05dc069592b43ccf277e26  decay_l3_style.bin
e81ba80c407343565c75a2b648c24a5936cb4b1c31d78d9031a4e36665e7bee4  stage1_l2.bin
cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8  val_l2.bin
```

`sha256sum` the rebuilt files on the instance and compare. **Equal hashes** →
the earlier pilot numbers stay comparable and P0–P4 can run on the pilot stream
with no disclosure needed. **Different hashes** → do not silently use them: the
`datasets` version or a source revision changed, so either fix the environment
until they match, or run the probes on the rebuilt stream and label every
number as a different-data run.

Cost to budget: preparation is CPU/network. The reference record spent
8114 s successful preparation (plus 6299 s on two failures) on a course
machine; this instance has 80 vCPU, so measure the rate early rather than
assuming. It belongs *outside* the GPU timer, and `/workspace` is not a volume,
so nothing survives a destroy.

Provisioning state left for the next agent: `nohup bash
/workspace/vast_provision.sh > /workspace/provision.log` was still inside
`scripts/install.sh` (pip installing torch and friends) when this note was
written. Nothing else was started on the instance; no probe has run and no
harvest exists yet.

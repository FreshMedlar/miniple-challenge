# Working setup — desktop + laptop via fork

This repo is the student working copy of the MiniPLE challenge course release.
It is kept in sync between two machines through the fork on GitHub.

## Remotes

- `origin` → `git@github.com:FreshMedlar/miniple-challenge.git` — my fork; `main` tracks `origin/main`
- `upstream` → `git@github.com:spindro/miniple-challenge.git` — course repo, read-only, for pulling course updates
- Course release tag in use: `v1.1.0`
- SSH authentication: GitHub account `FreshMedlar` (freshmedlar), git identity `FreshMedlar <emaxtiger3000@gmail.com>`

## Day-to-day workflow (both machines)

```bash
# before starting work
git pull --rebase

# after committing
git push

# pull course updates
git fetch upstream && git merge upstream/main
```

## Machine-specific setup

A new clone (e.g. on the laptop) needs:

```bash
git clone git@github.com:FreshMedlar/miniple-challenge.git
cd miniple-challenge
git remote add upstream git@github.com:spindro/miniple-challenge.git
```

The SSH key on each machine must be added to the FreshMedlar account
(`ssh -T git@github.com` to test). Never put tokens or private keys in
code, logs, or reports.

## Environment (both machines)

- Python: use the shared virtualenv at `~/Projects/.venv` on **both the
  desktop and the laptop** — `source ~/Projects/.venv/bin/activate`, or call
  `~/Projects/.venv/bin/python` directly for one-off scripts and checkers.
- GPU (desktop only): the GPU is only usable when the environment flags from
  `~/.bashrc` are set (`HSA_OVERRIDE_GFX_VERSION=10.3.0`,
  `ROCM_PATH=/opt/rocm`). Work from a login shell so `.bashrc` is sourced;
  the flags sit above the interactive guard, so `bash -lc '...'` inherits
  them too. Verify with `rocm-smi` and `torch.cuda.is_available()` before
  any GPU run.
- Laptop: no GPU work — run CPU checks, writing, and preparation there;
  training runs happen on the desktop.

## What does NOT sync through Git

`data/`, `runs/`, `checkpoints/`, and `*.pt` files are gitignored.
Prepare data with `prepare_data.py` on each machine that trains
(see `docs/SETUP.md`). Large checkpoints go to the course artifact
storage, not Git.

## Rules that govern this working copy

- Follow `AGENTS.md`, `README.md`, `docs/PROTOCOL.md`, and the chosen
  section of `docs/TRACKS.md` before editing.
- `baselines/` (frozen validation/tokenizer reference) is immutable.
- Never invent scores, timings, or completed runs; keep the experiment
  ledger in `templates/` form (proposal, report, result.json).
- Keep commits small and tied to one experiment change.

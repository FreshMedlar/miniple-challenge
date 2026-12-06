#!/usr/bin/env bash
# First-boot provisioning for the rented RTX 3090 (docs/VAST_3090.md).
#
# Two ways to run it:
#   1. As a vast PROVISIONING_SCRIPT (needs a publicly fetchable copy of this
#      file, e.g. a public fork or a gist): the template sets
#      `-e PROVISIONING_SCRIPT=<raw url>`.
#   2. Manually, after cloning the repo inside the instance:
#        git clone <your fork> /workspace/miniple-challenge
#        bash /workspace/miniple-challenge/scripts/vast_provision.sh
#
# It clones/updates the repo, builds the pinned environment with the repo's own
# scripts/install.sh, and runs the CPU verification the protocol asks for
# before GPU time is spent. It never starts training and never prepares the
# corpus unless PREPARE_DATA=1 (that is hours of CPU/network; keep it outside
# a GPU timer).
#
# Env overrides:
#   REPO_URL        git remote to clone            (default: this project's fork)
#   REPO_REF        branch/tag to check out       (default: main - the branch
#                   that carries the working code, not the v1.1.0 release; the
#                   release predates tracking.py, watch_run.py, the --wandb
#                   flags and the scaled-vehicle checkpoint/resume)
#   REPO_DIR        checkout location             (default: /workspace/miniple-challenge)
#   UPDATE_REPO     1 to fast-forward an existing checkout to REPO_REF (default
#                   1; never force-resets, so a local change is reported, not lost)
#   PYTHON_BIN      interpreter with Python 3.12  (autodetected otherwise)
#   PREPARE_DATA    1 to also build data/ultrafineweb_3b (default 0)
#   RUN_TESTS       0 to skip the CPU unit tests  (default 1)
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/FreshMedlar/miniple-challenge.git}"
REPO_REF="${REPO_REF:-main}"
REPO_DIR="${REPO_DIR:-/workspace/miniple-challenge}"
UPDATE_REPO="${UPDATE_REPO:-1}"
PREPARE_DATA="${PREPARE_DATA:-0}"
RUN_TESTS="${RUN_TESTS:-1}"

log() { printf '%s %s\n' "$(date -Is)" "$*" >&2; }
die() { log "FAILED: $*"; exit 1; }

[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] \
  || die "this repo requires Linux x86_64 (scripts/install.sh asserts it)"

# --- repo -------------------------------------------------------------------
# The box must run the branch that has the code the session is about, and the
# exact commit must reach the record (docs/PROTOCOL.md asks for the source
# revision), so the checkout is resolved and reported explicitly.
if [[ -d "$REPO_DIR/.git" ]]; then
  if [[ "$UPDATE_REPO" == 1 ]]; then
    log "updating existing checkout at $REPO_DIR to $REPO_REF"
    git -C "$REPO_DIR" fetch --all --tags --prune \
      || log "fetch failed (transient egress?); using the checkout as-is"
    # Branches fast-forward; tags are immutable and only need the checkout.
    if git -C "$REPO_DIR" rev-parse --verify --quiet "$REPO_REF" >/dev/null \
        || git -C "$REPO_DIR" rev-parse --verify --quiet "origin/$REPO_REF" >/dev/null; then
      git -C "$REPO_DIR" checkout --quiet "$REPO_REF" \
        || log "checkout of $REPO_REF failed (local changes?); leaving the checkout as-is"
      if git -C "$REPO_DIR" rev-parse --verify --quiet "refs/remotes/origin/$REPO_REF" >/dev/null; then
        git -C "$REPO_DIR" merge --ff-only "origin/$REPO_REF" \
          || log "cannot fast-forward to origin/$REPO_REF (local commits or edits); leaving it as-is"
      fi
    else
      log "$REPO_REF is not available in $REPO_DIR; leaving the checkout as-is"
    fi
  else
    log "repo already present at $REPO_DIR (UPDATE_REPO=0); leaving it untouched"
  fi
else
  mkdir -p "$(dirname "$REPO_DIR")"
  log "cloning $REPO_URL ($REPO_REF) into $REPO_DIR"
  git clone --branch "$REPO_REF" "$REPO_URL" "$REPO_DIR" \
    || die "clone failed - is the repository reachable from this instance?"
fi
cd "$REPO_DIR"
log "checkout: $(git rev-parse HEAD) on $(git rev-parse --abbrev-ref HEAD) ($(git describe --tags --always --dirty 2>/dev/null || echo untagged))"
if [[ -n "$(git status --porcelain)" ]]; then
  log "WARNING: the checkout is dirty; the run is not reproducible from $REPO_REF alone"
fi

# --- interpreter ------------------------------------------------------------
# The FlashAttention wheel is cp312-only, so Python 3.12 is mandatory and is
# asserted by install.sh itself.
python_is_312() { "$1" -c 'import sys; raise SystemExit(0 if sys.version_info[:2]==(3,12) else 1)' >/dev/null 2>&1; }

candidates=()
[[ -n "${PYTHON_BIN:-}" ]] && candidates+=("$PYTHON_BIN")
candidates+=(/venv/main/bin/python python3.12 python3)
chosen=""
for cand in "${candidates[@]}"; do
  if command -v "$cand" >/dev/null 2>&1 && python_is_312 "$cand"; then
    chosen="$(command -v "$cand")"; break
  fi
done
if [[ -z "$chosen" ]]; then
  log "no Python 3.12 found; installing it via apt (needs root)"
  apt-get update -qq && apt-get install -y -qq python3.12 python3.12-venv >/dev/null \
    || die "could not install python3.12"
  chosen="$(command -v python3.12)" || die "python3.12 still unavailable"
fi
log "using interpreter: $chosen ($("$chosen" -V 2>&1))"

# --- environment ------------------------------------------------------------
if [[ -x .venv/bin/python ]]; then
  log ".venv already exists; skipping install.sh (delete it to rebuild)"
else
  log "building the pinned environment with scripts/install.sh (several GB)"
  PYTHON_BIN="$chosen" bash scripts/install.sh \
    || die "install.sh failed - see the flash-attn/Python 3.12 note in docs/VAST_3090.md"
fi

# Everything after install.sh runs inside the project venv: that is where
# torch, flash_attn and liger live, and the unit tests import them.
[[ -x .venv/bin/python ]] || die "install.sh did not create .venv/bin/python"
py=.venv/bin/python

# --- pre-GPU verification (CPU only) ---------------------------------------
log "verifying bundled references and source"
"$py" scripts/check_starter.py || die "check_starter.py failed"
"$py" scripts/verify_artifacts.py --checkpoints none || die "frozen reference check failed"

if [[ "$RUN_TESTS" == 1 ]]; then
  log "running the CPU unit tests"
  "$py" -m unittest discover -s tests 2>&1 | tail -5 || die "CPU tests failed"
fi

# --- optional corpus (hours; off by default) -------------------------------
if [[ "$PREPARE_DATA" == 1 ]]; then
  log "preparing the training corpus (CPU/network; this is not part of a GPU timer)"
  "$py" -u prepare_data.py --out-dir data/ultrafineweb_3b \
    || die "prepare_data.py failed"
  "$py" train.py --data-dir data/ultrafineweb_3b --validate-data-only \
    || die "prepared-data validation failed"
  ( cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256 ) \
    || die "training-byte parity check failed"
fi

# --- hand the workspace to the SSH user ------------------------------------
if id user >/dev/null 2>&1; then
  log "chowning $REPO_DIR to user (UID 1001) so the SSH session can edit it"
  chown -R user:user "$REPO_DIR" 2>/dev/null || log "chown skipped (not root?)"
fi

# --- report ---------------------------------------------------------------
log "provisioning complete"
# Report from the project venv (that is where torch/flash_attn live).
.venv/bin/python - <<'PY' 2>&1 | sed 's/^/    /' >&2 \
  || log "version report failed (non-fatal)"

import torch, flash_attn
print("torch", torch.__version__, "| cuda", torch.version.cuda,
      "| flash_attn", flash_attn.__version__)
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"gpu {name} | {total:.1f} GiB | bf16 {torch.cuda.is_bf16_supported()}")
    if "3090" not in name:
        print("WARNING: not an RTX 3090 - supplied timings do not transfer")
else:
    print("WARNING: no CUDA device visible - check the driver/rental")
PY
log "next: cd $REPO_DIR && source .venv/bin/activate && bash scripts/debug.sh"

log "then follow the P0-P4 phases in docs/VAST_3090.md"

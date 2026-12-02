#!/usr/bin/env bash
# Pull a run off the rented card and write a provenance manifest next to it.
#
#   bash scripts/harvest_run.sh SRC [DEST]
#
#   SRC   a local path, or rsync syntax "user@host:/workspace/miniple-challenge/runs/my_run"
#   DEST  default: artifacts/<basename of SRC>
#
# Environment
#   SSH_PORT=23456      ssh port for the remote steps (rsync and ssh both use it)
#   SSH_KEY=~/.ssh/id   identity file
#   RUN_ENV=0           skip the remote host/environment record
#   VERIFY_PT=1         additionally load every *.pt with the local torch and
#                       report its payload keys and parameter count (slow)
#
# What it collects: everything in the run directory (init.pt, latest.pt, branch
# and final checkpoints, metrics.jsonl, status, train.log, losses.png/svg), the
# remote environment record, and a manifest.json with a SHA256, byte count and
# mtime for every harvested file.
#
# Weights are large and gitignored: keep DEST out of git. The small records
# (metrics.jsonl, manifest.json, losses.png/svg, the _host/ files) are what a
# report or a reviewer actually needs.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

[[ $# -ge 1 ]] || { sed -n '2,26p' "${BASH_SOURCE[0]}"; exit 2; }
src="$1"
dest="${2:-$ROOT/artifacts/$(basename "${src%/}")}"
ssh_opts=()
[[ -n "${SSH_PORT:-}" ]] && ssh_opts+=(-p "$SSH_PORT")
[[ -n "${SSH_KEY:-}" ]] && ssh_opts+=(-i "$SSH_KEY")
remote=0
[[ "$src" == *:* ]] && remote=1

mkdir -p "$dest"
echo "==> harvesting $src"
echo "    into $dest"

# 1. the run itself (job.lock is a live flock target, not an artifact)
rsync -a --info=progress2 --exclude 'job.lock' \
  -e "ssh ${ssh_opts[*]:-}" "$src"/ "$dest"/ 2>&1 | tail -1

# 2. the environment the numbers were produced in (docs/PROTOCOL.md asks for it)
if (( remote )) && [[ "${RUN_ENV:-1}" != 0 ]]; then
  hostdir="$dest/_host"
  mkdir -p "$hostdir"
  rsh() { ssh "${ssh_opts[@]}" "$host_user" "$1" 2>&1 || echo "(command failed: $1)"; }
  host_user="${src%%:*}"
  rsh 'nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total,memory.used,utilization.gpu,clocks.sm,power.draw,temperature.gpu --format=csv' > "$hostdir/nvidia-smi.csv"
  rsh 'nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv' > "$hostdir/compute-apps.csv"
  rsh 'uname -a; echo; nproc; echo; df -h /workspace 2>/dev/null || df -h /' > "$hostdir/system.txt"
  rsh 'cd /workspace/miniple-challenge 2>/dev/null && { git rev-parse HEAD; git status --short; git log -1 --format="%H %ad %s" --date=iso; } || echo "(repo not found)"' > "$hostdir/git.txt"
  rsh 'cd /workspace/miniple-challenge 2>/dev/null && .venv/bin/python -c "import torch,flash_attn,sys;print(sys.version);print(torch.__version__, torch.version.cuda);print(flash_attn.__version__)" || echo "(venv not found)"' > "$hostdir/versions.txt"
  rsh 'cd /workspace/miniple-challenge 2>/dev/null && .venv/bin/pip freeze' > "$hostdir/pip-freeze.txt"
  rsh 'date -Is' > "$hostdir/harvested-at-remote.txt"
  echo "==> host record in $hostdir"
fi

# 3. provenance manifest over everything we now hold
python3 - "$dest" "$src" "$ROOT" <<'PY'
import hashlib, json, os, subprocess, sys, time
from pathlib import Path

dest, src, root = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


files = []
for path in sorted(dest.rglob("*")):
    if not path.is_file() or path.name == "manifest.json":
        continue
    files.append({"path": str(path.relative_to(dest)), "bytes": path.stat().st_size,
                  "sha256": sha256(path),
                  "mtime_unix": int(path.stat().st_mtime)})


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(root), *args], check=True,
                              capture_output=True, text=True).stdout.strip()
    except Exception:
        return ""


runs = []
metrics = dest / "metrics.jsonl"
if metrics.is_file():
    for line in metrics.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            runs.append(json.loads(line))
        except json.JSONDecodeError:
            pass

summary = {}
if runs:
    summary["events"] = sorted({r.get("event", "?") for r in runs})
    train = [r for r in runs if r.get("event") == "train" and "loss" in r]
    val = [r for r in runs if r.get("event") == "validation" and "loss" in r]
    if train:
        summary["first_train"] = {k: train[0].get(k) for k in ("step", "tokens", "loss")}
        summary["last_train"] = {k: train[-1].get(k) for k in ("step", "tokens", "loss")}
    if val:
        summary["first_validation"] = {k: val[0].get(k) for k in ("step", "tokens", "loss")}
        summary["final_validation"] = {k: val[-1].get(k) for k in ("step", "tokens", "loss")}
    start = next((r for r in runs if r.get("event") == "start"), None)
    if start:
        summary["total_steps"] = start.get("total_steps")
        summary["resumed_from"] = start.get("resume")

manifest = {
    "harvested_unix": int(time.time()),
    "source": src,
    "dest": str(dest),
    "local_git_rev": git("rev-parse", "HEAD"),
    "local_git_dirty": bool(git("status", "--porcelain")),
    "file_count": len(files),
    "total_bytes": sum(f["bytes"] for f in files),
    "run_summary": summary,
    "files": files,
}
(dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

biggest = sorted(files, key=lambda f: -f["bytes"])[:6]
print(f"==> manifest.json: {len(files)} files, {manifest['total_bytes']/2**30:.2f} GiB")
for f in biggest:
    print(f"    {f['bytes']/2**20:9.1f} MiB  {f['path']}")
if summary.get("final_validation"):
    lv = summary["final_validation"]
    print(f"==> final validation: loss {lv['loss']} at {lv['tokens']:,} tokens (step {lv['step']})")
if summary.get("total_steps"):
    print(f"==> scheduled steps: {summary['total_steps']:,}"
          f"{', resumed from ' + str(summary['resumed_from']) if summary.get('resumed_from') else ''}")
weights = [f for f in files if f["path"].endswith(".pt")]
if weights:
    print(f"==> {len(weights)} checkpoint file(s) present: weights are gitignored, keep this "
          f"directory out of git")
PY

# 4. optional: prove the checkpoints load and carry what we think they carry
if [[ "${VERIFY_PT:-0}" == 1 ]]; then
  python3 - "$dest" <<'PY'
import sys
from pathlib import Path
import torch

dest = Path(sys.argv[1])
for path in sorted(dest.glob("*.pt")):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        print(f"{path.name}: not a training checkpoint (type {type(ckpt).__name__})")
        continue
    params = sum(v.numel() for v in ckpt.get("model", {}).values() if hasattr(v, "numel"))
    keys = ",".join(sorted(ckpt)[:12])
    print(f"{path.name}: step={ckpt.get('step')} params={params:,} keys=[{keys}]")
PY
fi

echo "==> done: $dest"

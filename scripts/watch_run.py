#!/usr/bin/env python3
"""Third-ring monitor: judge whether a run is *advancing*, not whether it exists.

``metrics.jsonl``, ``status`` and ``train.log`` are ring 1 (durable on-box
record) and W&B is ring 2 (off-box mirror; see tracking.py). Neither one tells
you promptly that a run is alive but stuck — a stalled data stream, a full
disk, a wedged kernel. This script reads the same files and answers that
question, so it works against a run directory on the box or against an rsynced
copy of one.

    python3 scripts/watch_run.py runs/my_run --interval 300

Exit codes follow ``scripts/probe_screening_core.py``: 0 healthy or complete,
1 no record yet, 2 alert, 3 usage error. Alerts are: the trainer reported a
failure in ``status``, the newest record is older than ``--max-silence``, the
step did not advance between two polls, or the free disk is below
``--min-free-gib``.

This never touches the run: it only reads.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

EXIT_OK = 0
EXIT_NO_DATA = 1
EXIT_ALERT = 2


def last_record(run_dir: Path) -> dict | None:
    """Return the newest complete JSON line of metrics.jsonl, or None."""
    path = run_dir / "metrics.jsonl"
    try:
        text = path.read_text()
    except FileNotFoundError:
        return None
    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            # A torn final line means the writer is mid-append; skip it.
            continue
    return None


def loss_state(run_dir: Path) -> dict | None:
    """Return the newest train record, which carries the loss and throughput."""
    path = run_dir / "metrics.jsonl"
    try:
        text = path.read_text()
    except FileNotFoundError:
        return None
    for line in reversed(text.splitlines()):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("event") == "train":
            return record
    return None


def read_status(run_dir: Path) -> str:
    try:
        return (run_dir / "status").read_text().strip()
    except FileNotFoundError:
        return ""


def check(run_dir: Path, *, max_silence: float, min_free_gib: float,
          previous_step: int | None) -> tuple[int, str, int | None]:
    """One poll. Returns (exit code, one-line report, observed step)."""
    if not run_dir.is_dir():
        return EXIT_ALERT, f"alert: run directory does not exist: {run_dir}", None
    status = read_status(run_dir)
    record = last_record(run_dir)
    if record is None:
        if status.startswith("failed"):
            return EXIT_ALERT, f"alert: {status} and no metrics record", None
        return EXIT_NO_DATA, f"waiting: no metrics record yet (status={status or 'absent'})", None

    step = record.get("step")
    step = int(step) if isinstance(step, (int, float)) else None
    silence = time.time() - float(record.get("time_unix", 0.0))
    train = loss_state(run_dir) or {}
    loss = train.get("loss")
    tok_s = train.get("tokens_per_second")
    tokens = record.get("tokens")

    parts = [f"event={record.get('event')}"]
    if step is not None:
        parts.append(f"step={step}")
    if isinstance(tokens, (int, float)):
        parts.append(f"tokens={tokens/1e6:.2f}M")
    if isinstance(loss, (int, float)):
        parts.append(f"loss={loss:.4f}")
    if isinstance(tok_s, (int, float)):
        parts.append(f"{tok_s:,.0f} tok/s")
    parts += [f"last record {silence:,.0f}s ago", f"status={status or 'absent'}"]
    report = " | ".join(parts)

    if status.startswith("failed"):
        return EXIT_ALERT, f"alert: {report}", step
    if record.get("event") == "complete":
        return EXIT_OK, f"complete: {report}", step
    # A NaN or inf loss cannot reach the JSONL record (train.py writes with
    # allow_nan=False, so the write raises first), which is why the silence
    # check below, not a value check, is the NaN detector.
    if silence > max_silence:
        return EXIT_ALERT, f"alert: no record for {silence:,.0f}s (limit {max_silence:,.0f}s) | {report}", step
    if previous_step is not None and step is not None and step <= previous_step:
        return EXIT_ALERT, f"alert: step stuck at {step} across two polls | {report}", step
    free_gib = shutil.disk_usage(run_dir).free / 2**30
    if free_gib < min_free_gib:
        return EXIT_ALERT, f"alert: only {free_gib:.1f} GiB free (limit {min_free_gib} GiB) | {report}", step
    return EXIT_OK, report, step


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="Run directory (metrics.jsonl, status)")
    p.add_argument("--max-silence", type=float, default=900.0,
                   help="Alert when the newest record is older than this (s, default 900)")
    p.add_argument("--min-free-gib", type=float, default=5.0,
                   help="Alert below this much free disk (default 5)")
    p.add_argument("--interval", type=float, default=0.0,
                   help="Poll every N seconds; 0 does one poll and exits (default 0)")
    args = p.parse_args()
    if args.max_silence <= 0 or args.min_free_gib < 0 or args.interval < 0:
        p.error("--max-silence must be positive and --interval/--min-free-gib non-negative")

    previous_step = None
    while True:
        code, report, step = check(args.run_dir, max_silence=args.max_silence,
                                   min_free_gib=args.min_free_gib,
                                   previous_step=previous_step)
        print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {report}", flush=True)
        # A stuck step only counts as stuck if it stayed put across a wait, so
        # the baseline advances to the observed step before sleeping.
        previous_step = step
        if args.interval <= 0 or code != EXIT_OK:
            return code
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())

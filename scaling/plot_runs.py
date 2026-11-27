"""Plot training curves for every run in scaling/runs.

Reads each run's metrics.jsonl (train + validation events) and writes one
combined PNG per comparison group plus a throughput panel. Run from the repo
root (or anywhere) with no arguments:

    python scaling/plot_runs.py [--runs-dir scaling/runs] [--out-dir scaling/plots]

Every run with a completed metrics.jsonl is included; the run name colors and
titles come from the file system, so new runs appear automatically.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple",
          "tab:brown", "tab:pink", "tab:olive", "tab:cyan", "tab:gray"]


def load_run(run_dir: Path):
    train, val, done = [], [], False
    metrics = run_dir / "metrics.jsonl"
    summary = run_dir / "summary.json"
    if not metrics.exists():
        return None
    # Skip plumbing smokes and runs with a nonstandard geometry: they are not
    # comparable on the same axes.
    if summary.exists():
        header = json.loads(summary.read_text())
        if header.get("seq_len") != 2048:
            return None
        if header.get("tokens_per_step") != 163_840:
            return None
    with metrics.open() as stream:
        for line in stream:
            record = json.loads(line)
            if record["event"] == "train":
                train.append((record["tokens"], record["loss"], record.get("tokens_per_second")))
            elif record["event"] == "validation":
                val.append((record["tokens"], record["loss"]))
            elif record["event"] == "complete":
                done = True
    return {"name": run_dir.name, "train": train, "val": val, "done": done}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("scaling/runs"))
    parser.add_argument("--out-dir", type=Path, default=Path("scaling/plots"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    runs = []
    for run_dir in sorted(args.runs_dir.iterdir()):
        if run_dir.is_dir():
            data = load_run(run_dir)
            if data and (data["train"] or data["val"]):
                runs.append(data)
    if not runs:
        raise SystemExit(f"no runs with metrics.jsonl found under {args.runs_dir}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for index, run in enumerate(runs):
        color = COLORS[index % len(COLORS)]
        label = run["name"] + ("" if run["done"] else " (incomplete)")
        if run["val"]:
            tokens, ce = zip(*run["val"])
            axes[0].plot(tokens, ce, "o-", ms=3, color=color, label=label)
        if run["train"]:
            tokens, loss, _ = zip(*run["train"])
            axes[1].plot(tokens, loss, "-", lw=1, color=color, label=label)
            speeds = [(t, s) for t, _, s in run["train"] if s]
            if len(speeds) > 1:
                st, ss = zip(*speeds)
                axes[2].plot(st[1:], ss[1:], "-", lw=1, color=color, label=label)

    axes[0].set_title("Validation CE vs tokens (frozen stream, full vocab)")
    axes[0].set_ylabel("cross-entropy (nats)")
    axes[1].set_title("Training loss vs tokens")
    axes[1].set_ylabel("train CE (nats)")
    axes[2].set_title("Throughput vs tokens (steady)")
    axes[2].set_ylabel("tokens / second")
    for ax in axes:
        ax.set_xlabel("training tokens")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("MiniPLE scaled pilots — local GPU series")
    fig.tight_layout()
    out = args.out_dir / "scaling_curves.png"
    fig.savefig(out, dpi=140)
    print(f"wrote {out} ({len(runs)} runs: {', '.join(r['name'] for r in runs)})")


if __name__ == "__main__":
    main()

"""Optional Weights & Biases mirror of a run's durable ``metrics.jsonl`` record.

The trainer's authoritative record stays on the box: ``metrics.jsonl``,
``status`` and ``train.log``. W&B is the off-box mirror that makes a rented
run watchable from somewhere else, and it is inert unless ``--wandb`` is
``online`` or ``offline``.

Two rules keep monitoring off the critical path of a result:

- A missing package, a failed ``init`` or a failed ``log`` never stops
  training. Online mode falls back to offline mode, and a mirror that keeps
  failing disables itself after ``_MAX_FAILURES`` attempts; the JSONL record is
  unaffected either way.
- Nothing here feeds back into the model, the optimizer, the data order or the
  logged metric values.
"""
from __future__ import annotations

import sys
from typing import Any

# Events that belong on a run's step axis; every other event lands in the
# summary or the config. Prefixes are the W&B panel namespaces.
_STEPPED = {"train": "train", "validation": "val"}
# Events that describe the run rather than measure it.
_CONFIG_EVENTS = {"start"}
# Structured fields are only useful in the run config, never on a chart.
_NON_METRIC = {"time_unix", "event", "step"}
# A mirror that has failed this many times in a row serves nothing; W&B has
# already retried internally by then.
_MAX_FAILURES = 5


class Tracker:
    """Mirror metric records to W&B; a no-op when ``mode`` is ``"off"``."""

    def __init__(self, mode: str = "off", *, project: str = "miniple",
                 run_name: str | None = None, out_dir=None,
                 config: dict[str, Any] | None = None,
                 tags: list[str] | None = None):
        self.mode = mode
        self._wandb = None
        self._run = None
        self._failures = 0
        self._last_step: int | None = None
        self._warned: set[str] = set()
        if mode == "off":
            return

        try:
            import wandb  # optional dependency; see requirements.txt
        except ImportError as exc:
            self.mode = "off"
            self._warn(f"W&B not importable ({exc}); training continues with "
                       "metrics.jsonl only (pip install wandb to enable)")
            return
        self._wandb = wandb

        # Online mode on a rented box meets transient TLS resets (docs/VAST_3090.md
        # §11), so a failed online init retries as offline rather than aborting.
        modes = [mode, "offline"] if mode == "online" else [mode]
        for attempt, attempt_mode in enumerate(modes):
            try:
                self._run = wandb.init(
                    project=project,
                    name=run_name,
                    # Reattaching by a stable id makes --resume continue the same
                    # W&B run instead of starting a second one.
                    id=run_name,
                    resume="allow",
                    mode=attempt_mode,
                    dir=str(out_dir) if out_dir is not None else None,
                    config=config or {},
                    tags=tags,
                )
            except Exception as exc:  # noqa: BLE001 - monitoring must not abort a run
                if attempt + 1 < len(modes):
                    self._warn(f"W&B init failed ({exc}); retrying in offline mode")
                else:
                    self.mode = "off"
                    self._warn(f"W&B init failed ({exc}); training continues with "
                               "metrics.jsonl only")
                continue
            if attempt_mode != mode:
                self.mode = attempt_mode
            break
        if self._run is None:
            self.mode = "off"

    def _warn(self, message: str) -> None:
        if message not in self._warned:
            self._warned.add(message)
            print(f"tracking: {message}", file=sys.stderr, flush=True)

    def _call(self, action) -> None:
        """Run one W&B call, disabling the mirror if it keeps failing."""
        try:
            action()
            self._failures = 0
        except Exception as exc:  # noqa: BLE001 - monitoring must not abort a run
            self._failures += 1
            if self._failures >= _MAX_FAILURES:
                self._run = None
                self._warn(f"W&B disabled after {_MAX_FAILURES} failed calls ({exc}); "
                           "metrics.jsonl remains the authoritative record")
            else:
                self._warn(f"W&B call failed ({exc}); continuing")

    def log(self, record: dict[str, Any]) -> None:
        """Mirror one ``metrics.jsonl`` record (the same dict the trainer wrote)."""
        if self._run is None:
            return
        event = str(record.get("event", ""))
        metrics = {
            key: value for key, value in record.items()
            if key not in _NON_METRIC
            and isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        if event in _CONFIG_EVENTS:
            config = {
                key: value for key, value in record.items()
                if key in {"args", "model_config", "schedule"}
            }
            if config:
                self._call(lambda: self._run.config.update(config, allow_val_change=True))
            return
        if not metrics:
            return
        if event in _STEPPED:
            prefix = _STEPPED[event]
            outer = {f"{prefix}/{key}": value for key, value in metrics.items()}
            # W&B rejects a decreasing step. Validation can land on the step the
            # last train record already used, so fall back to the internal counter.
            step = record.get("step")
            if step is not None:
                step = int(step)
                if self._last_step is not None and step < self._last_step:
                    step = None
                else:
                    self._last_step = step
            self._call(lambda: self._wandb.log(outer, step=step))
            return
        prefix = event or "run"
        summary = {f"{prefix}/{key}": value for key, value in metrics.items()}
        self._call(lambda: self._run.summary.update(summary))

    def finish(self) -> None:
        """Close the mirror. The JSONL record is complete without this."""
        if self._run is None:
            return
        self._call(lambda: self._wandb.finish())
        self._run = None

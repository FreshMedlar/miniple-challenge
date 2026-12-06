"""CPU checks for the optional W&B mirror (tracking.py).

The mirror is off-box convenience on top of metrics.jsonl, so the properties
that matter are: it is inert when disabled, it never stops training when W&B is
missing or broken, it sends each record under the right prefix and step, and it
survives the step collisions and decreasing steps that a train/validation
logging order produces. A stub module stands in for ``wandb``; no network.
"""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tracking import Tracker


class FakeRun:
    def __init__(self):
        self.config = FakeConfig()
        self.summary = FakeConfig()

    def __getattr__(self, name):
        raise AssertionError(f"unexpected run attribute {name}")


class FakeConfig(dict):
    def update(self, *args, **kwargs):  # match wandb's (dict, allow_val_change=)
        kwargs.pop("allow_val_change", None)
        super().update(*args, **kwargs)


class FakeWandb:
    def __init__(self, fail_init=False, fail_log=False):
        self.init_calls = []
        self.log_calls = []
        self.finished = 0
        self.fail_init = fail_init
        self.fail_log = fail_log
        self.run = FakeRun()

    def init(self, **kwargs):
        self.init_calls.append(kwargs)
        if self.fail_init:
            raise RuntimeError("no network")
        return self.run

    def log(self, payload, step=None):
        if self.fail_log:
            raise RuntimeError("upload failed")
        self.log_calls.append((payload, step))

    def finish(self):
        self.finished += 1


class StubModule:
    """Stand-in for the imported ``wandb`` module."""

    def __init__(self, inner):
        self.Settings = object
        self._inner = inner

    def init(self, **kwargs):
        return self._inner.init(**kwargs)

    def log(self, payload, step=None):
        return self._inner.log(payload, step=step)

    def finish(self):
        return self._inner.finish()


class TrackerTest(unittest.TestCase):
    def setUp(self):
        self._saved = sys.modules.get("wandb")
        self._stderr = io.StringIO()

    def tearDown(self):
        if self._saved is None:
            sys.modules.pop("wandb", None)
        else:
            sys.modules["wandb"] = self._saved

    def install(self, **kwargs):
        fake = FakeWandb(**kwargs)
        sys.modules["wandb"] = StubModule(fake)
        return fake

    def tracker(self, fake, **kwargs):
        with contextlib.redirect_stderr(self._stderr):
            return Tracker("offline", out_dir=Path("runs/x"), **kwargs)

    def test_off_is_inert_and_imports_nothing(self):
        sys.modules.pop("wandb", None)
        with contextlib.redirect_stderr(self._stderr):
            tracker = Tracker("off")
        self.assertEqual(tracker.mode, "off")
        tracker.log({"event": "train", "step": 1, "loss": 1.0})
        tracker.finish()
        self.assertEqual(self._stderr.getvalue(), "")

    def test_missing_package_disables_with_one_warning(self):
        # A None entry makes ``import wandb`` raise ImportError even on hosts
        # where the package is installed; popping only clears the cache, and
        # the fresh import inside Tracker would succeed there.
        sys.modules["wandb"] = None
        with contextlib.redirect_stderr(self._stderr):
            tracker = Tracker("offline")
        self.assertEqual(tracker.mode, "off")
        self.assertIn("not importable", self._stderr.getvalue())
        # Inert afterwards: no exception, no further warning.
        tracker.log({"event": "train", "step": 1, "loss": 1.0})
        self.assertEqual(self._stderr.getvalue().count("not importable"), 1)

    def test_train_and_validation_use_prefixes_and_step(self):
        fake = self.install()
        tracker = self.tracker(fake, run_name="nano-control")
        tracker.log({"time_unix": 0.0, "event": "start", "step": 0,
                     "args": {"lr": 0.0162}, "model_config": {"n_layers": 4}})
        tracker.log({"time_unix": 1.0, "event": "train", "step": 10,
                     "loss": 6.5, "lr": 0.0162, "tokens": 983040})
        # Validation lands on the same step as the train record that preceded it.
        tracker.log({"time_unix": 2.0, "event": "validation", "step": 10,
                     "loss": 6.4, "perplexity": 600.0})
        tracker.log({"time_unix": 3.0, "event": "complete", "step": 152,
                     "tokens": 24903680})
        tracker.finish()

        self.assertEqual(fake.init_calls[0]["id"], "nano-control")
        self.assertEqual(fake.init_calls[0]["resume"], "allow")
        self.assertEqual(fake.run.config["args"], {"lr": 0.0162})
        self.assertEqual(fake.run.config["model_config"], {"n_layers": 4})
        self.assertEqual(fake.log_calls[0],
                         ({"train/loss": 6.5, "train/lr": 0.0162,
                           "train/tokens": 983040}, 10))
        self.assertEqual(fake.log_calls[1], ({"val/loss": 6.4, "val/perplexity": 600.0}, 10))
        self.assertEqual(fake.run.summary["complete/tokens"], 24903680)
        self.assertEqual(fake.finished, 1)

    def test_decreasing_step_falls_back_to_internal_counter(self):
        """W&B rejects a decreasing step; the mirror must not let that matter."""
        fake = self.install()
        tracker = self.tracker(fake)
        tracker.log({"time_unix": 0.0, "event": "train", "step": 20, "loss": 5.0})
        tracker.log({"time_unix": 1.0, "event": "validation", "step": 12, "loss": 4.9})
        self.assertEqual([step for _, step in fake.log_calls], [20, None])

    def test_non_numeric_fields_never_reach_the_metric_stream(self):
        fake = self.install()
        tracker = self.tracker(fake)
        tracker.log({"time_unix": 0.0, "event": "train", "step": 1, "loss": 6.0,
                     "stage": "stable-L2", "checkpoint": "final.pt", "flag": True})
        self.assertEqual(fake.log_calls[0][0], {"train/loss": 6.0})

    def test_failing_calls_disable_the_mirror_without_raising(self):
        fake = self.install(fail_log=True)
        with contextlib.redirect_stderr(self._stderr):
            tracker = self.tracker(fake)
            for step in range(1, 8):
                tracker.log({"time_unix": 0.0, "event": "train", "step": step, "loss": 6.0})
            tracker.finish()
        self.assertEqual(tracker.mode, "offline")
        self.assertIn("disabled after", self._stderr.getvalue())
        self.assertEqual(fake.finished, 0)

    def test_failed_online_init_falls_back_to_offline(self):
        fake = self.install(fail_init=True)
        with contextlib.redirect_stderr(self._stderr):
            tracker = Tracker("online", out_dir=Path("runs/x"), run_name="r")
        self.assertEqual(tracker.mode, "off")
        self.assertEqual([call["mode"] for call in fake.init_calls], ["online", "offline"])


class LogMetricsWiringTest(unittest.TestCase):
    """Both trainers must keep writing metrics.jsonl and mirror the same record."""

    class Recorder:
        def __init__(self):
            self.records = []

        def log(self, record):
            self.records.append(record)

    def check_module(self, module):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            recorder = self.Recorder()
            module.log_metrics(out, "train", tracker=recorder, step=3, loss=6.5)
            module.log_metrics(out, "validation", step=3, loss=6.4)
            text = (out / "metrics.jsonl").read_text()
            written = [json.loads(line) for line in text.splitlines()]
        self.assertEqual([record["event"] for record in written], ["train", "validation"])
        self.assertEqual(recorder.records, written[:1])
        self.assertIn("time_unix", written[0])

    def test_train_log_metrics_writes_and_forwards(self):
        import train
        self.check_module(train)

    def test_scaled_train_log_metrics_writes_and_forwards(self):
        from scaling import train_scaled
        self.check_module(train_scaled)


if __name__ == "__main__":
    unittest.main()

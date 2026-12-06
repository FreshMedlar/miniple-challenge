"""CPU checks for the third-ring run monitor (scripts/watch_run.py).

The monitor exists to catch a run that is alive but not advancing, so the cases
that matter are: a healthy advancing record, a silent record, a step that stayed
put across two polls, a trainer-reported failure, a completed run, and a torn
final line from a writer mid-append. Synthetic run directories; nothing is
trained.
"""
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from watch_run import EXIT_ALERT, EXIT_NO_DATA, EXIT_OK, check


def write_metrics(run_dir: Path, records, trailing: str = ""):
    lines = [json.dumps(record) for record in records]
    (run_dir / "metrics.jsonl").write_text("\n".join(lines) + "\n" + trailing)


def record(event, step, tokens=None, loss=None, age=0.0, tok_s=None):
    payload = {"time_unix": time.time() - age, "event": event, "step": step}
    if tokens is not None:
        payload["tokens"] = tokens
    if loss is not None:
        payload["loss"] = loss
    if tok_s is not None:
        payload["tokens_per_second"] = tok_s
    return payload


class WatchRunTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def poll(self, **kwargs):
        kwargs.setdefault("max_silence", 900.0)
        kwargs.setdefault("min_free_gib", 0.0)
        kwargs.setdefault("previous_step", None)
        return check(self.run_dir, **kwargs)

    def test_healthy_run_reports_progress(self):
        write_metrics(self.run_dir, [record("train", 10, tokens=983040, loss=6.5, tok_s=24000)])
        (self.run_dir / "status").write_text("training\n")
        code, report, step = self.poll()
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(step, 10)
        self.assertIn("step=10", report)
        self.assertIn("0.98M", report)

    def test_missing_record_waits_then_alerts_on_reported_failure(self):
        code, _, _ = self.poll()
        self.assertEqual(code, EXIT_NO_DATA)
        (self.run_dir / "status").write_text("failed (exit 1)\n")
        code, report, _ = self.poll()
        self.assertEqual(code, EXIT_ALERT)
        self.assertIn("failed", report)

    def test_silent_record_alerts(self):
        write_metrics(self.run_dir, [record("train", 10, loss=6.5, age=5000.0)])
        (self.run_dir / "status").write_text("training\n")
        code, report, _ = self.poll()
        self.assertEqual(code, EXIT_ALERT)
        self.assertIn("no record for", report)

    def test_step_stuck_across_polls_alerts(self):
        write_metrics(self.run_dir, [record("train", 10, loss=6.5, tok_s=20000)])
        (self.run_dir / "status").write_text("training\n")
        self.assertEqual(self.poll()[0], EXIT_OK)
        code, report, _ = self.poll(previous_step=10)
        self.assertEqual(code, EXIT_ALERT)
        self.assertIn("stuck at 10", report)

    def test_advancing_step_is_healthy(self):
        write_metrics(self.run_dir, [record("train", 11, loss=6.4, tok_s=20000)])
        self.assertEqual(self.poll(previous_step=10)[0], EXIT_OK)

    def test_complete_run_is_terminal_and_healthy(self):
        write_metrics(self.run_dir, [record("train", 152, loss=5.0),
                                     record("complete", 152, tokens=24903680, age=4000.0)])
        (self.run_dir / "status").write_text("complete\n")
        code, report, _ = self.poll()
        self.assertEqual(code, EXIT_OK)
        self.assertIn("complete", report)

    def test_torn_final_line_is_skipped_not_fatal(self):
        # A writer mid-append leaves a partial last line; the previous complete
        # record still describes the run.
        write_metrics(self.run_dir, [record("train", 10, loss=6.5)],
                      trailing='{"time_unix": 1.0, "event": "tr')
        code, _, step = self.poll()
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(step, 10)

    def test_missing_run_directory_alerts(self):
        code, report, _ = check(self.run_dir / "absent", max_silence=900.0,
                                min_free_gib=0.0, previous_step=None)
        self.assertEqual(code, EXIT_ALERT)
        self.assertIn("does not exist", report)


if __name__ == "__main__":
    unittest.main()

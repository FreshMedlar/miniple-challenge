"""CPU checks for the scaled vehicle's checkpoint and resume path.

A resume is only useful if it continues the *same* trajectory and refuses a
checkpoint it cannot honestly replay. Both properties are tested end to end on
a synthetic corpus: a full uninterrupted run is the reference; a second run is
killed mid-flight and resumed from its last ``latest.pt``; the per-step losses
of the interrupted-then-resumed history must equal the reference exactly. A
third case resumes with a changed token budget and must be refused.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scaling" / "train_scaled.py"

# Geometry chosen to keep the test at a few tens of seconds of CPU: the model is
# the nano preset (7.2M params), the rows are short, and one optimizer update is
# one microbatch. 60 updates give the killer time to catch a checkpoint.
TOKENS_PER_STEP = 32          # micro_batch 1 x grad_accum 1 x seq_len 32
TOTAL_STEPS = 60
TOKEN_BUDGET = TOKENS_PER_STEP * TOTAL_STEPS
KILL_AFTER_STEP = 6           # stop the interrupted run once this step is saved


def write_tokens(path: Path, count: int, seed: int) -> None:
    """A packed uint16 stream over the real vocabulary range."""
    rng = np.random.default_rng(seed)
    rng.integers(0, 32768, size=count, dtype=np.uint16).tofile(path)


class ResumeTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        # Wider than the run consumes, so the loader never wraps and the
        # wrap-time RNG cannot mask a state-restore bug.
        write_tokens(self.tmp / "train.bin", TOKEN_BUDGET * 2, seed=0)
        write_tokens(self.tmp / "val.bin", 20_000, seed=1)

    def tearDown(self):
        self._tmp.cleanup()

    def base_args(self, out_dir: Path) -> list[str]:
        return [
            sys.executable, "-u", str(SCRIPT), "--size", "nano",
            "--train-file", str(self.tmp / "train.bin"),
            "--val-file", str(self.tmp / "val.bin"),
            "--out-dir", str(out_dir),
            "--tokens", str(TOKEN_BUDGET),
            "--micro-batch", "1", "--grad-accum", "1", "--seq-len", "32",
            "--warmup-tokens", "64",
            "--eval-tokens", "320", "--eval-sequences", "2", "--log-tokens", "32",
            "--device", "cpu", "--dtype", "fp32",
        ]

    def losses(self, out_dir: Path) -> dict[int, float]:
        records = [json.loads(line) for line in
                   (out_dir / "metrics.jsonl").read_text().splitlines()]
        return {record["step"]: record["loss"] for record in records
                if record["event"] == "train"}

    def test_resume_continues_the_same_trajectory(self):
        reference = self.tmp / "reference"
        done = subprocess.run(self.base_args(reference) + ["--checkpoint-minutes", "0"],
                              capture_output=True, text=True, cwd=ROOT, timeout=1800)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])

        interrupted = self.tmp / "interrupted"
        proc = subprocess.Popen(self.base_args(interrupted) + ["--checkpoint-minutes", "0.0035"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                text=True, cwd=ROOT)
        checkout = interrupted / "latest.pt"
        killed_after = None
        deadline = time.time() + 600
        try:
            while time.time() < deadline:
                if checkout.exists():
                    try:
                        step = int(torch.load(checkout, map_location="cpu",
                                              weights_only=False)["step"])
                    except Exception:      # a save in flight; try again
                        time.sleep(0.01)
                        continue
                    if step >= KILL_AFTER_STEP:
                        proc.kill()
                        killed_after = step
                        break
                if proc.poll() is not None:
                    break
                time.sleep(0.01)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=60)
            if proc.stderr is not None:
                proc.stderr.close()
        self.assertIsNotNone(
            killed_after,
            "the interrupted run finished before a checkpoint was observed; "
            "the resume equivalence was not exercised",
        )

        resumed = subprocess.run(
            self.base_args(interrupted)
            + ["--resume", str(interrupted / "latest.pt"), "--checkpoint-minutes", "0"],
            capture_output=True, text=True, cwd=ROOT, timeout=1800,
        )
        self.assertEqual(resumed.returncode, 0, resumed.stderr[-2000:])
        self.assertIn("resumed from", resumed.stdout)

        reference_losses = self.losses(reference)
        resumed_losses = self.losses(interrupted)
        self.assertEqual(sorted(reference_losses), sorted(resumed_losses))
        self.assertEqual(sorted(reference_losses), list(range(1, TOTAL_STEPS + 1)))
        for step, loss in reference_losses.items():
            # Same batches, same optimizer state, same RNG: bit-level agreement.
            self.assertAlmostEqual(loss, resumed_losses[step], places=9,
                                   msg=f"loss diverged at step {step} after resume")

        records = [json.loads(line) for line in
                   (interrupted / "metrics.jsonl").read_text().splitlines()]
        resume_events = [record for record in records if record["event"] == "resume"]
        self.assertEqual(len(resume_events), 1)
        self.assertEqual(resume_events[0]["step"], killed_after + 1)

        final = torch.load(interrupted / "latest.pt", map_location="cpu", weights_only=False)
        self.assertEqual(int(final["step"]), TOTAL_STEPS - 1)
        for key in ("optimizer", "loaders", "signature", "torch_rng", "numpy_rng",
                    "python_rng", "model_config", "header"):
            self.assertIn(key, final)
        summary = json.loads((interrupted / "summary.json").read_text())
        self.assertEqual(summary["start_step"], killed_after + 1)
        self.assertEqual(summary["timed_steps"], TOTAL_STEPS - killed_after - 1)
        self.assertTrue(summary["resumed_from"].endswith("latest.pt"))

    def test_resume_refuses_a_changed_budget(self):
        """A different token budget is a different schedule, not a continuation."""
        out_dir = self.tmp / "refused"
        args = self.base_args(out_dir)
        first = subprocess.run(args + ["--checkpoint-minutes", "0"],
                               capture_output=True, text=True, cwd=ROOT, timeout=1800)
        self.assertEqual(first.returncode, 0, first.stderr[-2000:])

        changed_args = list(args)
        changed_args[changed_args.index("--tokens") + 1] = str(TOKEN_BUDGET * 2)
        changed = subprocess.run(
            changed_args + ["--resume", str(out_dir / "latest.pt")],
            capture_output=True, text=True, cwd=ROOT, timeout=1800,
        )
        self.assertNotEqual(changed.returncode, 0)
        self.assertIn("Resume mismatch", changed.stderr)


if __name__ == "__main__":
    unittest.main()

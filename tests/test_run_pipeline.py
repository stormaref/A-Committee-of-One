"""Exercise cache selection through the CLI without downloading data or training a model."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import run_pipeline as runner


class TinyDataset:
    def __init__(self):
        self.targets = [0, 1]

    def __len__(self):
        return len(self.targets)


def score_sample(cleaner, dataset):
    cleaner._save_results_csv([
        dict(index=i, noisy_label=label, real_label=label, is_noisy=False,
             mistakes=0, mode_count=12, label_pred=label, preds="|".join([str(label)] * 12))
        for i, label in enumerate(dataset.targets)
    ])


class RunCacheTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.full = self.root / "animal10n"
        self.quick = self.root / "quick" / "animal10n"
        self.data = TinyDataset()
        patches = [
            patch.object(runner, "load_splits", return_value=(self.data, self.data)),
            patch.object(runner.TTACleaner, "train_model"),
            patch.object(runner.TTACleaner, "test_model", return_value=(0.5,)),
            patch.object(runner.TTACleaner, "evaluate_with_tta", score_sample),
        ]
        for replacement in patches:
            replacement.start()
            self.addCleanup(replacement.stop)

    def cli(self, *args):
        command = ["run_pipeline.py", "--out-dir", str(self.root), *args]
        output = io.StringIO()
        with patch.object(sys, "argv", command), redirect_stdout(output):
            runner.main()
        return output.getvalue()

    def experiment(self, *args):
        return self.cli("--dataset", "animal10n", "--skip-downstream", *args)

    def test_quick_and_full_have_independent_scores_and_reports(self):
        self.experiment()
        summary = (self.full / "summary.json").read_bytes()
        self.experiment("--quick", "--reuse-tta")
        self.assertEqual((self.full / "summary.json").read_bytes(), summary)
        self.assertTrue(json.loads((self.quick / "summary.json").read_bytes())["quick"])
        self.assertEqual(self.cli("--report").count("animal10n"), 2)
        self.assertEqual(self.cli("--report", "--quick").count("animal10n"), 1)
        self.assertIn("reusing verified", self.experiment("--reuse-tta", "--td", "8"))
        self.assertIn("reusing verified", self.experiment("--quick", "--reuse-tta"))
        self.assertEqual(runner.TTACleaner.train_model.call_count, 2)

    def test_reuse_rejects_wrong_mode_changed_settings_and_legacy_csv(self):
        self.experiment()
        self.experiment("--quick")
        meta = self.full / "tta_metadata.json"
        original = meta.read_bytes()
        meta.write_bytes((self.quick / meta.name).read_bytes())
        with self.assertRaisesRegex(SystemExit, "metadata"):
            self.experiment("--reuse-tta")
        meta.write_bytes(original)
        with patch.dict(runner.SIAMESE_PARAMS, backbone="resnet18"):
            with self.assertRaisesRegex(SystemExit, "metadata"):
                self.experiment("--reuse-tta")
        meta.unlink()
        with self.assertRaisesRegex(SystemExit, "metadata"):
            self.experiment("--reuse-tta")

    def test_reuse_rejects_changed_labels_or_damaged_predictions(self):
        self.experiment()
        self.data.targets.reverse()
        with self.assertRaisesRegex(SystemExit, "Cached rows"):
            self.experiment("--reuse-tta")
        self.data.targets.reverse()
        (self.full / "tta_results.csv").write_bytes(b"truncated")
        with self.assertRaisesRegex(SystemExit, "metadata"):
            self.experiment("--reuse-tta")

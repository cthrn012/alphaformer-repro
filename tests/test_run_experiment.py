import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import run_experiment as rx

# Mirrors the stable-baselines3 table layout; two rollouts, so the last must win.
FAKE_SCRIPT = """
import os, sys
print(' '.join(sys.argv[1:]))
print('| test/          |        |')
print('|    ic_mean     | 0.01   |')
print('|    rank_ic_mean | 0.02  |')
print('|    ic_mean     | 0.03   |')
print('|    rank_ic_mean | -0.04 |')
os.makedirs('out', exist_ok=True)
sys.exit(int(os.environ.get('FAKE_EXIT', '0')))
"""


class RunExperimentTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.upstream = self.root / "third_party" / "alphagen"
        self.upstream.mkdir(parents=True)
        (self.upstream / "fake.py").write_text(FAKE_SCRIPT)
        self.data = self.root / "qlib"
        self.data.mkdir()
        (self.data / "a.bin").write_bytes(b"123")
        self.config = {"name": "t", "script": "fake.py", "seeds": [7],
                       "data_dir": str(self.data), "args": {"steps": 5}}

    def test_successful_run_is_logged(self):
        manifest = rx.run_seed(self.config, "c.json", 7, root=self.root)
        self.assertEqual(manifest["status"], "ok")
        self.assertEqual(manifest["metrics"], {"ic_mean": "0.03", "rank_ic_mean": "-0.04"})
        log = (self.root / "runs" / manifest["run_id"] / "stdout.log").read_text()
        self.assertIn("--random_seeds=7 --steps=5", log)
        self.assertTrue((self.root / "runs" / manifest["run_id"] / "out").is_dir())
        saved = self.root / "results" / "manifests" / f"{manifest['run_id']}.json"
        self.assertEqual(json.loads(saved.read_text())["seed"], 7)
        with (self.root / "results" / "runs.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(rows[0]["seed"], "7")
        self.assertEqual(rows[0]["status"], "ok")
        self.assertEqual(rows[0]["ic_mean"], "0.03")
        self.assertEqual(rows[0]["data_fingerprint"], manifest["data_fingerprint"])
        self.assertEqual(float(rows[0]["runtime_seconds"]), manifest["runtime_seconds"])

    def test_failed_run_is_still_recorded(self):
        (self.upstream / "fake.py").write_text("import sys; sys.exit(3)")
        manifest = rx.run_seed(self.config, "c.json", 7, root=self.root)
        self.assertEqual((manifest["status"], manifest["exit_code"]), ("failed", 3))
        self.assertIn("failed", (self.root / "results" / "runs.csv").read_text())

    def test_missing_data_stops_before_launch(self):
        self.config["data_dir"] = str(self.root / "missing")
        with self.assertRaises(SystemExit):
            rx.run_seed(self.config, "c.json", 7, root=self.root)
        self.assertFalse((self.root / "runs").exists())

    def test_dry_run_writes_nothing(self):
        rx.run_seed(self.config, "c.json", 7, root=self.root, dry_run=True)
        self.assertFalse((self.root / "results").exists())

    def test_fingerprint_changes_with_data(self):
        before = rx.fingerprint_data(self.data)
        (self.data / "b.bin").write_bytes(b"4")
        self.assertNotEqual(before, rx.fingerprint_data(self.data))

    def test_results_do_not_mark_repo_dirty(self):
        def git(*args):
            subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True)
        git("init", "-q")
        (self.root / ".gitignore").write_text("third_party/\nqlib/\n")
        git("add", ".")
        git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "x")
        (self.root / "results").mkdir()
        (self.root / "results" / "runs.csv").write_text("x")
        self.assertFalse(rx.git_state(self.root, ":!results")[1])
        (self.root / "new.py").write_text("x")
        self.assertTrue(rx.git_state(self.root, ":!results")[1])


if __name__ == "__main__":
    unittest.main()

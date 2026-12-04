"""Checks for split integrity and portable release tooling; no CUDA required."""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


recipe = module("recipe", ROOT / "tools/run_recipe.py")
sys.path.insert(0, str(ROOT / "tools"))
history_runner = module("history_runner", ROOT / "tools/train_stage1_history.py")
raw = module("raw_export", ROOT / "tools/package_raw.py")
pairs_tool = module("package_dataset", ROOT / "tools/package_dataset.py")


class ReleaseToolsTest(unittest.TestCase):
    def test_outdoor_ids_use_audited_mapping_and_exist_in_raw_inventory(self):
        import csv
        with (ROOT / "manifests/sample_provenance.csv").open() as handle:
            rows = [r for r in csv.DictReader(handle) if r["origin"] == "additional"]
        self.assertEqual({r["raw_capture_id"] for r in rows},
                         {f"outdoor_{i:03d}" for i in range(1, 205)})
        with (ROOT / "manifests/raw_captures.csv").open() as handle:
            captures = {r["capture_id"] for r in csv.DictReader(handle)}
        self.assertTrue(all(r["raw_capture_id"] in captures for r in rows))
        self.assertEqual(next(r for r in rows if r["sample_id"] == "cleaned_1301")["raw_capture_id"],
                         "outdoor_001")

    def test_training_horizon_is_preserved(self):
        config = json.loads((ROOT / "configs/stage1.json").read_text())
        cmd = recipe.command("stage1", config, Path("dataset"), Path("run"), Path("sd21"))
        self.assertEqual(cmd[cmd.index("--max-steps") + 1], "150000")
        self.assertEqual(cmd[cmd.index("--base-model") + 1], "sd21")
        self.assertNotIn("--resume", cmd)
        self.assertIn("75000", cmd[cmd.index("--save-steps") + 1].split(","))

    def test_historical_process_boundaries_and_milestones(self):
        config = json.loads((ROOT / "configs/stage1.json").read_text())
        history = json.loads((ROOT / "configs/stage1_history.json").read_text())
        commands = history_runner.history_commands(config, history, Path("data"),
                                                   Path("run"), Path("sd21"), 75000)
        self.assertEqual([c[c.index("--max-steps") + 1] for c in commands],
                         ["1000", "10000", "30000", "150000"])
        self.assertNotIn("--resume", commands[0])
        self.assertTrue(all("--resume" in c for c in commands[1:]))
        self.assertEqual(commands[0][commands[0].index("--validate-steps") + 1], "100,300,1000")
        self.assertEqual(commands[-1][commands[-1].index("--stop-after-steps") + 1], "75000")

    def test_raw_export_checks_exact_frame_indices(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "raw").mkdir()
            (root / "raw/raw_000.png").write_bytes(b"incomplete")
            capture = {"source": "run", "capture_id": "run_0001", "raw_dir": str(root / "raw"),
                       "metadata": [], "rgb": ""}
            with self.assertRaisesRegex(ValueError, "exactly frame indices"):
                raw.export_capture(capture, root / "out")

    def test_archive_hashes_and_payload(self):
        import hashlib
        import tarfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "raw").mkdir()
            for index in range(180):
                (root / "raw" / f"raw_{index:03d}.png").write_bytes(f"frame {index}".encode())
            capture = {"source": "run", "capture_id": "run_0001", "raw_dir": str(root / "raw"),
                       "metadata": [], "rgb": ""}
            record = raw.export_capture(capture, root / "out")
            with tarfile.open(root / "out" / record["archive"]) as archive:
                for member in record["files"]:
                    data = archive.extractfile("run_0001/" + member["path"]).read()
                    self.assertEqual(hashlib.sha256(data).hexdigest(), member["sha256"])
            self.assertEqual(record, raw.export_capture(capture, root / "out"))


    def test_pair_archives_keep_pairs_whole_and_under_the_limit(self):
        pairs = [(f"s{i:02d}", [300 + i, 700]) for i in range(40)]
        limit, overhead = 8000, 2000
        shards = pairs_tool.plan_shards(pairs, limit, overhead)
        self.assertEqual([s for shard in shards for s in shard], [p[0] for p in pairs])
        sizes = dict(pairs)
        for shard in shards:
            total = overhead + sum(pairs_tool.member_bytes(b) for s in shard for b in sizes[s])
            self.assertLessEqual(total, limit)
        with self.assertRaisesRegex(ValueError, "does not fit"):
            pairs_tool.plan_shards([("big", [limit])], limit, overhead)

if __name__ == "__main__":
    unittest.main()

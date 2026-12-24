import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from archlab.training.storage import build, transfer
from archlab.training.storage import bulk_offload_main as main


class OffloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "nas/weight"
        self.source.parent.mkdir()
        self.source.write_bytes(b"payload")
        self.target = self.root / "oss/weight"

    def test_copy_then_link_and_resume(self):
        result = transfer(self.source, self.target)
        self.assertFalse(self.source.is_symlink())
        self.assertEqual(result["sha256"], hashlib.sha256(b"payload").hexdigest())
        transfer(self.source, self.target, link=True)
        self.assertTrue(self.source.is_symlink())
        self.assertEqual(self.source.read_bytes(), b"payload")
        self.assertTrue(transfer(self.source, self.target, link=True)["linked"])

    def test_same_path_cannot_destroy_source(self):
        with self.assertRaises(ValueError):
            transfer(self.source, self.source, link=True)
        self.assertFalse(self.source.is_symlink())
        self.assertEqual(self.source.read_bytes(), b"payload")

    def test_destination_collision_is_preserved(self):
        self.target.parent.mkdir()
        self.target.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            transfer(self.source, self.target, link=True)
        self.assertEqual(self.target.read_bytes(), b"changed")
        self.assertFalse(self.source.is_symlink())

    def test_sealed_digest_mismatch_never_publishes(self):
        with self.assertRaises(ValueError):
            transfer(self.source, self.target, link=True, expected_sha="0" * 64)
        self.assertFalse(self.source.is_symlink())
        self.assertFalse(self.target.exists())

    def test_active_remote_readers_block_link_replacement(self):
        (self.source.parent / ".archlab-storage-in-use.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Active readers"):
            transfer(self.source, self.target, link=True)
        self.assertFalse(self.source.is_symlink())
        self.assertFalse(self.target.exists())
        transfer(self.source, self.target, link=False)
        self.assertEqual(self.target.read_bytes(), b"payload")
        tasks, summary = build(self.source.parent, self.target.parent, minimum_bytes=1)
        self.assertEqual(tasks, [])
        self.assertEqual(len(summary["active_reader_trees_skipped"]), 1)

    def test_journal_resume_retries_failed_files_and_preserves_verified_files(self):
        second = self.source.with_name("second")
        second.write_bytes(b"second payload")
        rows = [
            {"source": str(self.source), "destination": str(self.target)},
            {"source": str(second), "destination": str(self.target.with_name("second"))},
        ]
        plan, journal = self.root / "plan.jsonl", self.root / "journal.sqlite"
        plan.write_text("".join(json.dumps(row) + "\n" for row in rows))
        args = ["offload", "--plan", str(plan), "--database", str(journal), "--workers", "1"]

        def interrupted(source, destination, *args):
            if source == str(second):
                raise OSError("temporary read failure")
            return transfer(source, destination, *args)

        with patch("sys.argv", args), patch("archlab.training.storage.transfer", interrupted):
            with self.assertRaises(SystemExit):
                main()
        with patch("sys.argv", args), patch(
            "archlab.training.storage.transfer", wraps=transfer
        ) as resumed:
            main()
            self.assertEqual(resumed.call_count, 1)
            self.assertEqual(resumed.call_args.args[0], str(second))
        self.assertEqual(self.target.read_bytes(), b"payload")
        self.assertEqual(self.target.with_name("second").read_bytes(), b"second payload")
        with sqlite3.connect(journal) as db:
            self.assertEqual(db.execute("SELECT DISTINCT state FROM transfers").fetchall(), [("verified",)])

    def test_selector_preserves_active_saves_and_source_repos(self):
        src = self.root / "results"
        dst = self.root / "outputs"
        src.mkdir()
        dst.mkdir()
        for name in [
            "ready/checkpoints/step-000001",
            "active/checkpoints/step-000002",
            "source/.git",
        ]:
            (src / name).mkdir(parents=True)
        (src / "ready/checkpoints/step-000001/COMPLETE.json").write_text("{}")
        for name in [
            "ready/checkpoints/step-000001/weight.pt",
            "active/checkpoints/step-000002/weight.pt",
            "source/weight.pt",
        ]:
            (src / name).write_bytes(b"1234")
        tasks, summary = build(src, dst, minimum_bytes=1)
        self.assertEqual(len(tasks), 1)
        self.assertIn("/ready/", tasks[0]["source"])
        self.assertEqual(len(summary["incomplete_checkpoints_skipped"]), 1)
        self.assertEqual(summary["source_repositories_skipped"], 1)


if __name__ == "__main__":
    unittest.main()

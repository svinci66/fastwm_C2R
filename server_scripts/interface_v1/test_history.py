"""Exercise the preflight's read-only scan on synthetic legacy directory layouts."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "vlm_wam_50task_kit")]
import history as h


class HistoryTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.work = Path(d.name)
        self.runs = self.work / "runs"
        self.current = self.runs / "interface_v1_current"
        self.current.mkdir(parents=True)
        self.tasks = ["click_bell", "open_laptop"]

    def write(self, rel, data):
        path = self.runs / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data if isinstance(data, str) else json.dumps(data))
        return path

    def scan(self):
        excluded, audit = h.scan(self.work, self.current, self.tasks)
        json.dumps(audit, allow_nan=False)
        return excluded, audit

    def test_old_pair_old_v3_and_other_heads(self):
        plan = dict(v3_sha256=h.V3_SHA256, fastwam_sha256=h.FASTWAM_SHA256, domain="demo_clean")
        self.write("clean_pair/plan.json", plan)
        meta = dict(plan=h.digest_object(plan), task="open_laptop", domain="demo_clean", row=dict(seed=730004))
        rec = dict(metadata=meta, native=dict(initial={"rgb_sha256": "x"}, success=True),
                   v3=dict(initial={"rgb_sha256": "y"}, success=False))
        path = self.write("clean_pair/pairs/open_laptop/730004.json", {"data": rec, "sha256": "legacy"})
        suffix = f"MT-M1+_{h.V3_SHA256[:16]}"
        self.write(f"evaluation/v1/click_bell/random/seed-100000-x/{suffix}/100101.json",
                   dict(task="click_bell", domain="random", mode="MT-M1+", seed=100101, head_sha256=h.V3_SHA256))
        self.write("evaluation/v1/click_bell/random/seed-730000-x/MT-M1+_0123456789abcdef/730101.json", "unread")
        self.write("evaluation/v1/click_bell/random/seed-730000-x/MT-B0+_0123456789abcdef/730102.json", "unread")
        before = path.read_bytes()
        excluded, audit = self.scan()
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(excluded, dict(click_bell=[730000, 730001, 730101, 730102], open_laptop=[730004]))
        inventory = {(r["arm"], r["domain"]): r["with_rgb"] for r in audit["incompatible"]}
        self.assertEqual(inventory, {("N", "clean"): 1, ("A", "clean"): 1, ("A", "random"): 0})
        self.assertEqual(audit["warnings"], [])
        rec["native"]["success"] = False
        path.write_text(json.dumps({"data": rec, "sha256": "legacy"}))
        self.assertEqual((excluded, audit), self.scan())

    def test_training_diagnostic_panel_and_csv_seeds(self):
        self.write("prepared/manifest.jsonl", '{"task":"click_bell","seed":730004}\n'
                   '{"task":"open_laptop","seed":740000}\n{"task":"open_laptop","seed":729999}\n')
        self.write("training/mt_m1_50t_v4/random_panel/open_laptop.json",
                   dict(task="open_laptop", accepted=[{"seed": 730002}], rejections=[{"seed": 730003}]))
        self.write("diagnostics/phase2/plan.json", dict(cases=[dict(task="open_laptop", seed=739999)]))
        self.write("diagnostics/phase2/open_laptop/730005/result.json", {})
        self.write("other/episode.csv", "task,seed,success\nopen_laptop,730006,0\n")
        self.write("other/seed.txt", "730007\n")
        self.write("interface_v1_current/panel/random/click_bell.json",
                   dict(task="click_bell", accepted=[{"seed": 730009}]))
        excluded, audit = self.scan()
        self.assertEqual(excluded["click_bell"], [730000, 730001, 730004, 730007])
        self.assertEqual(excluded["open_laptop"], [730002, 730003, 730005, 730006, 730007, 739999])
        self.assertEqual(audit["ambiguous_seeds"], [730007])
        self.assertEqual(audit["sources"]["prepared"]["jsonl_rows"], 3)
        self.assertNotIn("interface_v1_current", audit["sources"])

    def test_bare_seed_lists_and_numeric_keys(self):
        self.write("legacy/panel/open_laptop.json", [730012, "730013", 729999, 740000])
        self.write("legacy/seeds.json", [730014, "730015"])
        self.write("legacy/click_bell/selected.jsonl", '730016\n"730017"\n[730018, 730019]\n')
        self.write("legacy/by_seed.json", {"task": "open_laptop",
                                         "seeds": {"730020": True, "730021": {"score": 0}}})
        self.write("legacy/records.json", {"730022": {"task": "click_bell"}, "730023": {}})
        self.write("legacy/unrelated.json", {"initial": {"730024": 1}, "controls": [730025],
                                             "metrics": {"730026": 12}, "sizes": [730027]})
        self.write("legacy/notes.json", ["took 730028 bytes"])
        excluded, audit = self.scan()
        self.assertEqual(audit["ambiguous_seeds"], [730014, 730015, 730023])
        self.assertEqual(excluded["open_laptop"], [730012, 730013, 730014, 730015, 730020, 730021, 730023])
        self.assertEqual(excluded["click_bell"], [730000, 730001, 730014, 730015, 730016, 730017, 730018,
                                                  730019, 730022, 730023])
        self.assertFalse(audit["warnings"])

    def test_csv_history_identity_is_separate_from_results(self):
        self.write("legacy/gains.csv", 'task,gained_seeds,lost_seeds\nopen_laptop,"730030,730031",730032\n')
        path = self.write("legacy/clean_pairs.csv",
                          "task,seed,native,v3,outcome,initial_sha256\n"
                          "click_bell,730033,1,0,lost,abc\nclick_bell,730034,0,0,both_fail,def\n")
        self.write("legacy/v3_only.csv", "task,seed,v3\nclick_bell,730035,1\n")
        self.write("legacy/comparison.csv",
                   "task,seed,domain,comparison,lhs,rhs\nopen_laptop,730036,random,A-N,1,0\n")
        self.write("other/episode.csv", "task,seed,domain,arm,weight_sha256,success\n"
                   f"click_bell,730037,clean,A,{h.V3_SHA256},1\n"
                   f"open_laptop,730038,demo_randomized,N,{h.FASTWAM_SHA256},0\n"
                   "open_laptop,730039,demo_randomized,A,,0\n"
                   "open_laptop,730040,demo_randomized,MT-M1+,different,1\n")
        self.write("other/aliases.csv", "task_name,env_seed,domain,mode\nopen_laptop,730041,clean,native\n")
        self.write("other/anonymous.csv", "task,seed,domain,success\nopen_laptop,730042,random,1\n")
        excluded, audit = self.scan()
        self.assertEqual(excluded["click_bell"], [730000, 730001, 730033, 730034, 730035, 730037])
        self.assertEqual(excluded["open_laptop"], [730030, 730031, 730032, 730036, 730038, 730039,
                                                  730040, 730041, 730042])
        census = {(r["source"], r["arm"], r["domain"]): (r["files"], r["records"])
                  for r in audit["incompatible"]}
        self.assertEqual(census, {("legacy", "N?", "unknown"): (1, 2), ("legacy", "A?", "unknown"): (2, 3),
                                  ("legacy", "N?", "random"): (1, 1), ("legacy", "A?", "random"): (1, 1),
                                  ("other", "A", "clean"): (1, 1), ("other", "N", "random"): (1, 1),
                                  ("other", "A?", "random"): (1, 1), ("other", "N?", "clean"): (1, 1)})
        for group in audit["incompatible"]:
            self.assertEqual(group["csv_rows"], group["records"])
            self.assertEqual((group["with_rgb"], group["with_full_initial"]), (0, 0))
            self.assertIn("incomplete_fingerprints", group["reasons"])
            self.assertEqual("unverified_checkpoint" in group["reasons"], group["arm"].endswith("?"))
        self.assertFalse(audit["warnings"])
        path.write_text(path.read_text().replace("1,0,lost", "0,1,gained"))
        self.assertEqual((excluded, audit), self.scan())

    def test_broken_files_and_symlinks_are_not_reused(self):
        outside = self.work / "outside"
        outside.mkdir()
        private = outside / "cases.json"
        private.write_text('{"task":"click_bell","seed":730999}')
        (self.runs / "link").symlink_to(outside)
        (self.runs / "linked.json").symlink_to(private)
        self.write("old/plan.json", "broken")
        self.write("diagnostics/trace.jsonl", 'broken\n{"task":"click_bell","seed":730888}\n')
        excluded, audit = self.scan()
        self.assertEqual(excluded["click_bell"], [730000, 730001, 730888])
        self.assertEqual(len(audit["warnings"]), 4)
        self.assertFalse(audit["incompatible"])
        self.assertNotIn("730999", json.dumps(audit))


if __name__ == "__main__":
    unittest.main()

"""CPU replay tests. No simulator, CUDA allocation or production run directories."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1] / "vlm_wam_50task_kit")]

import panel as m


class Env:
    def __init__(self):
        self.pose = SimpleNamespace(p=np.zeros(3), q=np.array([1., 0., 0., 0.]))
        self.scene = SimpleNamespace(get_all_actors=lambda: [self], get_all_articulations=lambda: [self])
        self.get_pose = self.get_root_pose = lambda: self.pose
        self.get_name = lambda: "thing"
        self.get_qpos = lambda: np.zeros(2)
        self.wall_texture = self.table_texture = None
        self.table_xy_bias = [0.3, 0]
        self.table_z_bias = 0.0
        self.closes = 0
        self.expert = []
        self.altered = False
        self.success_at = 25

    def get_cluttered_table(self, cluttered_numbers=10, xlim=[-0.59, 0.59], ylim=[-0.34, 0.34], zlim=[0.741]):
        xlim[0] += self.table_xy_bias[0]
        xlim[1] += self.table_xy_bias[0]
        self.record_cluttered_objects = [dict(object_type="ball", object_index=0)]

    def setup_demo(self, **cfg):
        self.seed = cfg["seed"]
        self.record_cluttered_objects = []
        self.eval_success = False
        self.take_action_cnt = 0
        self.step_lim = 26
        if cfg["task_config"] == "demo_randomized":
            self.get_cluttered_table()

    def play_once(self):
        self.expert.append(self.seed)
        self.plan_success = True
        self.eval_success = self.seed != m.START + 1
        return {"info": {"{A}": "050_bell/base1", "{a}": "right"}}

    def close_env(self, clear_cache):
        self.closes += 1

    def set_instruction(self, instruction):
        self.instruction = instruction

    def get_obs(self):
        obs = {cam: dict(rgb=np.full((240, 320, 3), i + int(self.altered), dtype=np.uint8))
               for i, cam in enumerate(m.CAMERAS)}
        return dict(observation=obs, joint_action=dict(vector=np.zeros(14)))

    def take_action(self, action, action_type):
        self.take_action_cnt += 1
        self.eval_success = self.take_action_cnt == self.success_at

    def check_success(self):
        return self.eval_success


class FakePolicy:
    def __init__(self):
        self.policy = SimpleNamespace(reset=lambda: None)
        self.noise_sha256 = m.NOISE
        self.calls = 0

    def actions(self, arm, obs, views, state, instruction):
        self.calls += 1
        return np.zeros((32, 14), np.float32)


class Unstable(Exception):
    pass


class PanelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generator, cls.lang = m.run.load_language(m.load_config()["paths"]["description_root"])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.task = "click_bell"
        self.plan = dict(size=1, tasks=[self.task], limits={self.task: 26}, language=self.lang,
                         excluded={self.task: [m.START]})
        self.env = Env()
        m.fixed_clutter_bounds(self.env)
        self.policy = FakePolicy()
        self.cfg = dict(task_config="demo_randomized")

    def register(self, domain):
        p = m.panel_for(self.out, self.plan, domain, self.task)
        with patch.dict(sys.modules, {"envs.utils.create_actor": SimpleNamespace(UnStableError=Unstable)}):
            m.screen(self.out, self.plan, p, self.env, dict(task_config=m.run.DOMAINS[domain]),
                     type(self).generator)
        return m.panel_for(self.out, self.plan, domain, self.task)

    def prepare(self):
        self.register("clean")
        p = self.register("random")
        m.lock_panel(self.out, self.plan)
        self.row = p["accepted"][0]
        self.key = m._key(p, self.row, "N", m._weights(self.out, self.plan, ["N"]))

    def collect(self):
        return m.collect(self.out, self.plan, "random", self.task, 1, ["N", "A"])

    def evaluate(self):
        m.evaluate_one(self.out, self.key, self.row, self.policy, self.env, self.cfg, Unstable)

    def test_all_domains_first_unseen_and_exclusions(self):
        clean = self.register("clean")
        self.assertEqual(self.collect(), [])
        with self.assertRaisesRegex(ValueError, "Incomplete registration"):
            m.lock_panel(self.out, self.plan)
        random = self.register("random")
        self.assertEqual(clean["accepted"][0]["initial"]["clutter"], [])
        self.assertTrue(random["accepted"][0]["initial"]["clutter"])
        self.assertEqual(self.env.expert, [m.START + 1, m.START + 2] * 2)
        self.assertEqual([r["reason"] for r in random["rejected"]], ["excluded", "expert_failed"])
        self.assertEqual(random["accepted"][0]["seed"], 730002)
        first = m.lock_panel(self.out, self.plan)
        self.assertEqual(first, m.lock_panel(self.out, self.plan))
        views, state, text = m.observation(self.out, self.plan, "random", self.task, 0)
        self.assertEqual(views.shape, (3, 240, 320, 3))
        self.assertEqual(state.shape, (14,))
        self.assertIn(text, type(self).generator(self.task, [random["accepted"][0]["scene"]], 100,
                                                 seed=m.START+2)[0]["unseen"])
        self.assertEqual(random["accepted"][0]["initial"]["bounds"][0][0], -0.59 + 0.3)

    def test_reject_resealed_unregistered_panel_or_changed_sample(self):
        self.prepare()
        path = m._obs_path(self.out, "random", self.task, 0)
        x, s, t = m.observation(self.out, self.plan, "random", self.task, 0)
        np.savez(path, views=x, state=s, instruction=t + "!")
        with self.assertRaisesRegex(ValueError, "Observation changed"):
            m.observation(self.out, self.plan, "random", self.task, 0)
        path = m._path(self.out, "random", self.task)
        p = m.unseal(path)
        p["accepted"][0]["initial"]["state"][2] += 1
        m.seal(path, p)
        with self.assertRaisesRegex(ValueError, "panel changed"):
            self.collect()

    def test_reject_candidate_hole_wrong_plan_and_clean_clutter(self):
        p = self.register("clean")
        path = m._path(self.out, "clean", self.task)
        with self.assertRaises(ValueError):
            m.panel_for(self.out, dict(self.plan, excluded={}), "clean", self.task)
        p["accepted"][0]["initial"]["clutter"].append(["ball", "1"])
        m.seal(path, p)
        with self.assertRaisesRegex(ValueError, "initial observation"):
            m.panel_for(self.out, self.plan, "clean", self.task)
        p["accepted"][0]["initial"]["clutter"].clear()
        p["rejected"].pop()
        m.seal(path, p)
        with self.assertRaisesRegex(ValueError, "candidate ledger"):
            m.panel_for(self.out, self.plan, "clean", self.task)

    def test_order_and_reuse(self):
        self.assertEqual([m.order("A", i) for i in range(2)], [["N", "A"], ["A", "N"]])
        self.assertEqual([m.order("Rz", i)[0] for i in range(4)], ["L", "Rz", "Rp", "L"])
        self.prepare()
        self.evaluate()
        self.evaluate()
        self.assertEqual(self.policy.calls, 2)
        n, a = self.collect()
        self.assertEqual((n["attempts"], n["controls"], n["success"], n["noise_sha256"]), (1, 25, True, m.NOISE))
        self.assertEqual((a["status"], a["success"]), ("pending", None))

    def test_registration_retries_same_expert_then_accepts(self):
        original = m._initial
        seen = []

        def flaky(env, cfg, row, limit):
            seen.append((row["seed"], row["episode"], row["instruction"]))
            if len(seen) < 3:
                raise Unstable("settling")
            return original(env, cfg, row, limit)

        with patch.object(m, "_initial", flaky):
            p = self.register("random")
        self.assertNotIn("registering", p)
        self.assertEqual(self.env.expert, [m.START + 1] + [m.START + 2] * 3)
        self.assertEqual(len(set(seen)), 1)
        self.assertEqual(self.env.closes, 7)  # 4 expert and 3 policy-side setups
        self.assertEqual(p["accepted"][0]["registration_failures"], ["unstable setup: settling"] * 2)
        self.assertEqual(p["next_seed"], m.START + 3)

    def test_registration_crash_and_exhaustion_survive_restart(self):
        failing = m.START + 2
        with patch.object(m, "_initial", side_effect=[Unstable("tilted"), KeyboardInterrupt()]):
            with self.assertRaises(KeyboardInterrupt):
                self.register("random")
        p = m.panel_for(self.out, self.plan, "random", self.task)
        self.assertEqual((p["next_seed"], p["accepted"]), (failing, []))
        self.assertEqual(p["registering"]["registration_failures"],
                         ["unstable setup: tilted", "interrupted during registration"])
        original = m._initial

        def still_unstable(env, cfg, row, limit):
            if row["seed"] == failing:
                raise Unstable("tilted")
            return original(env, cfg, row, limit)

        with patch.object(m, "_initial", still_unstable):
            p = self.register("random")
        self.assertEqual(self.env.expert.count(failing), m.MAX_RESETS)
        rejected = p["rejected"][-1]
        self.assertEqual((rejected["seed"], rejected["reason"]), (failing, "registration_reset_exhausted"))
        self.assertEqual(len(rejected["registration_failures"]), m.MAX_RESETS)
        self.assertEqual(p["accepted"][0]["seed"], failing + 1)
        self.assertNotIn("registering", p)
        self.register("clean")
        m.lock_panel(self.out, self.plan)
        npz = m.observation(self.out, self.plan, "random", self.task, 0)
        self.assertEqual(npz[-1], p["accepted"][0]["instruction"])

    def test_registered_unstable_never_replaced(self):
        self.prepare()
        panel_path = m._path(self.out, "random", self.task)
        before = panel_path.read_bytes()
        with patch.object(m, "_initial", side_effect=Unstable("tilted")) as reset:
            self.evaluate()
            self.assertEqual(reset.call_count, m.MAX_RESETS)
        self.evaluate()
        self.assertEqual(panel_path.read_bytes(), before)
        n = self.collect()[0]
        self.assertEqual((n["status"], n["seed"], self.policy.calls), ("missing", self.row["seed"], 0))
        self.assertEqual(n["reason"].count("unstable setup: tilted"), m.MAX_RESETS)

    def test_unexpected_errors_propagate(self):
        with patch.object(m.run, "expert_scene", side_effect=KeyError("settings")):
            with self.assertRaisesRegex(KeyError, "settings"):
                self.register("random")
        self.prepare()
        with patch.object(m.run, "expert_scene", side_effect=AssertionError("bad config")):
            with self.assertRaisesRegex(AssertionError, "bad config"):
                self.evaluate()
        with patch.object(m, "_initial", side_effect=TypeError("wrong shape")):
            with self.assertRaisesRegex(TypeError, "wrong shape"):
                self.evaluate()
        self.assertEqual(self.collect()[0]["status"], "pending")
        self.assertEqual(self.policy.calls, 0)

    def test_expert_planner_error_retries_only_at_reset(self):
        self.prepare()
        original = m.run.expert_scene
        seen = []

        def flaky(env, episode, seed, cfg):
            seen.append(seed)
            if len(seen) == 1:
                raise AssertionError("target_pose cannot be None for move action.")
            return original(env, episode, seed, cfg)

        with patch.object(m.run, "expert_scene", flaky):
            self.evaluate()
        self.assertEqual(seen, [self.row["seed"]] * 2)
        n = self.collect()[0]
        self.assertEqual((n["attempts"], n["status"]), (2, "ok"))

    def test_failure_needs_full_horizon(self):
        self.prepare()
        self.env.success_at = 27
        self.evaluate()
        n = self.collect()[0]
        self.assertEqual((n["success"], n["controls"], n["chunks"]), (False, 26, 2))
        path = m._result(self.out, self.key)
        record = m.unseal(path)
        record["outcome"]["controls"] = 25
        m.seal(path, record)
        with self.assertRaisesRegex(ValueError, "Invalid verdict"):
            self.collect()

    def test_crash_and_mismatch_never_get_sixth_reset(self):
        self.prepare()
        self.policy.noise_sha256 = "1" * 64
        with self.assertRaisesRegex(ValueError, "noise"):
            self.evaluate()
        self.env.altered = True
        self.evaluate()
        self.env.altered = False
        self.evaluate()
        n = self.collect()[0]
        self.assertEqual((n["attempts"], n["success"], n["status"]), (5, None, "missing"))
        self.assertEqual(self.env.expert[4:], [730002] * 5)
        self.assertIn("initial mismatch", n["reason"])
        self.assertEqual(self.policy.calls, 1)

    def test_other_arm_cannot_reuse_result(self):
        self.prepare()
        self.evaluate()
        wrong = m._result(self.out, dict(self.key, arm="A"))
        m.seal(wrong, m.unseal(m._result(self.out, self.key)))
        with self.assertRaisesRegex(ValueError, "identity"):
            self.collect()


if __name__ == "__main__":
    unittest.main()

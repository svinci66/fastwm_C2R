"""CPU checks for paired Clean rollouts, without a simulator, models or saved data."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

if __package__:
    from . import paired
else:
    import paired


class TestPaired(unittest.TestCase):
    def setUp(self):
        self.row = dict(episode=0, seed=paired.START, instruction="Lift the cup.", scene={"{A}": "cup"})
        self.panel = dict(task="lift", plan="plan", accepted=[self.row])
        self.meta = paired.metadata(self.panel, self.row, 25)
        self.initial = dict(rgb_sha256="ab" * 32, actors_sha256="cd" * 32, state=[0.] * 14,
                            articulations_sha256="de" * 32, table_xy=[0., 0.], table_z=0., clutter=[])
        result = dict(initial=self.initial, controls=25, chunks=2, attempts=1, first_chunk_sha256="ef" * 32)
        self.pair = dict(metadata=self.meta, native=dict(result, success=True), v3=dict(result, success=False))

    def test_separate_visual_paths(self):
        policy = Mock()
        obs, rgb, joints = object(), object(), object()
        text = self.row["instruction"]
        native = np.zeros((32, 14), dtype=np.float32)
        aligned = np.ones_like(native)
        policy.policy._infer_action_chunk.return_value = native
        policy.query.return_value = (None, aligned)
        self.assertIs(paired.actions_for(policy, "native", (obs, rgb, joints), text), native)
        policy.query.assert_not_called()
        self.assertIs(paired.actions_for(policy, "v3", (obs, rgb, joints), text), aligned)
        policy.policy._infer_action_chunk.assert_called_once_with(obs, text)
        policy.query.assert_called_once_with(rgb, joints, text)

    def test_mismatched_reset_never_changes_seed_or_runs_policy(self):
        cfg = dict(task_name="lift")
        env = Mock(step_lim=25, take_action_cnt=0, eval_success=False)
        policy = Mock()
        actor = SimpleNamespace(UnStableError=type("UnStableError", (Exception,), {}))
        mismatch = dict(self.initial, rgb_sha256="00" * 32)
        with patch.dict(sys.modules, {"envs.utils.create_actor": actor}), redirect_stdout(StringIO()), \
                patch.object(paired.run, "expert_scene", return_value=self.row["scene"]), \
                patch.object(paired.run, "setup") as setup, \
                patch.object(paired, "observe", return_value=(None, None, None)), \
                patch.object(paired, "first_observation", return_value=mismatch), \
                self.assertRaisesRegex(RuntimeError, "No substitution"):
            paired.rollout(policy, "v3", env, cfg, self.row, 25, self.initial)
        self.assertEqual(setup.call_count, 5)
        for args, _ in setup.call_args_list:
            self.assertEqual(args, (env, 0, paired.START, cfg))
        self.assertEqual(env.close_env.call_count, 5)
        policy.query.assert_not_called()
        env.take_action.assert_not_called()

    def test_reject_mismatched_pair_and_truncated_failure(self):
        for changed in (dict(actors_sha256="00" * 32), dict(state=[1.] * 14)):
            self.pair["v3"]["initial"] = dict(self.initial, **changed)
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "Different initial"):
                paired.flatten(self.pair, self.meta)
        self.pair["v3"].update(initial=self.initial, controls=24, chunks=1)
        with self.assertRaisesRegex(ValueError, "Invalid v3 episode"):
            paired.flatten(self.pair, self.meta)

    def test_screened_seed_with_unsolved_expert_still_needs_a_full_policy_verdict(self):
        actor = SimpleNamespace(UnStableError=type("UnStableError", (Exception,), {}))
        cfg = dict(task_name="lift")
        env = Mock(step_lim=2, take_action_cnt=0, eval_success=False)
        env.take_action.side_effect = lambda *a, **kw: setattr(env, "take_action_cnt", env.take_action_cnt + 1)
        env.check_success.return_value = False
        policy = Mock()
        policy.query.return_value = (None, np.zeros((32, 14), dtype=np.float32))
        with patch.dict(sys.modules, {"envs.utils.create_actor": actor}), redirect_stdout(StringIO()), \
                patch.object(paired.run, "_expert_scene_attempt", return_value=(self.row["scene"], False)) as replay, \
                patch.object(paired.run, "setup") as setup, \
                patch.object(paired, "observe", return_value=(None, None, None)), \
                patch.object(paired, "first_observation", return_value=self.initial):
            result = paired.rollout(policy, "v3", env, cfg, self.row, 2, None, v3_only=True)
        self.assertEqual(replay.call_count, 5)
        setup.assert_called_once_with(env, 0, paired.START, cfg)
        env.set_instruction.assert_called_once_with(instruction=self.row["instruction"])
        self.assertEqual((result["attempts"], result["controls"], result["success"]), (5, 2, False))
        self.assertFalse(result["expert_replay_solved"])
        policy.query.assert_called_once()
        meta = paired.metadata(self.panel, self.row, 2, v3_only=True)
        self.assertFalse(paired.flatten(dict(metadata=meta, v3=result), meta)["expert_replay_solved"])
        with self.assertRaisesRegex(ValueError, "replay status"):
            paired.flatten(dict(metadata=meta, v3=dict(result, attempts=4)), meta)

    def test_replay_requires_matching_metadata_on_final_attempt(self):
        actor = SimpleNamespace(UnStableError=type("UnStableError", (Exception,), {}))
        row = dict(self.row, scene={"{A}": "cup", "{a}": "left"})
        for last in [({"{A}": "cup", "{a}": "right"}, False), (None, False), IndexError("incomplete")]:
            attempts = [(row["scene"], False)] * 4 + [last]
            with self.subTest(last=last), patch.dict(sys.modules, {"envs.utils.create_actor": actor}), \
                    redirect_stdout(StringIO()), patch.object(paired.run, "_expert_scene_attempt", side_effect=attempts), \
                    patch.object(paired.run, "setup") as setup, self.assertRaises(paired.ResetError):
                paired.reset(Mock(), dict(task_name="lift"), row, 25, None, v3_only=True)
            setup.assert_not_called()

    def test_corrupt_cache_quarantined_and_recomputed(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            out = Path(tmp)
            path = paired.pair_path(out, self.panel["task"], self.row)
            paired.seal(path, self.pair)
            cached = paired.read(path)
            cached["data"]["native"]["success"] = False
            damaged = json.dumps(cached)
            path.write_text(damaged)
            with self.assertRaisesRegex(ValueError, "Checksum"):
                paired.collect(out, self.panel, 1, 25)
            self.assertEqual(paired.collect(out, self.panel, 1, 25, repair=True), ([], [self.row]))
            self.assertFalse(path.exists())
            backup, = path.parent.glob("*.stale.*")
            self.assertEqual(backup.read_text(), damaged)
            paired.seal(path, self.pair)
            rows, todo = paired.collect(out, self.panel, 1, 25, repair=True)
            self.assertEqual(todo, [])
            self.assertEqual((rows[0]["native"], rows[0]["v3"]), (True, False))


if __name__ == "__main__":
    unittest.main()

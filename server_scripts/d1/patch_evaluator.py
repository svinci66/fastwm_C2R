"""Instrument only the pinned copy of evaluation.run, without changing scene resets."""
from hashlib import sha256
import inspect


def first_observation(env, views, vector):
    """Read the first policy observation, preserving asset order and mutable table bounds."""
    import hashlib
    import json
    import numpy as np

    data = dict(rgb_sha256=hashlib.sha256(views.tobytes()).hexdigest(),
                state=np.asarray(vector, dtype=np.float32).reshape(-1).tolist())

    def actor_hash():
        actors = []
        for actor in env.scene.get_all_actors():
            pose = actor.get_pose()
            actors.append((actor.get_name(), np.r_[pose.p, pose.q].tolist()))
        return hashlib.sha256(json.dumps(sorted(actors), allow_nan=False).encode()).hexdigest()

    # Existing RoboTwin mutates default xlim and ylim on some tasks. Read them
    # after setup without resetting them or changing the order of random draws.
    def bounds():
        defaults = env.get_cluttered_table.__defaults__
        if len(defaults) != 4:
            raise ValueError("Unknown clutter defaults")
        return [np.asarray(v, dtype=float).tolist() for v in defaults[1:]]

    optional = dict(actors_sha256=actor_hash, bounds=bounds,
                    clutter=lambda: [(str(x["object_type"]), str(x["object_index"]))
                                     for x in env.record_cluttered_objects],
                    table_xy=lambda: np.asarray(env.table_xy_bias, dtype=float).tolist(),
                    table_z=lambda: float(env.table_z_bias))
    for key, capture in optional.items():
        try:
            value = capture()
            json.dumps(value, allow_nan=False)
            data[key] = value
        except Exception as exc:
            # An optional simulator diagnostic must not fail a policy rollout.
            data.setdefault("unavailable", {})[key] = type(exc).__name__
    return data


def patch_evaluator(src):
    if sha256(src.encode()).hexdigest() != "afa0886a195317492cca075fc1fbb1477b68f1d863606f8eb6371e0c52163ccb":
        raise ValueError("Unrecognized evaluation.run revision")
    query = "                                _, actions = policy.query"
    metadata = "chunks=chunks, step_limit=int(step_lim))"
    if src.count(query) != 1 or src.count(metadata) != 1:
        raise ValueError("Unexpected policy loop")
    src = src.replace("def run_task(", inspect.getsource(first_observation) + "\n\ndef run_task(")
    src = src.replace("                        chunks = 0", "                        initial = None\n                        chunks = 0")
    src = src.replace(query, '''                                if step == 0:
                                    initial = first_observation(env, views, obs["joint_action"]["vector"])
''' + query)
    src = src.replace(metadata, 'chunks=chunks, step_limit=int(step_lim), episode=row["episode"], initial=initial)')
    compile(src, "evaluation/run.py", "exec")
    return src

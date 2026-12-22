"""MJWarp must render (and collide with) fixed bodies where the randomizer put them.

``hang_mug_on_mug_rack`` moves the jointless ``mug_tree`` body by editing
``model.body_pos`` / ``body_quat`` on reset. MJWarp computes the pose of such
world-welded geoms only when the Warp data is created, so these tests compare
the Warp geom poses with CPU MuJoCo kinematics after randomized resets.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

pytest.importorskip("mujoco_warp")

ASSETS = Path(__file__).resolve().parents[1] / "abc_sim" / "models" / "assets"
TASK = "hang_mug_on_mug_rack"
# Seeds whose rack lands far from its scene XML pose (checked below).
SEEDS = (7, 5)
SIZE = 128
TOL_M = 1e-4

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="MJWarp rendering needs a CUDA device"),
    pytest.mark.skipif(
        not all((ASSETS / name).is_dir() for name in ("i2rt_yam", "mug", "mug_tree", "task_mug_tree")),
        reason=f"sim assets missing: run `uv run prepare.py --sim-task {TASK}`",
    ),
]


def _rack_offset(model, nominal):
    rack = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mug_tree")
    return float(np.linalg.norm(model.body_pos[rack, :2] - nominal[:2]))


def _nominal_rack_pos(env):
    rack = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "mug_tree")
    return env.model.body_pos[rack].copy()


def _cpu_geom_poses(model, qpos):
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    return data.geom_xpos.copy(), data.geom_xmat.reshape(-1, 3, 3).copy()


def test_live_camera_follows_randomized_fixed_body():
    import abc_sim
    from abc_sim.rendering.replay.camera_providers import SimRenderCameraProvider

    env = abc_sim.make_env(
        task=TASK, camera_backend="mjwarp", camera_height=SIZE, camera_width=SIZE
    )
    try:
        nominal = _nominal_rack_pos(env)
        for seed in SEEDS:
            obs, _ = env.reset(seed=seed)
            assert _rack_offset(env.model, nominal) > 0.05

            runtime = env._camera_provider._runtime
            xpos, xmat = _cpu_geom_poses(env.model, env.data.qpos)
            np.testing.assert_allclose(runtime.d_warp.geom_xpos.numpy()[0], xpos, atol=TOL_M)
            np.testing.assert_allclose(runtime.d_warp.geom_xmat.numpy()[0], xmat, atol=TOL_M)

            # A provider built after the reset sees the randomized model from the start.
            fresh = SimRenderCameraProvider(
                env.model,
                env.data,
                backend="mjwarp",
                width=SIZE,
                height=SIZE,
                camera_names=tuple(env.camera_names),
            )
            try:
                # Existing consumers rebuild the provider after reset. The first
                # frame must keep the exact static transforms uploaded at creation.
                static = np.flatnonzero(env.model.body_weldid[env.model.geom_bodyid] == 0)
                data = fresh._runtime.d_warp
                initial_xpos = data.geom_xpos.numpy()[0, static]
                initial_xmat = data.geom_xmat.numpy()[0, static]
                expected = fresh.initial_frames()
                np.testing.assert_array_equal(data.geom_xpos.numpy()[0, static], initial_xpos)
                np.testing.assert_array_equal(data.geom_xmat.numpy()[0, static], initial_xmat)
            finally:
                fresh.close()
            for name, image in expected.items():
                diff = np.abs(obs["images"][name].transpose(1, 2, 0).astype(int) - image.astype(int))
                assert np.mean(diff.max(axis=-1) > 25) < 1e-3, name
    finally:
        env.close()


def test_batched_worlds_follow_their_own_fixed_body_pose():
    import abc_sim
    from abc_sim.batched_env import BatchedWarpYAMEnv

    # Every world must compile to the same model.
    options = {"randomization": {"mug_count": 1, "randomize_variants": False, "randomize_scales": False}}
    base = abc_sim.make_env(task=TASK, render_cameras=False)
    env = BatchedWarpYAMEnv(base, num_worlds=len(SEEDS), camera_height=SIZE, camera_width=SIZE)
    try:
        nominal = _nominal_rack_pos(base)
        expected = []
        for seed in SEEDS:
            base.reset(seed=seed, options=options)
            assert _rack_offset(base.model, nominal) > 0.05
            expected.append(_cpu_geom_poses(base.model, base.data.qpos))

        env.reset(list(SEEDS), options=options)
        assert env.seeds == list(SEEDS)
        # World-welded geoms: their pose does not depend on qpos.
        static = np.flatnonzero(base.model.body_weldid[base.model.geom_bodyid] == 0)
        geom_xpos = env._runtime.d_warp.geom_xpos.numpy()
        geom_xmat = env._runtime.d_warp.geom_xmat.numpy()
        for world, (xpos, xmat) in enumerate(expected):
            np.testing.assert_allclose(geom_xpos[world, static], xpos[static], atol=TOL_M)
            np.testing.assert_allclose(geom_xmat[world, static], xmat[static], atol=TOL_M)
    finally:
        env.close()

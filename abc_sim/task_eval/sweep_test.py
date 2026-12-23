"""A direct finger grasp must override a successful sweep bin placement."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import warp as wp

from abc_minimal.batched_eval import over
from abc_sim import make_task_evaluator, make_task_runtime
from abc_sim.batched_env import BatchedWarpYAMEnv


@pytest.fixture
def sweep():
    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <body name="left_link_left_finger" pos="-.018 0 0">
          <body name="left_pad"><geom type="sphere" size=".01"/></body>
        </body>
        <body name="left_link_right_finger" pos=".018 0 0">
          <geom type="sphere" size=".01"/>
        </body>
        <body name="right_link_left_finger" pos=".018 .10 0">
          <geom type="sphere" size=".01"/>
        </body>
        <body name="right_link_right_finger" pos="-.018 -.10 0">
          <geom type="sphere" size=".01"/>
        </body>
        <body name="brush" pos="0 .20 0"><geom size=".01"/></body>
        <body name="scrap"><freejoint name="trash_1_jnt"/><geom size=".01"/></body>
        <body name="bin" pos=".5 0 0">
          <freejoint name="bin_joint"/><geom size=".02" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
    </mujoco>
    """)
    data = mujoco.MjData(model)
    runtime = make_task_runtime("sweep_away_paper_scraps_from_table", model, data)
    evaluator = make_task_evaluator(model, "sweep_away_paper_scraps_from_table")
    evaluator.bind_runtime(runtime)
    evaluator.set_active_trash_joints(["trash_1_jnt"])
    return model, data, runtime, evaluator


def contact_for(sweep, x, y, steps):
    model, data, runtime, _ = sweep
    data.qpos[:3] = [x, y, 0]
    mujoco.mj_forward(model, data)
    assert data.ncon > 0
    for _ in range(steps):
        data.time += model.opt.timestep
        runtime.after_step(model, data)


def in_bin(sweep):
    _, data, _, evaluator = sweep
    data.qpos[:3] = [0.5, 0, 0]
    return evaluator.evaluate_qpos_batch(data.qpos[None]).to_info(squeeze=True)


def test_direct_pinch_overrides_bin_success_and_resets(sweep):
    model, data, runtime, evaluator = sweep
    assert in_bin(sweep)["success"]
    contact_for(sweep, 0, 0, 51)
    result = in_bin(sweep)
    assert result["num_scraps_in_bin"] == 1
    assert result["ever_failed"]
    assert not result["success"]
    assert not result["ever_success"]

    runtime.after_reset(model, data)
    evaluator.reset()
    evaluator.set_active_trash_joints(["trash_1_jnt"])
    assert in_bin(sweep)["success"]


@pytest.mark.parametrize("x,y,steps", [(0, 0, 50), (-.018, .01, 60), (0, .215, 60)])
def test_brief_pinch_single_finger_and_brush_contacts_allow_success(sweep, x, y, steps):
    contact_for(sweep, x, y, steps)
    assert in_bin(sweep)["success"]


def test_contact_with_an_inactive_scrap_does_not_disqualify(sweep):
    model, data, runtime, _ = sweep
    runtime.after_reset(model, data, randomization=SimpleNamespace(metadata={"trash_joints": []}))
    contact_for(sweep, 0, 0, 60)
    assert not runtime.grasped_scraps


def test_batched_sweep_disqualifies_only_the_world_that_pinched(sweep):
    model, data, runtime, evaluator = sweep
    batch = BatchedWarpYAMEnv(
        SimpleNamespace(
            _task="sweep",
            _task_runtime=runtime,
            model=model,
            data=data,
            camera_names=[],
            _control_decimation=17,
            prompt="Sweep the scraps",
        ),
        num_worlds=3,
        camera_height=1,
        camera_width=1,
    )
    batch.randomization = [
        SimpleNamespace(metadata={"trash_joints": ["trash_1_jnt"]}),
        SimpleNamespace(metadata={"trash_joints": ["trash_1_jnt"]}),
        SimpleNamespace(metadata={"trash_joints": []}),
    ]
    evaluator.reset(nworld=3)
    active_joints = [["trash_1_jnt"], ["trash_1_jnt"], []]
    evaluator.set_active_trash_joints(active_joints)
    batch._reset_sweep_runtimes(evaluator)

    mujoco.mj_forward(model, data)
    assert data.ncon == 2
    geoms = data.contact.geom.copy()
    warp_data = SimpleNamespace(
        contact=SimpleNamespace(
            geom=wp.array(np.tile(geoms, (3, 1)), dtype=wp.vec2i, device="cpu"),
            worldid=wp.array([0, 0, 1, 1, 2, 2], dtype=int, device="cpu"),
            efc_address=wp.array([[0], [1], [0], [-1], [0], [1]], dtype=int, device="cpu"),
        ),
    )
    for index in range(65):
        batch._sweep_step = index + 1
        batch._track_sweep_contacts(warp_data, 0 if index == 14 else 6)
    assert not batch._sweep_runtimes[0].grasped_scraps
    batch._sweep_step += 1
    batch._track_sweep_contacts(warp_data, 6)

    data.qpos[:3] = [0.5, 0, 0]
    result = evaluator.evaluate_qpos_batch(np.tile(data.qpos, (3, 1)))
    assert result.success.tolist() == [False, True, False]
    assert result.reward.tolist() == [0.0, 1.0, 0.0]
    assert result.metrics["ever_failed"].tolist() == [True, False, False]
    assert over(result, batch.num_worlds).tolist() == [True, True, False]
    assert result.metrics["directly_grasped_scraps"] == [["trash_1_jnt"], [], []]

    batch._reset_sweep_runtimes(evaluator)
    evaluator.reset(nworld=3)
    evaluator.set_active_trash_joints(active_joints)
    result = evaluator.evaluate_qpos_batch(np.tile(data.qpos, (3, 1)))
    assert result.success.tolist() == [True, True, False]
    assert not result.metrics["ever_failed"].any()

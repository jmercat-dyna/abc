"""A direct finger grasp must override a successful sweep bin placement."""

from types import SimpleNamespace

import mujoco
import pytest

from abc_sim import make_task_evaluator, make_task_runtime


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
    contact_for(sweep, 0, 0, 7)
    result = in_bin(sweep)
    assert result["num_scraps_in_bin"] == 1
    assert result["ever_failed"]
    assert not result["success"]
    assert not result["ever_success"]

    runtime.after_reset(model, data)
    evaluator.reset()
    evaluator.set_active_trash_joints(["trash_1_jnt"])
    assert in_bin(sweep)["success"]


@pytest.mark.parametrize("x,y,steps", [(0, 0, 3), (-.018, .01, 7), (0, .215, 7)])
def test_brief_pinch_single_finger_and_brush_contacts_allow_success(sweep, x, y, steps):
    contact_for(sweep, x, y, steps)
    assert in_bin(sweep)["success"]


def test_contact_with_an_inactive_scrap_does_not_disqualify(sweep):
    model, data, runtime, _ = sweep
    runtime.after_reset(model, data, randomization=SimpleNamespace(metadata={"trash_joints": []}))
    contact_for(sweep, 0, 0, 8)
    assert not runtime.grasped_scraps

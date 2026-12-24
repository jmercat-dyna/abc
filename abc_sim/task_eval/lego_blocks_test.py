"""LEGO sorting counts a block anywhere inside its own bin, measured from the bin's walls."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from abc_sim.task_eval.lego_blocks import (
    LegoBlocksSortingEvaluator,
    _body_collision_geoms,
    _body_frame_aabb,
    measure_bin_interior,
)
from abc_sim.task_specs import get_task_spec

COLORS = ("red", "yellow", "blue")
# Synthetic bin: inner half-widths 0.06 x 0.05 m, floor top at 0.004 m, rim at 0.08 m,
# walls 0.005 m thick.
INNER_X, INNER_Y, FLOOR_TOP, RIM, WALL = 0.06, 0.05, 0.004, 0.08, 0.005
SILL = 0.03
BLOCK_HALF = (0.025, 0.0125, 0.0075)


def _bin_xml(color, pos, yaw, scale, low_front):
    s = scale
    front_height = SILL if low_front else RIM
    walls = [
        # floor
        (0, 0, FLOOR_TOP / 2, INNER_X + WALL, INNER_Y + WALL, FLOOR_TOP / 2),
        (INNER_X + WALL / 2, 0, RIM / 2, WALL / 2, INNER_Y + WALL, RIM / 2),
        (-INNER_X - WALL / 2, 0, RIM / 2, WALL / 2, INNER_Y + WALL, RIM / 2),
        (0, INNER_Y + WALL / 2, RIM / 2, INNER_X, WALL / 2, RIM / 2),
        (0, -INNER_Y - WALL / 2, front_height / 2, INNER_X, WALL / 2, front_height / 2),
    ]
    geoms = "".join(
        f'<geom type="box" pos="{x * s} {y * s} {z * s}" size="{hx * s} {hy * s} {hz * s}"/>'
        for x, y, z, hx, hy, hz in walls
    )
    return (
        f'<body name="{color}_lego_sorting_bin" pos="{pos[0]} {pos[1]} 0" euler="0 0 {yaw}">'
        f'<freejoint name="{color}_lego_sorting_bin_joint"/>'
        f'<geom type="box" size="{0.03 * s} {0.03 * s} 0.001" contype="0" conaffinity="0"/>'
        f"{geoms}</body>"
    )


def scene(*, yaw=0.0, scale=1.0, low_front=False):
    bins = "".join(
        _bin_xml(color, (0.0, 0.4 * index), yaw, scale, low_front and color == "red")
        for index, color in enumerate(COLORS)
    )
    blocks = "".join(
        f'<body name="{color}_lego_1" pos="1 {index} 0.1"><freejoint name="{color}_lego_1_joint"/>'
        f'<geom type="box" size="{BLOCK_HALF[0]} {BLOCK_HALF[1]} {BLOCK_HALF[2]}"/></body>'
        for index, color in enumerate(COLORS)
    )
    model = mujoco.MjModel.from_xml_string(
        f'<mujoco><option gravity="0 0 0"/><worldbody>{bins}{blocks}</worldbody></mujoco>'
    )
    evaluator = LegoBlocksSortingEvaluator(model=model, spec=get_task_spec("sort_lego_blocks"))
    return model, evaluator


def _bin_pose(model, color):
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{color}_lego_sorting_bin")
    return data.xpos[body].copy(), data.xmat[body].reshape(3, 3).copy()


def place(model, evaluator, qpos, color, local_point, scale=1.0):
    """Put ``color``'s block centre at a point given in its own bin's unscaled frame."""

    return place_in(model, evaluator, qpos, color, color, local_point, scale)


def place_in(model, evaluator, qpos, block_color, bin_color, local_point, scale=1.0):
    pos, rot = _bin_pose(model, bin_color)
    address = evaluator._block_qpos_addrs[block_color][0]
    qpos[address : address + 3] = pos + rot @ (np.asarray(local_point) * scale)


def evaluate(model, evaluator, qpos):
    return evaluator.evaluate_qpos_batch(qpos[None])


def test_measured_inside_matches_bin_walls():
    model, _ = scene(scale=1.1)
    interior = measure_bin_interior(model, "yellow_lego_sorting_bin")
    np.testing.assert_allclose(interior.axis_xy, 0.0, atol=1e-9)
    np.testing.assert_allclose(
        interior.wall_distances,
        np.broadcast_to(np.array([INNER_X, INNER_X, INNER_Y, INNER_Y]) * 1.1, interior.wall_distances.shape),
        atol=1e-6,
    )
    assert interior.bottom_z == pytest.approx(0.0, abs=1e-9)
    assert interior.top_z == pytest.approx(RIM * 1.1)


@pytest.mark.parametrize("yaw,scale", [(0.0, 1.0), (0.7, 0.85), (-2.5, 1.15)])
def test_block_standing_against_each_wall_is_sorted(yaw, scale):
    model, evaluator = scene(yaw=yaw, scale=scale)
    # A block on its edge against a wall: centre half a thickness off the inner face.
    # The pre-3.3 goal box ended about 1 cm short of the walls and missed these.
    height = FLOOR_TOP + BLOCK_HALF[0]
    for wall_point in (
        (INNER_X - BLOCK_HALF[2], 0.0, height),
        (-INNER_X + BLOCK_HALF[2], 0.01, height),
        (0.02, INNER_Y - BLOCK_HALF[2], height),
        (-0.03, -INNER_Y + BLOCK_HALF[2], height),
        (INNER_X - BLOCK_HALF[2], INNER_Y - BLOCK_HALF[2], height),
    ):
        qpos = model.qpos0.copy()
        for color in COLORS:
            place(model, evaluator, qpos, color, (0.0, 0.0, FLOOR_TOP + BLOCK_HALF[2]), scale)
        place(model, evaluator, qpos, "blue", wall_point, scale)
        result = evaluate(model, evaluator, qpos)
        assert int(result.metrics["num_correct"][0]) == 3, wall_point
        assert bool(result.success[0])


@pytest.mark.parametrize(
    "where",
    [
        (INNER_X + WALL / 2, 0.0, RIM + BLOCK_HALF[2]),  # lying on the rim
        (0.0, INNER_Y + WALL / 2, RIM - 0.01),  # centre inside the wall material
        (INNER_X + WALL + BLOCK_HALF[2], 0.0, BLOCK_HALF[0]),  # leaning on the outside wall
        (0.0, 0.0, RIM + 0.002),  # above the rim, e.g. perched on a pile or still carried
        (0.3, 0.0, BLOCK_HALF[2]),  # on the table
    ],
)
def test_blocks_on_rim_outside_or_above_are_not_sorted(where):
    model, evaluator = scene(yaw=0.4)
    qpos = model.qpos0.copy()
    for color in COLORS:
        place(model, evaluator, qpos, color, (0.0, 0.0, FLOOR_TOP + BLOCK_HALF[2]))
    place(model, evaluator, qpos, "red", where)
    result = evaluate(model, evaluator, qpos)
    assert int(result.metrics["num_red_sorted"][0]) == 0
    assert int(result.metrics["num_correct"][0]) == 2
    assert not bool(result.success[0])


def test_stacked_inside_below_rim_is_sorted():
    model, evaluator = scene()
    qpos = model.qpos0.copy()
    for color in COLORS:
        place(model, evaluator, qpos, color, (0.0, 0.0, FLOOR_TOP + BLOCK_HALF[2]))
    place(model, evaluator, qpos, "yellow", (0.04, -0.03, RIM - 0.002))
    assert bool(evaluate(model, evaluator, qpos).success[0])


def test_block_inside_another_bin_is_wrong_bin_even_against_its_wall():
    model, evaluator = scene()
    qpos = model.qpos0.copy()
    for color in COLORS:
        place(model, evaluator, qpos, color, (0.0, 0.0, FLOOR_TOP + BLOCK_HALF[2]))
    place_in(model, evaluator, qpos, "red", "blue", (INNER_X - BLOCK_HALF[2], 0.0, 0.03))
    result = evaluate(model, evaluator, qpos)
    assert int(result.metrics["num_red_sorted"][0]) == 0
    assert int(result.metrics["num_wrong_bin"][0]) == 1
    assert not bool(result.success[0])


def test_open_front_is_bounded_by_its_sill():
    _model, evaluator = scene(low_front=True)
    interior = evaluator.bin_interiors["red"]
    above_sill = SILL + 0.02
    assert interior.top_z == pytest.approx(RIM)
    # Above the low front wall, the front is bounded where the wall below stands.
    assert interior.contains(np.array([0.0, -INNER_Y + 0.005, above_sill]))
    assert not interior.contains(np.array([0.0, -INNER_Y - 0.003, above_sill]))
    # The full-height sides are unaffected.
    assert interior.contains(np.array([INNER_X - 0.005, 0.0, above_sill]))
    assert not interior.contains(np.array([INNER_X + 0.003, 0.0, above_sill]))


def test_bin_moved_in_the_episode_is_followed():
    model, evaluator = scene()
    qpos = model.qpos0.copy()
    for color in COLORS:
        place(model, evaluator, qpos, color, (0.0, 0.0, FLOOR_TOP + BLOCK_HALF[2]))
    address = evaluator._bin_qpos_addrs["red"]
    qpos[address : address + 2] += (0.5, -0.2)
    qpos[address + 3 : address + 7] = (np.cos(0.3), 0.0, 0.0, np.sin(0.3))
    assert int(evaluate(model, evaluator, qpos).metrics["num_red_sorted"][0]) == 0
    block = evaluator._block_qpos_addrs["red"][0]
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, qpos[address + 3 : address + 7])
    qpos[block : block + 3] = qpos[address : address + 3] + rotation.reshape(3, 3) @ (
        INNER_X - BLOCK_HALF[2],
        0.0,
        0.03,
    )
    assert int(evaluate(model, evaluator, qpos).metrics["num_red_sorted"][0]) == 1


ASSETS = Path(__file__).resolve().parents[1] / "models" / "assets"
HAS_LEGO_ASSETS = (ASSETS / "task_bins" / "stackable_box.obj").is_file() and (
    ASSETS / "i2rt_yam"
).is_dir()


@pytest.mark.skipif(not HAS_LEGO_ASSETS, reason="task_bins and YAM assets required")
def test_real_bins_contain_the_old_goal_box_and_stay_inside_their_walls():
    """Both bin styles at random scales: nothing the 3.2 goal box counted is lost."""

    from abc_sim import make_env

    env = make_env(task="sort_lego_blocks", render_cameras=False)
    styles_seen = set()
    for seed in range(20260511, 20260521):
        env.reset(seed=seed)
        evaluator = env._task_evaluator
        styles = env._last_randomization.metadata["bin_visual_styles"]
        for color in COLORS:
            body = f"{color}_lego_sorting_bin"
            styles_seen.add(styles[body])
            interior = evaluator.bin_interiors[color]
            site = mujoco.mj_name2id(
                env.model, mujoco.mjtObj.mjOBJ_SITE, f"{color}_lego_bin_goal_region"
            )
            center, half = env.model.site_pos[site], env.model.site_size[site]
            corners = center + half * np.array(
                np.meshgrid([-1, 1], [-1, 1], [-1, 1])
            ).reshape(3, -1).T
            assert interior.contains(corners).all(), (seed, color, styles[body])
            # The inside reaches past the old box toward every wall, but stays
            # within the bin's footprint.
            assert (interior.wall_distances[0] > np.array([half[0], half[0], half[1], half[1]])).all()
            aabb_min, aabb_max = _body_frame_aabb(
                env.model, _body_collision_geoms(env.model, env.model.body(body).id)
            )
            footprint = np.array(
                [aabb_max[0], -aabb_min[0], aabb_max[1], -aabb_min[1]]
            ) - np.array([*interior.axis_xy, *interior.axis_xy]) * np.array([1, -1, 1, -1])
            assert (interior.wall_distances < footprint).all(), (seed, color)
    assert styles_seen == {"stackable", "low_poly_crate"}
